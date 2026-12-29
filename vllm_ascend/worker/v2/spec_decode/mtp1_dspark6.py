# SPDX-License-Identifier: Apache-2.0
"""Opt-in Ascend MRV2 serial MTP1 + DSpark hybrid drafting (285B port)."""

from copy import copy

import torch
from vllm.config import SpeculativeConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import (
    uses_sfa_dspark_kv_transfer,
)
from .dspark.speculator import AscendDSparkSpeculator
from .mtp.speculator import AscendMTPSpeculator

# deepseek_v32 maps to DeepseekV32MTPModel in the container's vLLM, while the
# older Xing4 mapping used DeepSeekMTPModel. Both names resolve to the same
# AscendDeepSeekMTP implementation (vllm_ascend.models.deepseek_mtp).
_MTP_ARCHITECTURES = frozenset({"DeepSeekMTPModel", "DeepseekV32MTPModel"})


def make_mtp_config(config, options):
    """Build a private one-step native MTP config sharing the worker's registry.

    The outer speculative config stays untouched: the scheduler keeps its
    DSpark K-token budget, while the sidecar speculator proposes exactly one
    MTP token per step.
    """
    spec = dict(options)
    spec.setdefault("method", "mtp")
    spec.setdefault("num_speculative_tokens", 1)
    if spec["method"] != "mtp" or spec["num_speculative_tokens"] != 1:
        raise ValueError("Only one native MTP token is supported")
    if spec.get("draft_sample_method", "greedy") != "greedy":
        raise ValueError("MTP must use greedy proposals")
    outer_spec = getattr(config, "speculative_config", None)
    if getattr(outer_spec, "enforce_eager", None) or getattr(
        getattr(config, "model_config", None), "enforce_eager", False
    ):
        spec.setdefault("enforce_eager", True)
    mtp = copy(config)
    # The outer config may have been resolved from the deprecated
    # ``cudagraph_capture_sizes`` (as the 285B PD template does).  MTP's own
    # SpeculativeConfig has a different query width, so re-validating the
    # shared CompilationConfig with both legacy and split sizes would reject
    # the resolved sizes.  Give the sidecar a private CompilationConfig with
    # only the split sizes; the target keeps its legacy fields untouched.
    compilation_config = getattr(config, "compilation_config", None)
    if compilation_config is not None:
        mtp_compilation = copy(compilation_config)
        mtp_compilation.cudagraph_capture_sizes = None
        mtp_compilation.max_cudagraph_capture_size = None
        mtp.compilation_config = mtp_compilation
    mtp.additional_config = dict(config.additional_config or {})
    mtp.additional_config.pop("mtp1_dspark6", None)
    mtp.additional_config.pop("enable_tree_mtp_dspark", None)
    mtp.speculative_config = SpeculativeConfig(
        target_model_config=config.model_config,
        target_parallel_config=config.parallel_config,
        **spec,
    )
    native = mtp.speculative_config
    if native.method != "mtp" or native.num_speculative_tokens != 1:
        raise ValueError("The installed backend did not select native one-step MTP")
    if native.draft_model_config.get_vocab_size() != config.model_config.get_vocab_size():
        raise ValueError("MTP and target vocabularies must match")
    return mtp


def draft_groups(kv_cache_config, ds, mtp):
    """Map draft attention layers to their KV cache group ids."""
    if not ds or not mtp or ds & mtp:
        raise ValueError("Missing or overlapping draft attention layers")
    groups = {}
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        for name in group.layer_names:
            if name in ds or name in mtp:
                if name in groups:
                    raise ValueError(f"Duplicate KV group for {name}")
                groups[name] = gid
    missing = (ds | mtp) - groups.keys()
    if missing:
        raise ValueError(f"Missing draft KV layers: {missing}")
    return groups


def attn_group_ids(attn_groups):
    """KV cache group ids that own at least one draft attention layer."""
    return {gid for gid, groups in enumerate(attn_groups) if groups}


class AscendMTP1DSpark6(AscendDSparkSpeculator):
    """MTP proposes d0; DSpark keeps its B7 logits and Markov chain d1..dK.

    The MTP token is produced by a one-step sidecar before the DSpark block.
    Both drafters can run eagerly or replay FULL decode graphs; the sidecar's
    first token is copied into a persistent buffer that the captured DSpark
    graph reads on every replay.  The optional 29B tree/dual-stream/aligned-
    greedy paths are not ported yet.
    """

    _speculator_name = "MTP1+DSpark6"

    def __init__(self, vllm_config, device):
        # ``getattr`` mirrors the speculator factory and tolerates test stubs
        # that replace the Ascend config singleton with a partial namespace.
        cfg = getattr(get_ascend_config(), "mtp1_dspark6", None)
        if cfg is None:
            raise ValueError("mtp1_dspark6 is not enabled in additional_config")
        self._dspark_cudagraph = getattr(cfg, "dspark_cudagraph", True)
        self._mtp_cudagraph = getattr(cfg, "mtp_cudagraph", True)
        mtp_opts: dict[str, int] = {}
        if cfg.mtp.max_model_len is not None:
            mtp_opts["max_model_len"] = cfg.mtp.max_model_len

        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1:
            raise ValueError("MTP1+DSpark6 requires PP=1")
        if parallel.prefill_context_parallel_size != 1:
            raise ValueError("MTP1+DSpark6 requires prefill CP=1")
        if parallel.enable_eplb:
            raise ValueError("Disable EPLB for MTP1+DSpark6 hybrid drafting")
        if vllm_config.kv_transfer_config is not None:
            # The Mooncake PD path transfers every allocated KV group. The
            # SFA RD2H DSpark path only loads/transfers the single DSpark
            # drafter and has asymmetric P-side ownership, so it is not ported.
            if uses_sfa_dspark_kv_transfer(vllm_config):
                raise NotImplementedError("SFA RD2H DSpark PD is not supported by the hybrid port yet")

        super().__init__(vllm_config, device)
        if getattr(self, "context_kv_only", False):
            raise ValueError("MTP1+DSpark6 does not support prefill_context_kv_only")

        # The DSpark query graph captures reads from this buffer.  It must be
        # allocated before capture and updated in place; never rebind it.
        self._first = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self._first_valid = False
        self._reported = False
        hf = self.draft_model_config.hf_config
        if (
            self.speculative_config.draft_sample_method != "greedy"
            or self.num_speculative_steps < 1
            or self.draft_logits is not None
            or getattr(hf, "markov_head_type", "vanilla") != "vanilla"
        ):
            raise ValueError("Expected greedy DSpark with positive candidate count, vanilla Markov")
        if not self.sample_from_anchor:
            raise ValueError("MTP1+DSpark6 requires anchor-first DSpark (sample_from_anchor=true)")
        if self.num_query_per_req != self.num_speculative_steps:
            raise ValueError("MTP1+DSpark6 expects anchor-first one-query-per-candidate layout")
        if getattr(self, "_draft_topk", None) is not None:
            raise ValueError("dspark_draft_topk is not supported by MTP1+DSpark6")
        if self.enable_adaptive_verification:
            raise ValueError("Adaptive verification is not supported by MTP1+DSpark6 yet")

        self.mtp_config = make_mtp_config(vllm_config, mtp_opts)
        mtp_hf = self.mtp_config.speculative_config.draft_model_config.hf_config
        architectures = list(getattr(mtp_hf, "architectures", ()) or ())
        if len(architectures) != 1 or architectures[0] not in _MTP_ARCHITECTURES:
            raise ValueError(f"Expected a native single-step MTP architecture, got {architectures}")
        n_predict = getattr(mtp_hf, "n_predict", None)
        if n_predict is None:
            n_predict = getattr(mtp_hf, "num_nextn_predict_layers", None)
        if n_predict != 1:
            raise ValueError(f"Expected one native MTP layer, got n_predict={n_predict}")

        with set_current_vllm_config(self.mtp_config):
            self.mtp = AscendMTPSpeculator(self.mtp_config, device)
        logger.info(
            "MTP1+DSpark6 configured: target=%s mtp=%s k=%d",
            type(vllm_config.model_config.hf_config).__name__,
            architectures[0],
            self.num_speculative_steps,
        )

    @property
    def extra_attn_groups(self):
        """Attention groups owned by the nested MTP sidecar speculator."""
        return getattr(getattr(self, "mtp", None), "attn_groups", [])

    @property
    def extra_draft_attn_layer_names(self):
        return set(getattr(getattr(self, "mtp", None), "draft_attn_layer_names", set()))

    def _try_enable_sharded_sequential_sampling(self) -> None:
        # The hybrid chain is run by our own sequential override below.
        self._sharded_sequential_comm = None

    def load_model(self, target_model):
        registry = self.vllm_config.compilation_config.static_forward_context
        original = dict(registry)
        super().load_model(target_model)
        ds = set(self.draft_attn_layer_names)
        ds_layers = {name: registry[name] for name in ds}

        self.mtp.update_stream = getattr(self, "update_stream", None)
        with set_current_vllm_config(self.mtp_config):
            self.mtp.load_model(target_model)
        mtp = set(self.mtp.draft_attn_layer_names)

        if any(registry.get(name) is not layer for name, layer in (original | ds_layers).items()):
            raise RuntimeError("Hybrid registration replaced an existing layer")
        if not ds or not mtp or ds & mtp:
            raise RuntimeError(f"Expected independent attention layers, DSpark={ds}, MTP={mtp}")
        if hasattr(self.model, "get_draft_kv_cache_layer_names"):
            model_ds = set(self.model.get_draft_kv_cache_layer_names())
            if ds != model_ds:
                raise RuntimeError(f"DSpark layer registration mismatch: {ds} != {model_ds}")
        if getattr(self, "use_confidence_head", False):
            raise ValueError("DSpark confidence head is not supported by MTP1+DSpark6 yet")
        if hasattr(self.model, "sample_sequential") or hasattr(self.model, "sample_markov_chain"):
            raise NotImplementedError("Model-owned DSpark sequential sampling is not supported by MTP1+DSpark6")
        if getattr(self.model, "has_recurrent_markov_head", False):
            raise NotImplementedError("Recurrent DSpark Markov heads are not supported by MTP1+DSpark6")
        logger.info("Hybrid registration mtp=%s dspark=%s", sorted(mtp), sorted(ds))
        logger.info(
            "MTP1+DSpark6 loaded. MTP=%s layers=%s DSpark=%s layers=%s",
            type(self.mtp.model).__name__,
            sorted(mtp),
            type(self.model).__name__,
            sorted(ds),
        )

    def set_attn(
        self,
        model_state,
        kv_cache_config,
        block_tables,
        target_input_buffers,
        target_attn_groups,
        kernel_block_sizes=None,
    ):
        ds, mtp = set(self.draft_attn_layer_names), set(self.mtp.draft_attn_layer_names)
        self.cache_groups = draft_groups(kv_cache_config, ds, mtp)
        # The scheduler owns block allocation, rollback and reclamation. Keep
        # DSpark on a private slot-mapping buffer so its query layout cannot
        # overwrite target or MTP slots. MTP keeps the live scheduler tables.
        query_tables = copy(block_tables)
        query_tables.slot_mappings = torch.full_like(block_tables.slot_mappings, -1)
        extra = {} if kernel_block_sizes is None else {"kernel_block_sizes": kernel_block_sizes}
        super().set_attn(
            model_state,
            kv_cache_config,
            query_tables,
            target_input_buffers,
            target_attn_groups,
            **extra,
        )
        with set_current_vllm_config(self.mtp_config):
            self.mtp.set_attn(
                model_state,
                kv_cache_config,
                block_tables,
                target_input_buffers,
                target_attn_groups,
                **extra,
            )
        if set(self.draft_kv_cache_group_ids) != {self.cache_groups[name] for name in ds}:
            raise RuntimeError("DSpark KV group routing mismatch")
        if attn_group_ids(self.mtp.attn_groups) != {self.cache_groups[name] for name in mtp}:
            raise RuntimeError("MTP KV group routing mismatch")
        logger.info("Hybrid KV groups: %s", self.cache_groups)

    def update_max_model_len(self, max_model_len):
        super().update_max_model_len(max_model_len)
        if hasattr(self, "mtp"):
            self.mtp.update_max_model_len(max_model_len)

    def free_unused_weights(self, target_model):
        super().free_unused_weights(target_model)
        if hasattr(self, "mtp"):
            self.mtp.free_unused_weights(target_model)

    def shutdown(self):
        super().shutdown()
        if hasattr(self, "mtp"):
            self.mtp.shutdown()

    def prepare_propose(self, input_batch, num_sampled, num_rejected, sampler):
        super().prepare_propose(input_batch, num_sampled, num_rejected, sampler)
        if hasattr(self, "mtp"):
            self.mtp.prepare_propose(input_batch, num_sampled, num_rejected, sampler)

    def init_cudagraph_manager(self, cudagraph_mode):
        dspark_mode = cudagraph_mode if getattr(self, "_dspark_cudagraph", True) else CUDAGraphMode.NONE
        mtp_mode = cudagraph_mode if getattr(self, "_mtp_cudagraph", True) else CUDAGraphMode.NONE
        logger.info(
            "MTP1+DSpark6 cudagraph: target=%s dspark=%s mtp=%s",
            cudagraph_mode,
            dspark_mode,
            mtp_mode,
        )
        super().init_cudagraph_manager(dspark_mode)
        if hasattr(self, "mtp"):
            self.mtp.update_stream = getattr(self, "update_stream", None)
            # The MTP sidecar consumes the target's K+1-token decode batch, so
            # capture its prefill graph on the target's query-length shapes.
            self.mtp._prefill_cudagraph_query_lens = self.vllm_config.get_decode_cudagraph_query_lens(
                self.vllm_config.uniform_decode_query_len
            )
            self.mtp.init_cudagraph_manager(mtp_mode)

    def capture(self):
        # MTP proposes d0 before DSpark runs.  Capture its one-step graph first,
        # then capture the DSpark query graph that reads the persistent token
        # buffer.  During capture the buffer holds zero (inert) tokens.
        if hasattr(self, "mtp"):
            self.mtp.capture()
        self._first_valid = True
        try:
            super().capture()
        finally:
            self._first_valid = False

    @torch.inference_mode()
    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        dp_sync_state=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
        num_speculative_tokens=None,
    ):
        if not aux_hidden_states:
            raise RuntimeError("Missing DSpark auxiliary target states")
        if last_hidden_states.shape[-1] != self.mtp.hidden_states.shape[-1]:
            raise RuntimeError(
                f"Target returned width {last_hidden_states.shape[-1]}, MTP expects "
                f"{self.mtp.hidden_states.shape[-1]}"
            )
        if not (dummy_run or is_profile) and attn_metadata is not None:
            missing = self.mtp.draft_attn_layer_names.difference(attn_metadata)
            if missing:
                raise RuntimeError(f"Missing MTP attention metadata for {missing}")
        names = self.mtp.draft_attn_layer_names
        metadata = (
            None
            if attn_metadata is None
            else {name: copy(value) for name, value in attn_metadata.items() if name in names}
        )
        slots = (
            None
            if slot_mappings is None
            else {name: value for name, value in slot_mappings.items() if name in names}
        )
        if not (dummy_run or is_profile) and (not metadata or not slots or names.difference(slots)):
            raise RuntimeError("Missing MTP metadata or KV slots")

        self._first_valid = False
        try:
            # Always run the one MTP step: even when the outer scheduler asks
            # for zero drafts this updates the sidecar's draft KV (the same
            # reason DSpark still stores its context KV in that case).
            first = self.mtp.propose(
                input_batch,
                metadata,
                slots,
                last_hidden_states,
                None,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=1,
            )
            if first.shape != (input_batch.num_reqs, 1):
                raise RuntimeError(f"Expected one MTP token per request, got {first.shape}")
            self._first[: input_batch.num_reqs].copy_(first[:, 0])
            self._first_valid = True
            result = super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )
            if not self._reported and not (dummy_run or is_profile):
                logger.info(
                    "MTP1+DSpark6 active. target width=%d aux_count=%d candidates=%s",
                    last_hidden_states.shape[-1],
                    len(aux_hidden_states),
                    tuple(result.shape),
                )
                self._reported = True
            return result
        finally:
            self._first_valid = False

    def _sample_sequential(self, num_reqs, head_hidden):
        if not getattr(self, "_first_valid", self._first is not None):
            raise RuntimeError("Missing MTP proposal")
        if num_reqs == 0:
            return
        if self.draft_logits is not None or self._draft_topk is not None:
            raise NotImplementedError("MTP1+DSpark6 requires greedy dense Markov drafting")
        if self.use_confidence_head:
            raise NotImplementedError("MTP1+DSpark6 does not support DSpark confidence heads")
        k = self.num_speculative_steps
        sample_hidden = head_hidden[self.sample_indices[: num_reqs * k]]
        base_logits = self.model.compute_draft_logits(sample_hidden).view(num_reqs, k, -1)
        # Keep DSpark's query and LM-head computation. Only position 0 is
        # replaced by the MTP token; the remaining Markov chain starts from it.
        first = self._first[:num_reqs]
        self.draft_tokens[:num_reqs, 0] = first
        if k > 1:
            hidden_steps = sample_hidden.view(num_reqs, k, -1)
            idx_map = self.sample_idx_mapping[: num_reqs * k].view(num_reqs, k)
            sample_pos = self.sample_pos[: num_reqs * k].view(num_reqs, k)
            prev = first
            state = None
            for i in range(1, k):
                markov_embed, state = self._markov_step(prev, hidden_steps[:, i], state)
                bias = self.model.markov_bias(markov_embed)
                logits_i = base_logits[:, i] + bias
                if hasattr(self.model, "apply_output_logit_transform"):
                    logits_i = self.model.apply_output_logit_transform(logits_i)
                # `i` is the original 0-based draft position (0 is the MTP
                # token), so pass it to _sample_logits unchanged like upstream.
                sampled_i = self._sample_logits(
                    logits_i, idx_map[:, i], sample_pos[:, i], i
                )
                self.draft_tokens[:num_reqs, i] = sampled_i
                prev = sampled_i
