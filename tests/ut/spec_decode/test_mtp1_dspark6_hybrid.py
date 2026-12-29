# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the serial MTP1 + DSpark MRV2 hybrid (no NPU imports)."""

from __future__ import annotations

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

_SOURCE = (
    Path(__file__).resolve().parents[3]
    / "vllm_ascend/worker/v2/spec_decode/mtp1_dspark6.py"
)


def _load_module():
    nodes = [
        node
        for node in ast.parse(_SOURCE.read_text()).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    ]
    calls = []

    class FakeSpeculativeConfig:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.method = kwargs.get("method")
            self.num_speculative_tokens = kwargs.get("num_speculative_tokens")
            draft = NS(get_vocab_size=lambda: 17)
            self.draft_model_config = draft

    class FakeDSpark:
        def __init__(self, vllm_config, device):
            self.vllm_config = vllm_config
            self.device = device
            self.draft_model_config = NS(
                hf_config=NS(
                    markov_head_type="vanilla",
                    sample_from_anchor=True,
                    architectures=["DSparkDraftModel"],
                )
            )
            self.speculative_config = NS(
                draft_sample_method="greedy",
                num_speculative_tokens=7,
                rejection_sample_method="standard",
                enable_adaptive_verification=False,
                draft_model_config=self.draft_model_config,
                prefill_context_kv_only=False,
            )
            self.num_speculative_steps = 7
            self.num_query_per_req = 7
            self.sample_from_anchor = True
            self.draft_logits = None
            self._draft_topk = None
            self.enable_adaptive_verification = False
            self.draft_attn_layer_names = {"d"}
            self.draft_kv_cache_group_ids = [1]

        def _markov_step(self, prev, hidden, state):
            return self.model.markov_embed(prev), None

        def _sample_logits(self, logits, idx_map, sample_pos, step, bias=None):
            self.sample_logit_calls.append(
                (idx_map.clone(), sample_pos.clone(), step)
            )
            return self.model.map_draft_to_target(logits.argmax(-1))

        def propose(self, *args, **kwargs):
            self._ds_first = None if self._first is None else self._first.clone()
            self.calls.append(("dspark", args, kwargs))
            return torch.zeros(args[0].num_reqs, self.num_speculative_steps, dtype=torch.long)

        def init_cudagraph_manager(self, mode):
            self.cudagraph_mode = mode

        def capture(self):
            self.capture_calls.append(("dspark", self._first_valid))

        def load_model(self, target_model):
            raise AssertionError("not used by this CPU check")

        def set_attn(self, *args, **kwargs):
            self.set_attn_args = (args, kwargs)
            if len(args) > 2:
                self.block_tables = args[2]

    class FakeMTP:
        def __init__(self, vllm_config, device):
            self.vllm_config = vllm_config
            self.device = device
            self.draft_attn_layer_names = {"m"}
            self.hidden_states = torch.zeros(10, 8)

        def propose(self, *args, **kwargs):
            meta, slots = args[1], args[2]
            # Keep only MTP-owned metadata/slots.
            assert set(meta) == set(slots) == {"m"}
            n = args[0].num_reqs
            return torch.arange(n).view(n, 1) + 8

        def load_model(self, target_model):
            pass

        def set_attn(self, *args, **kwargs):
            self.set_attn_args = (args, kwargs)

        def update_max_model_len(self, value):
            pass

        def free_unused_weights(self, target_model):
            pass

        def prepare_propose(self, *args, **kwargs):
            pass

        def init_cudagraph_manager(self, mode):
            self.cudagraph_mode = mode

        def capture(self):
            self.capture_calls.append(("mtp", self._first_valid))

    ns = {
        "torch": torch,
        "logger": NS(info=lambda *args: None),
        "set_current_vllm_config": lambda *args, **kwargs: nullcontext(),
        "SpeculativeConfig": FakeSpeculativeConfig,
        "CUDAGraphMode": NS(NONE="none"),
        "AscendDSparkSpeculator": FakeDSpark,
        "AscendMTPSpeculator": FakeMTP,
        "copy": __import__("copy").copy,
        "get_ascend_config": lambda: NS(mtp1_dspark6=None),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_SOURCE), "exec"), ns)
    return ns, calls


NS_MODULE, MTP_CONFIG_CALLS = _load_module()
module = NS(**NS_MODULE)


def test_make_mtp_config_does_not_mutate_outer_config():
    outer = NS(
        additional_config={"mtp1_dspark6": {"mtp": {"max_model_len": 8192}}, "enable_cpu_binding": True},
        model_config=NS(get_vocab_size=lambda: 17),
        parallel_config=NS(),
    )
    mtp = module.make_mtp_config(outer, {"max_model_len": 8192})
    assert outer.additional_config["mtp1_dspark6"] == {"mtp": {"max_model_len": 8192}}
    assert "mtp1_dspark6" not in mtp.additional_config
    assert mtp.additional_config["enable_cpu_binding"] is True
    call = MTP_CONFIG_CALLS[-1]
    assert call["method"] == "mtp"
    assert call["num_speculative_tokens"] == 1
    assert call["target_model_config"] is outer.model_config
    assert call["target_parallel_config"] is outer.parallel_config
    with pytest.raises(ValueError, match="Only one native MTP token"):
        module.make_mtp_config(outer, {"num_speculative_tokens": 2})


def test_make_mtp_config_clears_legacy_cudagraph_sizes_on_private_copy():
    compilation = NS(
        cudagraph_capture_sizes=[7, 8, 14],
        max_cudagraph_capture_size=14,
        decode_cudagraph_capture_request_sizes=[1, 2],
        prefill_cudagraph_capture_token_sizes=[7, 8, 14],
    )
    outer = NS(
        additional_config={},
        model_config=NS(get_vocab_size=lambda: 17),
        parallel_config=NS(),
        compilation_config=compilation,
    )
    mtp = module.make_mtp_config(outer, {})
    assert mtp.compilation_config is not compilation
    assert mtp.compilation_config.cudagraph_capture_sizes is None
    assert mtp.compilation_config.max_cudagraph_capture_size is None
    assert mtp.compilation_config.decode_cudagraph_capture_request_sizes == [1, 2]
    # The target's resolved legacy fields must remain untouched.
    assert compilation.cudagraph_capture_sizes == [7, 8, 14]
    assert compilation.max_cudagraph_capture_size == 14


def test_draft_groups_partition():
    config = NS(kv_cache_groups=[NS(layer_names=["target", "m"]), NS(layer_names=["d", "d2"])])
    assert module.draft_groups(config, {"d", "d2"}, {"m"}) == {"m": 0, "d": 1, "d2": 1}
    with pytest.raises(ValueError, match="overlapping"):
        module.draft_groups(config, {"m"}, {"m"})
    with pytest.raises(ValueError, match="Missing"):
        module.draft_groups(config, {"other"}, {"m"})


def test_attn_group_ids_and_set_attn_route_mtp_groups():
    assert module.attn_group_ids([[object()], [], [object()]]) == {0, 2}

    cls = module.AscendMTP1DSpark6
    obj = object.__new__(cls)
    obj.draft_attn_layer_names = {"d"}
    obj.draft_kv_cache_group_ids = [1]
    obj.mtp_config = None
    obj.mtp = NS(
        draft_attn_layer_names={"m"},
        attn_groups=[[object()], []],
    )
    obj.mtp.set_attn = lambda *args, **kwargs: None
    kv_cache_config = NS(
        kv_cache_groups=[NS(layer_names=["target", "m"]), NS(layer_names=["d"])]
    )
    block_tables = NS(slot_mappings=torch.zeros(2, 4, dtype=torch.long))
    obj.set_attn(NS(), kv_cache_config, block_tables, NS(), [])
    assert obj.cache_groups == {"m": 0, "d": 1}
    # DSpark gets a private slot buffer; the scheduler table stays untouched.
    assert obj.block_tables.slot_mappings.tolist() == [[-1] * 4, [-1] * 4]
    assert block_tables.slot_mappings.tolist() == [[0] * 4, [0] * 4]


class Head:
    def __init__(self):
        self.markov_inputs = []

    def compute_draft_logits(self, hidden):
        # [N, V], one row per query position.
        return hidden

    def markov_embed(self, prev):
        self.markov_inputs.append(prev.clone())
        return prev

    def markov_bias(self, prev):
        return 10.0 * torch.nn.functional.one_hot((prev + 1) % 13, 13)

    def map_draft_to_target(self, ids):
        return ids


def make_obj(k=7):
    cls = module.AscendMTP1DSpark6
    obj = object.__new__(cls)
    obj.model = Head()
    obj.draft_tokens = torch.full((2, k), -1, dtype=torch.long)
    obj.sample_indices = torch.arange(2 * k)
    obj.sample_idx_mapping = torch.arange(2 * k, dtype=torch.long) + 100
    obj.sample_pos = torch.arange(k, k + 2 * k)
    obj.num_speculative_steps = k
    obj.num_query_per_req = k
    obj.draft_logits = None
    obj._draft_topk = None
    obj.use_confidence_head = False
    obj._first = torch.tensor([8, 11])
    obj._first_valid = True
    obj._hidden = torch.nn.functional.one_hot(torch.arange(2 * k) % 13, 13).float()
    obj.calls = []
    obj.sample_logit_calls = []
    obj._ds_first = None
    return obj


def test_sample_sequential_starts_chain_from_mtp_token():
    obj = make_obj()
    obj._sample_sequential(2, obj._hidden)
    first = torch.tensor([8, 11])
    assert torch.equal(obj.draft_tokens[:, 0], first)
    prev = first
    for i in range(1, 7):
        logits = obj._hidden.view(2, 7, 13)[:, i]
        expected = (logits + obj.model.markov_bias(prev)).argmax(-1)
        assert torch.equal(obj.draft_tokens[:, i], expected)
        assert torch.equal(obj.model.markov_inputs[i - 1], prev)
        idx_map, sample_pos, step = obj.sample_logit_calls[i - 1]
        assert step == i
        assert torch.equal(idx_map, obj.sample_idx_mapping.view(2, 7)[:, i])
        assert torch.equal(sample_pos, obj.sample_pos.view(2, 7)[:, i])
        prev = expected


def test_sample_sequential_missing_mtp_rejected():
    obj = make_obj()
    obj._first = None
    obj._first_valid = False
    with pytest.raises(RuntimeError, match="Missing MTP proposal"):
        obj._sample_sequential(2, obj._hidden)


def test_sample_sequential_requires_valid_first_flag():
    obj = make_obj()
    obj._first_valid = False
    with pytest.raises(RuntimeError, match="Missing MTP proposal"):
        obj._sample_sequential(2, obj._hidden)


def test_init_cudagraph_manager_accepts_full_graph_and_shapes_mtp():
    cls = module.AscendMTP1DSpark6
    obj = object.__new__(cls)
    obj.update_stream = "target-stream"
    obj.vllm_config = NS(
        uniform_decode_query_len=8,
        get_decode_cudagraph_query_lens=lambda q: {q: 32},
    )
    obj.mtp = NS(init_cudagraph_manager=lambda mode: setattr(obj.mtp, "cudagraph_mode", mode))
    obj.init_cudagraph_manager("full_decode_only")
    assert obj.cudagraph_mode == "full_decode_only"
    assert obj.mtp.cudagraph_mode == "full_decode_only"
    assert obj.mtp.update_stream == "target-stream"
    # MTP consumes the target's 8-token decode batch, not its own 2-token shape.
    assert obj.mtp._prefill_cudagraph_query_lens == {8: 32}


def test_capture_runs_mtp_before_dspark_and_keeps_first_buffer():
    cls = module.AscendMTP1DSpark6
    obj = object.__new__(cls)
    obj._first = torch.zeros(2, dtype=torch.long)
    obj._first_valid = False
    obj.capture_calls = []
    obj.mtp = NS(capture=lambda: obj.capture_calls.append(("mtp", obj._first_valid)))
    obj.capture()
    assert obj.capture_calls == [("mtp", False), ("dspark", True)]
    assert not obj._first_valid


def test_init_cudagraph_manager_independent_draft_switches():
    cls = module.AscendMTP1DSpark6
    cases = (
        (False, True, "none", "full_decode_only"),
        (True, False, "full_decode_only", "none"),
        (False, False, "none", "none"),
    )
    for dspark_on, mtp_on, expect_dspark, expect_mtp in cases:
        obj = object.__new__(cls)
        obj._dspark_cudagraph = dspark_on
        obj._mtp_cudagraph = mtp_on
        obj.update_stream = "target-stream"
        obj.vllm_config = NS(
            uniform_decode_query_len=8,
            get_decode_cudagraph_query_lens=lambda q: {q: 32},
        )
        obj.mtp = NS(init_cudagraph_manager=lambda mode: setattr(obj.mtp, "cudagraph_mode", mode))
        obj.init_cudagraph_manager("full_decode_only")
        assert obj.cudagraph_mode == expect_dspark
        assert obj.mtp.cudagraph_mode == expect_mtp


def test_propose_runs_mtp_first_then_dspark_and_cleans_state():
    cls = module.AscendMTP1DSpark6
    obj = object.__new__(cls)
    obj.model = None
    obj.num_speculative_steps = 7
    obj._reported = True
    obj._first = torch.zeros(2, dtype=torch.long)
    obj._first_valid = False
    obj.mtp = NS(
        propose=lambda *args, **kwargs: (
            obj.calls.append(("mtp", args, kwargs)) or torch.tensor([[8], [11]])
        ),
        draft_attn_layer_names={"m"},
        hidden_states=torch.zeros(10, 8),
    )
    obj.calls = []
    # FakeDSpark.propose records the call and checks _first while it is live.
    obj.vllm_config = None
    input_batch = NS(num_reqs=2)
    attn = {"m": object(), "d": object()}
    slots = {"m": torch.zeros(2), "d": torch.ones(2)}
    hidden = torch.zeros(2, 8)
    aux = [torch.zeros(2, 8)]
    obj.propose(
        input_batch,
        attn,
        slots,
        hidden,
        aux,
        torch.zeros(2, dtype=torch.int32),
        torch.zeros(2, dtype=torch.int32),
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(2),
        torch.zeros(2, dtype=torch.int64),
    )
    assert [c[0] for c in obj.calls] == ["mtp", "dspark"]
    mtp_args = obj.calls[0][1]
    assert set(mtp_args[1]) == {"m"} and set(mtp_args[2]) == {"m"}
    assert mtp_args[1]["m"] is not attn["m"]
    assert mtp_args[2]["m"] is slots["m"]
    assert obj.calls[0][2]["num_speculative_tokens"] == 1
    assert obj.calls[1][1][1] is attn and obj.calls[1][1][2] is slots
    assert obj._ds_first is not None and torch.equal(obj._ds_first, torch.tensor([8, 11]))
    assert torch.equal(obj._first, torch.tensor([8, 11]))
    assert not obj._first_valid
