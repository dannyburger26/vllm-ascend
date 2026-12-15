# SPDX-License-Identifier: Apache-2.0
"""DSpark MegaTree builder (Option B): fixed top-C lattice + CxC transition + Triton best-first.

The DSpark Markov head weights are TP vocab-parallel sharded ([V/tp, rank]).
We all-gather them once (weights are static) so the parent->child transition
is a small CxC batched matmul over the full vocabulary, then fill the tree with
chenaoxuan's register-resident best-first kernel. No per-pop D2H, no host loop.
"""

from __future__ import annotations

import torch

from vllm.distributed.parallel_state import get_tp_group
from vllm_ascend.worker.v2.spec_decode.tree.builder import TreeBuilder

CANDIDATE_SIZE = 256


def _gather_tp_weight(w: torch.Tensor, full_vocab: int | None) -> torch.Tensor:
    """Gather a TP vocab-parallel sharded weight [V/tp, R] back to full [V, R].

    Replicated (already full) weights are returned unchanged.
    """
    if full_vocab is None or w.shape[0] == full_vocab:
        return w
    return get_tp_group().all_gather(w, dim=0)


class BestFirstTreeBuilder(TreeBuilder):
    """Global best-first over a fixed top-C candidate lattice (DSpark)."""

    required_backend = "dspark"
    method = "best_first"

    def __init__(self, budget: int, topk: int, draft_model=None, candidate_size: int = CANDIDATE_SIZE):
        super().__init__(budget, topk)
        self.draft_model = draft_model
        self.candidate_size = candidate_size
        self._markov_w1 = None
        self._markov_w2 = None
        self._depth_rho = None
        self._depth_kappa = None
        if draft_model is not None:
            inner = getattr(draft_model, "model", None)
            head = getattr(draft_model, "markov_head", None)
            if head is None:
                head = getattr(inner, "markov_head", None)
            if head is not None:
                vocab = getattr(getattr(draft_model, "config", None), "vocab_size", None)
                self._markov_w1 = _gather_tp_weight(head.markov_w1.weight, vocab)
                self._markov_w2 = _gather_tp_weight(head.markov_w2.weight, vocab)
            # DepthCal coefficients are optional; same lookup order as markov_head.
            # Absent (enable_depth_calibration=false) keeps the legacy mixture.
            depth_rho = getattr(draft_model, "depth_rho", None)
            if depth_rho is None:
                depth_rho = getattr(inner, "depth_rho", None)
            depth_kappa = getattr(draft_model, "depth_kappa", None)
            if depth_kappa is None:
                depth_kappa = getattr(inner, "depth_kappa", None)
            self._depth_rho = depth_rho
            self._depth_kappa = depth_kappa

    def _beam_width(self, vocab: int) -> int:
        return min(self.topk, vocab)

    def _pool_capacity(self, width: int, spec_num: int) -> int:
        return self.budget

    # --- abstract policy hooks: unused because ``build`` is fully overridden ---
    def _prepare_scores(self, state, draft_logits, root_token_ids, draft_hidden):
        raise NotImplementedError

    def _score_layer(self, state, ctx, depth_slot):
        raise NotImplementedError

    def _expand_layer(self, state, ctx, top_scores, cand_ids, child_depth, graph_safe):
        raise NotImplementedError

    def _select_nodes(self, state, ctx):
        raise NotImplementedError

    def build(
        self,
        draft_logits: torch.Tensor,
        out,
        *,
        root_token_ids: torch.Tensor,
        draft_hidden: torch.Tensor | None = None,
        graph_safe: bool = False,
    ):
        if self._markov_w1 is None or self._markov_w2 is None:
            raise RuntimeError("best_first requires a DSpark Markov head")

        from vllm_ascend.ops.triton.spec_decode.tree.dspark_tree import build_dspark_tree

        vocab = draft_logits.shape[2]
        c = min(self.candidate_size, vocab)
        unary, candidate_ids = draft_logits.topk(c, dim=-1)  # [R, D, c] draft-vocab
        if self.draft_model is not None:
            candidate_ids = self.draft_model.map_draft_to_target(candidate_ids)

        return build_dspark_tree(
            candidate_ids,
            unary,
            root_token_ids,
            self._markov_w1,
            self._markov_w2,
            out,
            depth_rho=self._depth_rho,
            depth_kappa=self._depth_kappa,
        )