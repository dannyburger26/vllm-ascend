# SPDX-License-Identifier: Apache-2.0
"""Tree-calibration dump: record what the builder ranked by and what the target
actually accepted, so the draft's edge probabilities can be calibrated offline.

The dump answers one question: for a tree edge the builder scored with log q,
how often does the target's greedy continuation actually take it? Pairing the
builder's candidate lattice with the target argmax at every tree node labels
*every* candidate edge of every tree node, not just the accepted path, so the
reliability curve is free of the selection bias that a path-only label has.

Enabled by ``VLLM_ASCEND_TREE_CALIB_DUMP=<dir>``. Each record costs one
device-to-host copy per tensor, so only use it on short diagnostic runs.
Records are written as ``step_<n>.pt`` plus a one-time ``markov.pt``.
"""

from __future__ import annotations

import os

import torch
from vllm.logger import init_logger

from vllm_ascend import envs

logger = init_logger("vllm.tree_spec")

_pending: dict | None = None
_step_index = 0
_markov_written = False


def calib_dump_enabled() -> bool:
    return bool(envs.VLLM_ASCEND_TREE_CALIB_DUMP)


def _budget_exhausted() -> bool:
    limit = envs.VLLM_ASCEND_TREE_CALIB_MAX_STEPS
    return limit > 0 and _step_index >= limit


def _to_cpu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to("cpu", non_blocking=False).contiguous()


def dump_markov_weights(markov_w1: torch.Tensor, markov_w2: torch.Tensor) -> None:
    """Write the Markov head weights once; they are static across steps."""
    global _markov_written
    if not calib_dump_enabled() or _markov_written:
        return
    out_dir = envs.VLLM_ASCEND_TREE_CALIB_DUMP
    os.makedirs(out_dir, exist_ok=True)
    torch.save(
        {"markov_w1": _to_cpu(markov_w1), "markov_w2": _to_cpu(markov_w2)},
        os.path.join(out_dir, "markov.pt"),
    )
    _markov_written = True
    logger.info(
        "Tree calibration dump: wrote markov.pt (w1=%s w2=%s)",
        tuple(markov_w1.shape),
        tuple(markov_w2.shape),
    )


def record_build(
    *,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    root_token_ids: torch.Tensor,
    tree_tokens: torch.Tensor,
    tree_depths: torch.Tensor,
    tree_parents: torch.Tensor,
    tree_num_nodes: torch.Tensor,
) -> None:
    """Record the builder's inputs and the tree it selected (build phase)."""
    global _pending
    if not calib_dump_enabled() or _budget_exhausted():
        return
    _pending = {
        "candidate_ids": _to_cpu(candidate_ids),
        "unary_logits": _to_cpu(unary_logits),
        "root_token_ids": _to_cpu(root_token_ids),
        "tree_tokens": _to_cpu(tree_tokens),
        "tree_depths": _to_cpu(tree_depths),
        "tree_parents": _to_cpu(tree_parents),
        "tree_num_nodes": _to_cpu(tree_num_nodes),
    }


def record_verify(
    *,
    target_argmax: torch.Tensor,
    path_node_ids: torch.Tensor,
    num_sampled: torch.Tensor,
) -> None:
    """Attach the target's per-node argmax and the accepted path, then flush."""
    global _pending, _step_index
    if not calib_dump_enabled() or _pending is None or _budget_exhausted():
        _pending = None
        return
    record = _pending
    _pending = None
    record["target_argmax"] = _to_cpu(target_argmax)
    record["path_node_ids"] = _to_cpu(path_node_ids)
    record["num_sampled"] = _to_cpu(num_sampled)
    record["step"] = _step_index

    out_dir = envs.VLLM_ASCEND_TREE_CALIB_DUMP
    os.makedirs(out_dir, exist_ok=True)
    torch.save(record, os.path.join(out_dir, f"step_{_step_index:06d}.pt"))
    _step_index += 1
    if _step_index == 1 or _step_index % 50 == 0:
        logger.info("Tree calibration dump: wrote step %d", _step_index)


def reset() -> None:
    """Clear state between runs in the same process (tests / benchmarks)."""
    global _pending, _step_index, _markov_written
    _pending = None
    _step_index = 0
    _markov_written = False
