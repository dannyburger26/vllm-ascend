# SPDX-License-Identifier: Apache-2.0
"""DSpark MegaTree：fixed top-C candidate lattice + CxC Markov transition + best-first kernel.

Architecture-identical to DFlash2's ``mega_tree.py``, except the parent->child
transition is the DSpark Markov head ``W1[parent] . W2[child]`` (a plain batched
matmul) instead of the selector codebooks projected through a hidden state.

The best-first kernel (``_build_tree_best_first_kernel``) is generic over the
scoring formula: it only consumes ``(candidate_token_ids, sorted_child_log_probs,
sorted_child_candidate_slots)`` and fills the shared ``TreeLayout``.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _add_edge(prefix, edge):
    score = prefix + edge
    low = -3.4028234663852886e38
    return tl.where(score == score, tl.maximum(score, low), low)


@triton.jit(do_not_specialize=["budget", "token_stride"])
def _build_tree_best_first_kernel(
    ids,
    values,
    slot_ids,
    out_tokens,
    out_depths,
    out_parents,
    out_num_nodes_ptr,
    out_visibility_ptr,
    out_first,
    out_sibling,
    budget,
    token_stride,
    DRAFT_DEPTH: tl.constexpr,
    NUM_CANDIDATES_PER_DEPTH: tl.constexpr,
    NUM_SORTED_CHILDREN: tl.constexpr,
    LANES: tl.constexpr,
    ID_BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    ids += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH
    values += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN
    slot_ids += req * DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN
    lane = tl.arange(0, LANES)
    word = tl.arange(0, LANES // 32)
    pending = tl.where(lane == 0, _add_edge(0.0, tl.load(values)), -float("inf"))
    prefixes = tl.full((LANES,), 0.0, tl.float32)
    cursors = tl.full((LANES,), 0, tl.int32)
    first = tl.full((LANES,), -1, tl.int32)
    descriptor = tl.full((LANES,), 0, tl.int32)
    masks = tl.full((LANES // 32, LANES), 0, tl.uint32)
    # Child row probabilities are sorted. Adding the same prefix preserves
    # this order. Rounded ties are resolved in favor of the earlier child.
    for node in tl.range(1, budget + 1):
        best = tl.max(pending, 0)
        parent = tl.min(tl.where(pending == best, lane, LANES), 0)
        own = lane == parent
        cursor = tl.sum(tl.where(own, cursors, 0), 0)
        prefix = tl.sum(tl.where(own, prefixes, 0.0), 0)
        slot = tl.load(slot_ids + cursor).to(tl.int32)
        depth = cursor // (NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN)
        row = ((depth + 1) * NUM_CANDIDATES_PER_DEPTH + slot) * NUM_SORTED_CHILDREN
        next_score = _add_edge(
            prefix,
            tl.load(values + tl.minimum(cursor + 1, DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN - 1)),
        )
        child_score = _add_edge(
            best,
            tl.load(values + tl.minimum(row, DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH * NUM_SORTED_CHILDREN - 1)),
        )
        next_score = tl.where(cursor % NUM_SORTED_CHILDREN < NUM_SORTED_CHILDREN - 1, next_score, -float("inf"))
        child_score = tl.where(depth + 1 < DRAFT_DEPTH, child_score, -float("inf"))
        pending = tl.where(lane == node, child_score, tl.where(own, next_score, pending))
        cursors = tl.where(lane == node, row, tl.where(own, cursor + 1, cursors))
        prefixes = tl.where(lane == node, best, prefixes)
        previous = tl.sum(tl.where(own, first, 0), 0)
        first = tl.where(own, node, first)
        # Parent IDs use the lane capacity as their radix. The final node
        # never becomes a parent, even when its ID equals LANES.
        record = depth * NUM_CANDIDATES_PER_DEPTH + slot + ID_BLOCK * (parent + LANES * (previous + 1))
        descriptor = tl.where(lane == node - 1, record, descriptor)
        inherited = tl.sum(tl.where(lane[None, :] + 1 == parent, masks, 0), 1).to(tl.uint32)
        bit = tl.full((), 1, tl.uint32) << ((node - 1) % 32)
        visible = inherited | tl.where(word == (node - 1) // 32, bit, 0)
        masks = tl.where(lane[None, :] == node - 1, visible[:, None], masks)

    token_index = descriptor % ID_BLOCK
    all_tokens = tl.arange(0, ID_BLOCK)
    ids_ub = tl.load(ids + all_tokens, all_tokens < DRAFT_DEPTH * NUM_CANDIDATES_PER_DEPTH, other=0).to(tl.int32)
    valid = lane < budget
    tl.store(out_tokens + req * token_stride + lane, tl.gather(ids_ub.to(tl.float32), token_index, 0).to(tl.int32), valid)
    tl.store(out_depths + req * budget + lane, token_index // NUM_CANDIDATES_PER_DEPTH + 1, valid)
    tl.store(out_parents + req * budget + lane, descriptor // ID_BLOCK % LANES, valid)
    tl.store(out_num_nodes_ptr + req, budget)
    out_first += req * (budget + 1)
    out_sibling += req * (budget + 1)
    tl.store(out_first + lane, first, valid)
    tl.store(out_first + budget, -1)
    sibling = descriptor // (ID_BLOCK * LANES) - 1
    tl.store(out_sibling + lane, tl.where(lane == 0, -1, tl.gather(sibling.to(tl.float32), tl.maximum(lane - 1, 0), 0).to(tl.int32)), valid)
    tl.store(out_sibling + budget, tl.sum(tl.where(lane == budget - 1, sibling, 0), 0))
    bits = tl.arange(0, 32)
    for w in tl.static_range(LANES // 32):
        columns = w * 32 + bits
        mask_word = tl.sum(tl.where(word[:, None] == w, masks, 0), 0).to(tl.uint32)
        visibility = (mask_word[:, None] >> bits[None, :]) & 1
        tl.store(
            out_visibility_ptr + (req * budget + lane[:, None]) * budget + columns[None, :],
            visibility,
            valid[:, None] & (columns[None, :] < budget),
        )


def build_tree_from_sorted_child_scores(
    candidate_token_ids, sorted_child_log_probs, sorted_child_candidate_slots, layout
):
    requests, depth, candidates = candidate_token_ids.shape
    budget = layout.tokens.shape[1]
    _build_tree_best_first_kernel[(requests,)](
        candidate_token_ids,
        sorted_child_log_probs,
        sorted_child_candidate_slots,
        layout.tokens,
        layout.depths,
        layout.parents,
        layout.num_nodes,
        layout.visibility.view(torch.int8),
        layout.first_child,
        layout.next_sibling,
        budget,
        layout.tokens.stride(0),
        depth,
        candidates,
        sorted_child_log_probs.shape[-1],
        max(32, triton.next_power_of_2(budget)),
        triton.next_power_of_2(depth * candidates),
        enable_auto_bind_sub_block=False,
    )
    return layout


def build_dspark_tree(
    candidate_ids,
    unary_logits,
    root_token_ids,
    markov_w1,
    markov_w2,
    layout,
    depth_rho=None,
    depth_kappa=None,
):
    """DSpark: fill each request's budget from a fixed top-C candidate lattice.

    ``candidate_ids`` / ``unary_logits`` are ``[R, D, C]`` and are the top-C
    marginal candidates (already mapped to target vocabulary). The parent of a
    depth-0 candidate is ``root_token_ids``; deeper parents are the previous
    depth's candidates. ``markov_w1`` / ``markov_w2`` are the DSpark Markov head
    weights, both ``[vocab, rank]`` over the shared target vocabulary.

    ``depth_rho`` / ``depth_kappa`` are the optional DepthCal coefficients
    (``[block_size]``, slot ``i`` = depth ``i``); when given the mixture becomes
    ``exp(rho_i) * proposer_logits_i + exp(kappa_i) * markov_bias_i`` instead of
    the plain sum.
    """
    requests, depth, candidates = candidate_ids.shape
    parent_ids = torch.empty_like(candidate_ids)
    parent_ids[:, 0] = root_token_ids.unsqueeze(1)
    parent_ids[:, 1:] = candidate_ids[:, :-1]

    parent_emb = markov_w1[parent_ids]      # [R, D, C, rank]
    child_emb = markov_w2[candidate_ids]    # [R, D, C, rank]
    rank = parent_emb.shape[-1]
    corrections = torch.bmm(
        parent_emb.reshape(requests * depth, candidates, rank),
        child_emb.reshape(requests * depth, candidates, rank).transpose(1, 2),
    ).reshape(requests, depth, candidates, candidates)  # [R, D, C, C]
    unary = unary_logits.float().unsqueeze(2)           # [R, D, 1, C]
    corrections = corrections.float()
    if depth_rho is not None and depth_kappa is not None:
        if depth_rho.numel() < depth or depth_kappa.numel() < depth:
            raise ValueError(
                f"DepthCal has {depth_rho.numel()}/{depth_kappa.numel()} slots "
                f"but the tree depth is {depth}"
            )
        slots = torch.arange(depth, device=unary.device)
        rho = torch.exp(depth_rho.float().to(unary.device)[slots]).view(1, depth, 1, 1)
        kappa = torch.exp(depth_kappa.float().to(unary.device)[slots]).view(1, depth, 1, 1)
        scores = rho * unary + kappa * corrections
    else:
        scores = corrections + unary

    # At most B siblings per row can be selected. Sorting a whole lane bucket
    # shares the compiled kernel between budgets, including non-power-of-two B.
    width = min(candidates, max(32, triton.next_power_of_2(layout.tokens.shape[1])))
    values, slots = torch.topk(torch.log_softmax(scores, dim=-1), width, dim=-1, sorted=True)
    return build_tree_from_sorted_child_scores(
        candidate_ids.to(torch.int32), values, slots, layout
    )