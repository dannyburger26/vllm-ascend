# SPDX-License-Identifier: Apache-2.0
"""Build SFA DCP table, slots and optional indexer write coordinates in one launch."""

from typing import Any

import torch
from vllm.triton_utils import tl, triton


@triton.jit(
    do_not_specialize=["n", "cap", "live", "width", "src_stride", "dst_stride", "scatter_rows", "tiles", "qtiles"]
)
def _sfa_dcp_addresses_kernel(
    local,
    lengths,
    query_start,
    pos,
    table,
    slots,
    scatter,
    n,
    cap,
    live,
    width,
    src_stride,
    dst_stride,
    scatter_rows,
    tiles,
    qtiles,
    CP: tl.constexpr,
    PAGE: tl.constexpr,
    ROWS: tl.constexpr,
    WITH_SCATTER: tl.constexpr,
    COLS: tl.constexpr,
    TOKENS: tl.constexpr,
    PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    table_jobs = n * tiles
    if pid < table_jobs:
        row = pid // tiles
        table_col = (pid % tiles) * COLS + tl.arange(0, COLS)
        valid_col = table_col < width
        table_page = tl.load(local + row * src_stride + table_col // CP, mask=valid_col, other=0)
        table_active = tl.load(lengths + row) > 0
        tl.store(
            table + row * dst_stride + table_col,
            tl.where(table_active, table_page * CP + table_col % CP, 0),
            mask=valid_col,
        )
    elif pid < table_jobs + qtiles:
        token = (pid - table_jobs) * TOKENS + tl.arange(0, TOKENS)
        r = tl.arange(0, ROWS)
        ends = tl.load(query_start + r + 1, mask=r < n, other=2147483647)
        # Equivalent to searchsorted(ends, token, right=True), including empty rows.
        req = tl.sum((token[:, None] >= ends[None, :]).to(tl.int32), axis=1)
        valid = (token < live) & (req < n)
        position = tl.load(pos + token, mask=valid, other=0).to(tl.int32)
        col = position // PAGE
        valid = valid & (position >= 0) & (col < width)
        # Token programs never read a table being written by sibling programs.
        src = tl.where(valid, req * src_stride + col // CP, 0)
        page = tl.load(local + src, mask=valid, other=0)
        active = tl.load(lengths + tl.where(valid, req, 0), mask=valid, other=0) > 0
        block = tl.where(active, page * CP + col % CP, 0)
        offset = position % PAGE
        slot = tl.where(valid, block * PAGE + offset, -1)
        tl.store(slots + token, slot, mask=token < cap)
        if WITH_SCATTER:
            pair = tl.join(tl.where(valid, block, -1), tl.where(valid, offset, PAGE - 1))
            index = (pid - table_jobs) * TOKENS * 2 + tl.arange(0, TOKENS * 2)
            tl.store(scatter + index, tl.reshape(pair, (TOKENS * 2,)), mask=index < scatter_rows * 2)
    else:
        if WITH_SCATTER:
            # Keep the entire captured tail consistent with floor-div/mod of PAD_SLOT_ID=-1.
            tail = (qtiles * TOKENS + (pid - table_jobs - qtiles) * PAD) * 2 + tl.arange(0, PAD * 2)
            tl.store(scatter + tail, tl.where(tail % 2 == 0, -1, PAGE - 1), mask=tail < scatter_rows * 2)


def try_build_dcp_addresses(
    meta: Any,
    local: torch.Tensor,
    table: torch.Tensor,
    slots: torch.Tensor,
    dcp: int,
    page_size: int,
    scatter: torch.Tensor | None = None,
) -> bool:
    """The caller owns all output buffers and handles unsupported cache layouts."""
    n = meta.num_reqs
    cap = meta.num_input_tokens
    live = min(cap, meta.num_actual_tokens)
    if not (
        local.device.type == "npu"
        and 0 < n <= 128
        and 0 < cap <= 2048
        and live > 0
        and dcp > 1
        and page_size in (64, 128, 256)
        and local.ndim == 2
        and local.size(0) == n
        and local.size(1) > 0
        and table.shape == (n, local.size(1) * dcp)
        and slots.shape == (cap,)
        and local.stride(0) * n < 2**31
        and table.stride(0) * n < 2**31
    ):
        return False
    seq, qsl, pos = meta.seq_lens, meta.query_start_loc, meta.positions
    if not (
        seq.ndim == qsl.ndim == pos.ndim == 1
        and seq.numel() >= n
        and qsl.numel() >= n + 1
        and pos.numel() >= cap
        and pos.dtype in (torch.int32, torch.int64)
        and pos.device == local.device
        and pos.stride(0) == 1
        and all(
            t.device == local.device and t.dtype == torch.int32 and t.stride(-1) == 1
            for t in (local, table, slots, qsl, seq)
        )
    ):
        return False
    if scatter is not None and not (
        scatter.device == local.device
        and scatter.is_contiguous()
        and scatter.dtype == torch.int32
        and scatter.ndim == 2
        and scatter.size(1) == 2
        and cap <= scatter.size(0) < 2**30
    ):
        return False
    cols, tokens, pad = 256, 32, 256
    tiles = triton.cdiv(table.size(1), cols)
    qtiles = triton.cdiv(cap, tokens)
    scatter_rows = 0 if scatter is None else scatter.size(0)
    extra = triton.cdiv(max(0, scatter_rows - qtiles * tokens), pad)
    _sfa_dcp_addresses_kernel[(n * tiles + qtiles + extra,)](
        local,
        seq,
        qsl,
        pos,
        table,
        slots,
        scatter,
        n,
        cap,
        live,
        table.size(1),
        local.stride(0),
        table.stride(0),
        scatter_rows,
        tiles,
        qtiles,
        dcp,
        page_size,
        32 if n <= 32 else 128,
        scatter is not None,
        cols,
        tokens,
        pad,
    )
    return True
