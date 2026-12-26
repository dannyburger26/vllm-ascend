# SPDX-License-Identifier: Apache-2.0
"""Private per-group KV pools: DSpark draft metadata uses the draft pool."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_kv import (
    build_draft_kv_metadata,
    build_draft_kv_read_batches,
)


def _private_pool_config():
    config = SimpleNamespace(
        num_blocks=3,
        pool_num_blocks_list=[3, 5],
        dspark_draft_layer_names=("draft.self_attn",),
        kv_cache_tensors=[
            SimpleNamespace(layers=["target.self_attn"], pool_id=0),
            SimpleNamespace(layers=["draft.self_attn"], pool_id=1),
        ],
        kv_cache_groups=[
            SimpleNamespace(layer_names=["target.self_attn"], kv_cache_spec=SimpleNamespace(block_size=4)),
            SimpleNamespace(layer_names=["draft.self_attn"], kv_cache_spec=SimpleNamespace(block_size=4)),
        ],
    )
    config.num_blocks_of = lambda tensor: config.pool_num_blocks_list[tensor.pool_id]
    return config


def test_draft_metadata_uses_its_own_pool_not_global_minimum():
    config = _private_pool_config()
    # Draft pool owns 5 logical blocks although the global minimum is 3.
    draft_cache = torch.empty((5, 4, 2), dtype=torch.bfloat16)
    metadata = build_draft_kv_metadata(config, {"draft.self_attn": draft_cache})
    item = metadata["draft.self_attn"]
    assert item.num_blocks == 5
    assert item.block_scales == (1,)
    assert item.group_id == 1


def test_draft_metadata_scales_kernel_blocks_against_draft_pool():
    config = _private_pool_config()
    # Two kernel blocks per logical block (rows=10 / 5 == 2), still owned by the
    # 5-block pool; block_size == 4 == scale * shape[1] == 2 * 2.
    draft_cache = torch.empty((10, 2, 2), dtype=torch.bfloat16)
    metadata = build_draft_kv_metadata(config, {"draft.self_attn": draft_cache})
    item = metadata["draft.self_attn"]
    assert item.num_blocks == 5
    assert item.block_scales == (2,)


def test_draft_metadata_rejects_tensor_not_multiple_of_draft_pool():
    config = _private_pool_config()
    bad_cache = torch.empty((7, 4, 2), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="draft.self_attn"):
        build_draft_kv_metadata(config, {"draft.self_attn": bad_cache})


def test_draft_read_batches_accept_block_ids_inside_draft_pool():
    config = _private_pool_config()
    draft_cache = torch.empty((5, 4, 2), dtype=torch.bfloat16)
    local = build_draft_kv_metadata(config, {"draft.self_attn": draft_cache})
    remote = build_draft_kv_metadata(config, {"draft.self_attn": torch.empty((5, 4, 2), dtype=torch.bfloat16)})
    # Block id 4 exceeds the global minimum (3) but belongs to the 5-block draft pool.
    batches = list(
        build_draft_kv_read_batches(
            remote,
            local,
            {"draft.self_attn": (4,)},
            {1: (4,)},
            prompt_tokens=4,
        )
    )
    assert len(batches) == 1
    with pytest.raises(ValueError, match="exceeds its owned cache"):
        list(
            build_draft_kv_read_batches(
                remote,
                local,
                {"draft.self_attn": (5,)},
                {1: (5,)},
                prompt_tokens=4,
            )
        )
