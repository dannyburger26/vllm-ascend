# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Offline unit tests for private per-group KV pool geometry helpers.

Pure Python: runs without vLLM, torch or NPU (loads the helper module by file
path when the package's optional runtime dependencies are absent).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

if importlib.util.find_spec("vllm") is None:
    _MODULE_PATH = Path(__file__).resolve().parents[3] / "vllm_ascend" / "core" / "kv_cache_pools.py"
    _SPEC = importlib.util.spec_from_file_location("vllm_ascend_core_kv_cache_pools", _MODULE_PATH)
    assert _SPEC is not None and _SPEC.loader is not None
    pools = importlib.util.module_from_spec(_SPEC)
    sys.modules[_SPEC.name] = pools
    _SPEC.loader.exec_module(pools)
else:
    from vllm_ascend.core import kv_cache_pools as pools


class FakeTensor:
    def __init__(
        self,
        layers,
        *,
        pool_id=None,
        offset=0,
        layer_stride=0,
        block_stride=0,
        size=0,
        host_resident=False,
    ):
        self.layers = list(layers)
        self.pool_id = pool_id
        self.offset = offset
        self.layer_stride = layer_stride
        self.block_stride = block_stride
        self.size = size
        self.host_resident = host_resident


class FakeGroup:
    def __init__(self, layer_names, *, host_resident=False):
        self.layer_names = list(layer_names)
        self.host_resident = host_resident


_UNSET = object()


class FakeConfig:
    def __init__(
        self,
        *,
        tensors=(),
        groups=(),
        num_blocks=0,
        pool_num_blocks_list=None,
        reported=_UNSET,
        with_num_blocks_of=True,
        hisparse_host_num_blocks=None,
    ):
        self.kv_cache_tensors = list(tensors)
        self.kv_cache_groups = list(groups)
        self.num_blocks = num_blocks
        self.pool_num_blocks_list = pool_num_blocks_list
        self.hisparse_host_num_blocks = hisparse_host_num_blocks
        if with_num_blocks_of:
            self.num_blocks_of = self._num_blocks_of
        if reported is not _UNSET:
            self._reported = reported
            self.num_blocks_by_layer = self._reported_blocks

    def _reported_blocks(self):
        return dict(self._reported) if isinstance(self._reported, dict) else self._reported

    def pool_num_blocks(self, pool_id):
        if self.pool_num_blocks_list is not None and 0 <= pool_id < len(self.pool_num_blocks_list):
            return self.pool_num_blocks_list[pool_id]
        if pool_id == 0:
            return self.num_blocks
        return self.hisparse_host_num_blocks

    def _num_blocks_of(self, tensor):
        pool_id = tensor.pool_id if tensor.pool_id is not None else int(tensor.host_resident)
        return self.pool_num_blocks(pool_id)


def _private_config(**overrides):
    tensors = overrides.pop(
        "tensors",
        [
            FakeTensor(["layers.0"], pool_id=0, block_stride=4, layer_stride=12, size=64),
            FakeTensor(["draft.0"], pool_id=1, offset=16, block_stride=4, layer_stride=20, size=64),
        ],
    )
    groups = overrides.pop(
        "groups",
        [
            FakeGroup(["layers.0"]),
            FakeGroup(["draft.0"]),
        ],
    )
    defaults = dict(tensors=tensors, groups=groups, num_blocks=3, pool_num_blocks_list=[3, 5])
    defaults.update(overrides)
    return FakeConfig(**defaults)


def test_layer_pool_blocks_derives_from_tensors_and_pool_num_blocks():
    config = _private_config()
    assert pools.layer_pool_blocks(config) == {"layers.0": 3, "draft.0": 5}
    assert pools.tensor_pool_blocks(config, config.kv_cache_tensors[0]) == 3
    assert pools.tensor_pool_blocks(config, config.kv_cache_tensors[1]) == 5


def test_layer_pool_blocks_prefers_reported_map_and_detects_conflict():
    config = _private_config(reported={"layers.0": 3, "draft.0": 5, "extra.layer": 9})
    assert pools.layer_pool_blocks(config) == {"layers.0": 3, "draft.0": 5, "extra.layer": 9}
    conflict = _private_config(reported={"layers.0": 3, "draft.0": 4})
    with pytest.raises(ValueError, match="disagrees with kv_cache_tensors"):
        pools.layer_pool_blocks(conflict)


def test_layer_pool_blocks_treats_num_blocks_by_layer_none_as_no_map():
    # Newer vLLM returns None from num_blocks_by_layer() on the legacy lane.
    private_config = _private_config(reported=None)
    assert callable(private_config.num_blocks_by_layer)
    assert pools.layer_pool_blocks(private_config) == {"layers.0": 3, "draft.0": 5}

    legacy_config = FakeConfig(
        tensors=[FakeTensor(["a"], pool_id=0)],
        groups=[FakeGroup(["a"]), FakeGroup(["b"])],
        num_blocks=11,
        reported=None,
    )
    assert callable(legacy_config.num_blocks_by_layer)
    assert pools.layer_pool_blocks(legacy_config) == {"a": 11, "b": 11}


def test_layer_pool_blocks_rejects_non_mapping_reported_value():
    config = _private_config(reported=[3, 5])
    with pytest.raises(TypeError, match="must return a mapping"):
        pools.layer_pool_blocks(config)


def test_layer_pool_blocks_old_config_without_num_blocks_of_uses_pool_list():
    config = _private_config(with_num_blocks_of=False)
    assert pools.layer_pool_blocks(config) == {"layers.0": 3, "draft.0": 5}


def test_tensor_pool_blocks_falls_back_to_pool_id_when_nothing_else_exists():
    tensors = [
        FakeTensor(["a"], pool_id=None, host_resident=False),
        FakeTensor(["host"], pool_id=None, host_resident=True),
    ]
    config = FakeConfig(
        tensors=tensors,
        groups=[FakeGroup(["a"]), FakeGroup(["host"], host_resident=True)],
        num_blocks=4,
        pool_num_blocks_list=[4, 6],
        with_num_blocks_of=False,
        hisparse_host_num_blocks=7,
    )
    assert pools.tensor_pool_blocks(config, tensors[0]) == 4
    # Host-resident tensors without pool_id use the dedicated host pool:
    # legacy pool 1; with private pools pool len(pool_num_blocks_list).
    assert pools.tensor_pool_blocks(config, tensors[1]) == 7


def test_host_resident_tensor_without_pool_id_uses_host_pool_not_device_pool():
    config = FakeConfig(
        tensors=[FakeTensor(["h"], pool_id=None, host_resident=True)],
        groups=[FakeGroup(["a"]), FakeGroup(["h"], host_resident=True)],
        num_blocks=3,
        pool_num_blocks_list=[3, 5],
        hisparse_host_num_blocks=9,
    )
    assert pools.tensor_pool_blocks(config, config.kv_cache_tensors[0]) == 9


def test_host_resident_tensor_legacy_without_hisparse_uses_num_blocks():
    config = FakeConfig(
        tensors=[FakeTensor(["h"], pool_id=None, host_resident=True)],
        groups=[FakeGroup(["h"], host_resident=True)],
        num_blocks=11,
        hisparse_host_num_blocks=None,
    )
    assert pools.tensor_pool_blocks(config, config.kv_cache_tensors[0]) == 11


def test_private_pool_geometry_uses_host_pool_id_len_pools():
    config = FakeConfig(
        tensors=[
            FakeTensor(["a"], pool_id=0, offset=0, layer_stride=12, block_stride=4, size=128),
            FakeTensor(["b"], pool_id=1, offset=16, layer_stride=20, block_stride=4, size=128),
            FakeTensor(["h"], pool_id=None, offset=64, layer_stride=40, block_stride=4, size=128, host_resident=True),
        ],
        groups=[FakeGroup(["a"]), FakeGroup(["b"]), FakeGroup(["h"], host_resident=True)],
        num_blocks=3,
        pool_num_blocks_list=[3, 5],
        hisparse_host_num_blocks=9,
    )
    assert pools.private_pool_geometry(config) == {0: (0, 12), 1: (16, 36), 2: (64, 100)}


def test_layer_pool_blocks_legacy_lane_fills_missing_layers_from_num_blocks():
    config = FakeConfig(
        tensors=[FakeTensor(["a"], pool_id=0)],
        groups=[FakeGroup(["a"]), FakeGroup(["b"])],
        num_blocks=11,
    )
    assert pools.layer_pool_blocks(config) == {"a": 11, "b": 11}


def test_layer_pool_blocks_missing_layer_fails_closed_with_private_pools():
    config = FakeConfig(
        tensors=[FakeTensor(["a"], pool_id=0)],
        groups=[FakeGroup(["a"]), FakeGroup(["b"])],
        num_blocks=3,
        pool_num_blocks_list=[3, 5],
    )
    with pytest.raises(ValueError, match="no pool block count is known"):
        pools.layer_pool_blocks(config)


def test_layer_pool_block_missing_raises_unless_fallback_given():
    blocks = {"a": 3}
    assert pools.layer_pool_block(blocks, "a") == 3
    assert pools.layer_pool_block(blocks, "missing", fallback=8) == 8
    with pytest.raises(ValueError, match="No KV pool block count"):
        pools.layer_pool_block(blocks, "missing")


@pytest.mark.parametrize(
    ("tensor_blocks", "pool_blocks", "expected"),
    [(6, 3, 2), (3, 3, 1), (5, 5, 1), (10, 2, 5)],
)
def test_transfer_block_size_scale_valid(tensor_blocks, pool_blocks, expected):
    assert pools.transfer_block_size_scale(tensor_blocks, pool_blocks, layer_name="draft.0") == expected


@pytest.mark.parametrize(
    ("tensor_blocks", "pool_blocks"),
    [(6, 5), (0, 3), (3, 0), (-3, 3), (3, -3), (True, 3)],
)
def test_transfer_block_size_scale_rejects_bad_geometry(tensor_blocks, pool_blocks):
    with pytest.raises(ValueError, match="draft.0"):
        pools.transfer_block_size_scale(tensor_blocks, pool_blocks, layer_name="draft.0")


def test_validate_private_pool_config_checks_num_blocks_and_group_count():
    assert pools.validate_private_pool_config(_private_config()) == [3, 5]
    assert pools.validate_private_pool_config(FakeConfig(num_blocks=7)) is None
    with pytest.raises(ValueError, match="smallest private pool"):
        pools.validate_private_pool_config(_private_config(num_blocks=4))
    with pytest.raises(ValueError, match="must not be empty"):
        pools.validate_private_pool_config(_private_config(pool_num_blocks_list=[], num_blocks=0))
    with pytest.raises(ValueError, match="positive integer"):
        pools.validate_private_pool_config(
            _private_config(pool_num_blocks_list=[0, 5], groups=[FakeGroup(["a"]), FakeGroup(["b"])], num_blocks=0)
        )
    with pytest.raises(ValueError, match="must equal the private pool count"):
        pools.validate_private_pool_config(
            _private_config(
                groups=[FakeGroup(["a"]), FakeGroup(["b"]), FakeGroup(["c"])],
                pool_num_blocks_list=[3],
                num_blocks=3,
            )
        )
    with pytest.raises(ValueError, match="must equal the private pool count"):
        pools.validate_private_pool_config(
            _private_config(groups=[FakeGroup(["layers.0"])], pool_num_blocks_list=[3, 5], num_blocks=3)
        )


@pytest.mark.parametrize("pool_list", [[True, 5], [3.0, 5], [3, "5"], "35", 5])
def test_pool_list_rejects_non_integer_entries(pool_list):
    config = _private_config(pool_num_blocks_list=pool_list)
    with pytest.raises(ValueError, match="integer"):
        pools.private_pool_list(config)


def test_private_pool_geometry_reports_disjoint_spans():
    config = _private_config()
    spans = pools.private_pool_geometry(config)
    assert spans == {0: (0, 12), 1: (16, 36)}
    # page_sizes override replaces the block_stride upper bound per layer.
    assert pools.private_pool_geometry(config, page_sizes={"layers.0": 8, "draft.0": 4}) == {
        0: (0, 16),
        1: (16, 36),
    }


def test_private_pool_geometry_allows_overlay_within_same_pool():
    config = _private_config(
        tensors=[
            FakeTensor(["a"], pool_id=0, offset=0, block_stride=4, layer_stride=12, size=64),
            FakeTensor(["b"], pool_id=0, offset=0, block_stride=4, layer_stride=12, size=64),
            FakeTensor(["c"], pool_id=1, offset=32, block_stride=4, layer_stride=12, size=64),
        ],
        groups=[FakeGroup(["a", "b"]), FakeGroup(["c"])],
        pool_num_blocks_list=[3, 2],
        num_blocks=2,
    )
    # Two pools: a/b overlay inside pool 0, c owns pool 1 at offset 32.
    assert pools.private_pool_geometry(config) == {0: (0, 12), 1: (32, 40)}


def test_private_pool_geometry_rejects_overlapping_pools():
    config = _private_config(
        tensors=[
            FakeTensor(["a"], pool_id=0, offset=0, block_stride=8, layer_stride=12, size=64),
            FakeTensor(["draft.0"], pool_id=1, offset=8, block_stride=8, layer_stride=12, size=64),
        ],
        groups=[FakeGroup(["a"]), FakeGroup(["draft.0"])],
    )
    with pytest.raises(ValueError, match="overlap"):
        pools.private_pool_geometry(config)


@pytest.mark.parametrize(
    ("tensors", "match"),
    [
        ([FakeTensor(["a"], pool_id=0, offset=0, block_stride=8, layer_stride=12, size=8)], "beyond its backing size"),
        ([FakeTensor(["a"], pool_id=0, offset=-1, block_stride=8, layer_stride=12, size=64)], "negative offset"),
        (
            [FakeTensor(["a"], pool_id=0, offset=0, block_stride=0, layer_stride=12, size=64)],
            "non-positive block_stride",
        ),
        ([FakeTensor(["a"], pool_id=0, offset=0, block_stride=8, layer_stride=12, size=0)], "non-positive size"),
    ],
)
def test_private_pool_geometry_rejects_invalid_descriptors(tensors, match):
    config = FakeConfig(
        tensors=tensors,
        groups=[FakeGroup(["a"])],
        num_blocks=3,
        pool_num_blocks_list=[3],
    )
    with pytest.raises(ValueError, match=match):
        pools.private_pool_geometry(config)


def test_private_pool_geometry_detects_layer_block_mismatch():
    config = _private_config()
    with pytest.raises(ValueError, match="maps to 4 pool blocks"):
        pools.private_pool_geometry(config, layer_blocks={"layers.0": 4, "draft.0": 5})


def test_private_pool_geometry_block_outermost_single_pool():
    # BLHNC: block_stride = num_layers * page, layer_stride = page. The per-layer
    # page length is layer_stride, not block_stride, so the last layer must not
    # over-run the backing by (num_layers - 1) * page.
    config = FakeConfig(
        tensors=[FakeTensor(["a", "b"], pool_id=0, offset=0, layer_stride=4, block_stride=8, size=24)],
        groups=[FakeGroup(["a", "b"])],
        num_blocks=3,
        pool_num_blocks_list=[3],
    )
    assert pools.private_pool_geometry(config) == {0: (0, 24)}


def test_private_pool_geometry_block_outermost_disjoint_pools():
    # Two block-outermost pools placed back-to-back; the second starts exactly
    # where the first ends, so an over-counted page length would flag an overlap.
    config = FakeConfig(
        tensors=[
            FakeTensor(["a", "b"], pool_id=0, offset=0, layer_stride=4, block_stride=8, size=48),
            FakeTensor(["c"], pool_id=1, offset=24, layer_stride=4, block_stride=4, size=48),
        ],
        groups=[FakeGroup(["a", "b"]), FakeGroup(["c"])],
        num_blocks=3,
        pool_num_blocks_list=[3, 3],
    )
    assert pools.private_pool_geometry(config) == {0: (0, 24), 1: (24, 36)}


def test_validate_registered_spans_accepts_full_coverage_and_rejects_holes():
    spans = {1000: [(1000, 1024), (1040, 1100)], 2000: [(2000, 2100)]}
    ranges = {1000: (1000, 1100), 2000: (2000, 2100)}
    pools.validate_registered_spans(spans, ranges)
    with pytest.raises(ValueError, match="outside the registered range"):
        pools.validate_registered_spans({1000: [(1000, 1101)]}, ranges)
    with pytest.raises(ValueError, match="no registration range"):
        pools.validate_registered_spans({3000: [(0, 1)]}, ranges)
    with pytest.raises(ValueError, match="invalid registration range"):
        pools.validate_registered_spans({1000: [(1000, 1001)]}, {1000: (1100, 1000)})


def test_tensor_pool_blocks_resolves_device_layer_group_without_pool_id():
    # A device tensor without pool_id resolves through its layer's group under
    # private pools (mirrors upstream pool_id_for_tensor), never silently pool 0.
    tensor_b = FakeTensor(["b"], pool_id=None)
    config = FakeConfig(
        tensors=[FakeTensor(["a"], pool_id=0), tensor_b],
        groups=[FakeGroup(["a"]), FakeGroup(["b"])],
        num_blocks=3,
        pool_num_blocks_list=[3, 5],
        with_num_blocks_of=False,
    )
    config.block_pool_ids = (0, 1)
    assert pools.tensor_pool_blocks(config, tensor_b) == 5
    # A layer absent from every group fails closed instead of defaulting to pool 0.
    config.block_pool_ids = (0, 1, 2)
    config.kv_cache_groups = [FakeGroup(["a"]), FakeGroup(["c"])]
    with pytest.raises(ValueError, match="do not belong to any KV cache group"):
        pools.tensor_pool_blocks(config, tensor_b)


def test_private_pool_geometry_prefers_vllm_pool_id_resolver():
    # geometry pool ids derive from pool_id_for_tensor (same resolver used by
    # num_blocks_of) so blocks and pool ids cannot disagree for a device tensor
    # that carries no explicit pool_id.
    tensor_a = FakeTensor(["a"], pool_id=0, offset=0, layer_stride=12, block_stride=4, size=64)
    tensor_b = FakeTensor(["b"], pool_id=None, offset=16, layer_stride=20, block_stride=4, size=64)
    config = FakeConfig(
        tensors=[tensor_a, tensor_b],
        groups=[FakeGroup(["a"]), FakeGroup(["b"])],
        num_blocks=3,
        pool_num_blocks_list=[3, 5],
        with_num_blocks_of=False,
    )
    config.block_pool_ids = (0, 1)
    config.pool_id_for_tensor = lambda t: config.block_pool_ids[0 if "a" in t.layers else 1]
    assert pools.tensor_pool_blocks(config, tensor_b) == 5
    assert pools.private_pool_geometry(config) == {0: (0, 12), 1: (16, 36)}
