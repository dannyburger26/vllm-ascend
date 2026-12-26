# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Pool-aware KV cache geometry helpers for private per-group KV pools.

A "private pool" config is a ``KVCacheConfig`` whose ``pool_num_blocks_list``
is not ``None``: each device KV cache group owns one pool and one disjoint
byte region of the worker's backing allocation.  With the list unset (legacy
lane) every device group overlays pool 0 and ``num_blocks`` is that pool's
block count.

This module stays pure Python (no torch/vLLM imports) so the rules can be
unit-tested on a host without an accelerator runtime.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "layer_pool_block",
    "layer_pool_blocks",
    "private_pool_geometry",
    "private_pool_list",
    "private_pools_enabled",
    "tensor_pool_blocks",
    "transfer_block_size_scale",
    "validate_private_pool_config",
    "validate_registered_spans",
]


def _as_positive_int(value: Any, what: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{what} must be a positive integer, got {value!r}")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{what} must be a positive integer, got {value!r}") from error
    if result <= 0:
        raise ValueError(f"{what} must be a positive integer, got {value!r}")
    return result


def private_pool_list(kv_cache_config: Any) -> list[int] | None:
    """Return the configured private pool sizes, or ``None`` on the legacy lane."""
    pool_list = getattr(kv_cache_config, "pool_num_blocks_list", None)
    if pool_list is None:
        return None
    if isinstance(pool_list, (str, bytes)):
        raise ValueError(f"pool_num_blocks_list must be a sequence of integers, got {pool_list!r}.")
    try:
        entries = list(pool_list)
    except TypeError as error:
        raise ValueError(f"pool_num_blocks_list must be a sequence of integers, got {pool_list!r}.") from error
    normalized: list[int] = []
    for index, blocks in enumerate(entries):
        if isinstance(blocks, bool):
            raise ValueError(f"pool_num_blocks_list[{index}] must be an integer, got {blocks!r}.")
        try:
            normalized.append(operator.index(blocks))
        except TypeError as error:
            raise ValueError(f"pool_num_blocks_list[{index}] must be an integer, got {blocks!r}.") from error
    return normalized


def private_pools_enabled(kv_cache_config: Any) -> bool:
    return getattr(kv_cache_config, "pool_num_blocks_list", None) is not None


def _tensor_layers(tensor: Any) -> tuple[str, ...]:
    layers = getattr(tensor, "layers", None)
    if layers is None:
        # Older vLLM revisions named the field ``shared_by``.
        layers = getattr(tensor, "shared_by", None)
    if layers is None:
        return ()
    return tuple(layers)


def _group_layers(kv_cache_config: Any) -> tuple[str, ...]:
    names: list[str] = []
    for group in getattr(kv_cache_config, "kv_cache_groups", ()) or ():
        group_names = getattr(group, "layer_names", None)
        if group_names is None:
            specs = getattr(group, "kv_cache_specs", None)
            group_names = tuple(specs.keys()) if isinstance(specs, Mapping) else ()
        for name in group_names:
            if name not in names:
                names.append(name)
    return tuple(names)


def _pool_blocks_by_id(kv_cache_config: Any, pool_id: int) -> int:
    resolver = getattr(kv_cache_config, "pool_num_blocks", None)
    if callable(resolver):
        return _as_positive_int(resolver(pool_id), f"pool {pool_id} block count")
    pool_list = getattr(kv_cache_config, "pool_num_blocks_list", None)
    if pool_list is not None and 0 <= pool_id < len(pool_list):
        return _as_positive_int(pool_list[pool_id], f"pool {pool_id} block count")
    if pool_id == 0:
        return _as_positive_int(getattr(kv_cache_config, "num_blocks", None), "num_blocks")
    host_blocks = getattr(kv_cache_config, "hisparse_host_num_blocks", None)
    if host_blocks is None:
        raise ValueError(f"No block count is defined for KV pool {pool_id}.")
    return _as_positive_int(host_blocks, f"pool {pool_id} block count")


def _host_pool_id(kv_cache_config: Any) -> int:
    """Upstream pool id of host-resident groups.

    Legacy lane: pool 1 (the pre-existing two-pool layout).  With private
    pools, device groups take pools ``0..n-1`` and host groups share pool
    ``n == len(pool_num_blocks_list)``.
    """
    pool_list = private_pool_list(kv_cache_config)
    return len(pool_list) if pool_list is not None else 1


def _as_non_negative_int(value: Any, what: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{what} must be a non-negative integer, got {value!r}")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{what} must be a non-negative integer, got {value!r}") from error
    if result < 0:
        raise ValueError(f"{what} must be a non-negative integer, got {value!r}")
    return result


def _group_layer_names(group: Any) -> tuple[str, ...]:
    names = getattr(group, "layer_names", None)
    if names is not None:
        return tuple(names)
    specs = getattr(group, "kv_cache_specs", None)
    return tuple(specs.keys()) if isinstance(specs, Mapping) else ()


def _tensor_pool_id(kv_cache_config: Any, tensor: Any) -> int:
    """Pool backing one ``KVCacheTensor``, resolved like upstream.

    Prefer ``KVCacheConfig.pool_id_for_tensor`` so ``tensor_pool_blocks``
    (which uses ``num_blocks_of``, itself built on ``pool_id_for_tensor``) and
    this helper agree on the pool id. Without the upstream resolver, mirror its
    rule: an explicit ``pool_id`` wins; otherwise a private-pool tensor resolves
    through its first layer's group, and the legacy lane falls back to
    ``int(host_resident)``.
    """
    resolver = getattr(kv_cache_config, "pool_id_for_tensor", None)
    if callable(resolver):
        return _as_non_negative_int(resolver(tensor), "KV pool id")
    pool_id = getattr(tensor, "pool_id", None)
    if pool_id is not None:
        return _as_non_negative_int(pool_id, "KV pool id")
    if private_pools_enabled(kv_cache_config):
        layers = _tensor_layers(tensor)
        if layers:
            block_pool_ids = getattr(kv_cache_config, "block_pool_ids", None)
            if block_pool_ids is not None:
                for group_id, group in enumerate(getattr(kv_cache_config, "kv_cache_groups", ()) or ()):
                    if any(layer in _group_layer_names(group) for layer in layers):
                        return _as_non_negative_int(block_pool_ids[group_id], "KV pool id")
                raise ValueError(
                    f"KV cache tensor layers {layers[:3]!r} do not belong to any KV cache group."
                )
    return _host_pool_id(kv_cache_config) if bool(getattr(tensor, "host_resident", False)) else 0


def tensor_pool_blocks(kv_cache_config: Any, tensor: Any) -> int:
    """Block count of the pool backing one ``KVCacheTensor`` descriptor."""
    # Host-resident descriptors without an explicit pool_id use the dedicated
    # host pool (pool len(pools) under private pools, pool 1 on the legacy
    # lane). Resolve that directly: num_blocks_of() treats a missing pool_id
    # as int(host_resident), which would pick a device pool under private pools.
    if getattr(tensor, "pool_id", None) is None and bool(getattr(tensor, "host_resident", False)):
        host_blocks = getattr(kv_cache_config, "hisparse_host_num_blocks", None)
        if host_blocks is not None:
            return _as_positive_int(host_blocks, "host pool block count")
        if private_pools_enabled(kv_cache_config):
            return _pool_blocks_by_id(kv_cache_config, _host_pool_id(kv_cache_config))
        return _as_positive_int(getattr(kv_cache_config, "num_blocks", None), "num_blocks")
    num_blocks_of = getattr(kv_cache_config, "num_blocks_of", None)
    if callable(num_blocks_of):
        return _as_positive_int(num_blocks_of(tensor), "tensor pool block count")
    return _pool_blocks_by_id(kv_cache_config, _tensor_pool_id(kv_cache_config, tensor))


def _tensor_layer_blocks(kv_cache_config: Any) -> dict[str, int]:
    result: dict[str, int] = {}
    for tensor in getattr(kv_cache_config, "kv_cache_tensors", ()) or ():
        layers = _tensor_layers(tensor)
        if not layers:
            continue
        blocks = tensor_pool_blocks(kv_cache_config, tensor)
        for layer_name in layers:
            previous = result.get(layer_name)
            if previous is not None and previous != blocks:
                raise ValueError(
                    f"Layer {layer_name!r} maps to conflicting KV pool block counts ({previous} and {blocks})."
                )
            result[layer_name] = blocks
    return result


def layer_pool_blocks(kv_cache_config: Any) -> dict[str, int]:
    """Resolve ``{layer_name: pool_block_count}`` for one KV cache config.

    Prefers an explicit ``KVCacheConfig.num_blocks_by_layer()`` when the vLLM
    revision provides it, then derives the same map from ``kv_cache_tensors``
    with ``num_blocks_of`` (or the descriptor's ``pool_id``).  Layers missing
    from both fall back to the global ``num_blocks`` on the legacy lane; when
    private pools are enabled a missing layer is an explicit error instead of
    silently using the smallest pool.
    """
    tensor_map = _tensor_layer_blocks(kv_cache_config)
    reported_map: dict[str, int] | None = None
    num_blocks_by_layer = getattr(kv_cache_config, "num_blocks_by_layer", None)
    if callable(num_blocks_by_layer):
        raw = num_blocks_by_layer()
        if raw is None:
            # vLLM returns None for the legacy shared-pool layout; treat it as
            # "no map" and derive the mapping from tensors/num_blocks below.
            reported_map = None
        elif not isinstance(raw, Mapping):
            raise TypeError("num_blocks_by_layer() must return a mapping of layer name to block count.")
        else:
            reported_map = {
                str(layer_name): _as_positive_int(blocks, f"pool block count for layer {layer_name!r}")
                for layer_name, blocks in raw.items()
            }
    resolved: dict[str, int] = dict(tensor_map)
    if reported_map is not None:
        for layer_name, blocks in reported_map.items():
            previous = resolved.get(layer_name)
            if previous is not None and previous != blocks:
                raise ValueError(
                    f"num_blocks_by_layer() disagrees with kv_cache_tensors for layer "
                    f"{layer_name!r}: {blocks} != {previous}."
                )
            resolved[layer_name] = blocks
    missing = [name for name in _group_layers(kv_cache_config) if name not in resolved]
    if missing:
        if private_pools_enabled(kv_cache_config):
            raise ValueError(
                "Private KV pools are enabled but no pool block count is known for layers " f"{missing!r}."
            )
        global_blocks = _as_positive_int(getattr(kv_cache_config, "num_blocks", None), "num_blocks")
        for layer_name in missing:
            resolved[layer_name] = global_blocks
    return resolved


def layer_pool_block(
    layer_blocks: Mapping[str, int],
    layer_name: str,
    *,
    fallback: int | None = None,
) -> int:
    """Return the pool block count for ``layer_name``; fail loudly when absent."""
    if layer_name in layer_blocks:
        return _as_positive_int(layer_blocks[layer_name], f"pool block count for layer {layer_name!r}")
    if fallback is not None:
        return _as_positive_int(fallback, f"fallback pool block count for layer {layer_name!r}")
    raise ValueError(
        f"No KV pool block count is known for layer {layer_name!r}; "
        "pass an explicit fallback only for legacy single-pool configurations."
    )


def transfer_block_size_scale(
    tensor_num_blocks: int,
    pool_blocks: int,
    *,
    layer_name: str = "",
    component: str = "",
) -> int:
    """Kernel-block expansion factor of a tensor relative to its layer's pool.

    ``tensor_num_blocks`` is ``cache.shape[0]`` and ``pool_blocks`` is the
    logical block count of the pool owning the layer.  The quotient must be a
    positive integer; zero/negative counts and non-multiples raise instead of
    producing a silently wrong transfer geometry.
    """
    label = f"layer {layer_name!r}" if layer_name else "KV cache tensor"
    if component:
        label = f"{label} component {component!r}"
    tensor_num_blocks = _as_positive_int(tensor_num_blocks, f"{label} tensor block count")
    pool_blocks = _as_positive_int(pool_blocks, f"{label} pool block count")
    quotient, remainder = divmod(tensor_num_blocks, pool_blocks)
    if remainder:
        raise ValueError(
            f"{label}: tensor has {tensor_num_blocks} kernel blocks, not a positive multiple "
            f"of its pool's {pool_blocks} blocks."
        )
    return quotient


def validate_private_pool_config(kv_cache_config: Any) -> list[int] | None:
    """Validate the pool list and scheduler ``num_blocks`` invariant.

    Returns the normalized pool list (or ``None`` on the legacy lane).
    """
    pool_list = private_pool_list(kv_cache_config)
    if pool_list is None:
        return None
    if not pool_list:
        raise ValueError("pool_num_blocks_list must not be empty.")
    normalized = [
        _as_positive_int(blocks, f"pool_num_blocks_list[{index}]") for index, blocks in enumerate(pool_list)
    ]
    num_blocks = getattr(kv_cache_config, "num_blocks", None)
    if num_blocks is not None and int(num_blocks) != min(normalized):
        raise ValueError(
            f"KVCacheConfig.num_blocks ({num_blocks}) must equal the smallest private pool size "
            f"({min(normalized)}), got pool_num_blocks_list={normalized}."
        )
    groups = getattr(kv_cache_config, "kv_cache_groups", ()) or ()
    device_groups = [group for group in groups if not bool(getattr(group, "host_resident", False))]
    if len(device_groups) != len(normalized):
        raise ValueError(
            f"Device KV cache group count ({len(device_groups)}) must equal the private pool count "
            f"({len(normalized)}); pool_num_blocks_list={normalized}."
        )
    return normalized


def private_pool_geometry(
    kv_cache_config: Any,
    *,
    page_sizes: Mapping[str, int] | None = None,
    layer_blocks: Mapping[str, int] | None = None,
) -> dict[int, tuple[int, int]]:
    """Return the byte span ``{pool_id: (start, end)}`` each pool occupies.

    Region offsets are relative to the backing allocation start (as stored in
    ``KVCacheTensor.offset``).  Every layer's descriptor span must fit inside
    its tensor's ``size`` (``start + (blocks - 1) * block_stride + page``),
    and spans belonging to different pools must not overlap.  Overlaps within
    one pool (shared-slot / layer-tuple layouts) remain legal.
    """
    validate_private_pool_config(kv_cache_config)
    if layer_blocks is None:
        layer_blocks = layer_pool_blocks(kv_cache_config)

    intervals_by_pool: dict[int, list[tuple[int, int]]] = {}
    for tensor in getattr(kv_cache_config, "kv_cache_tensors", ()) or ():
        layers = _tensor_layers(tensor)
        if not layers:
            continue
        blocks = tensor_pool_blocks(kv_cache_config, tensor)
        pool_id = _tensor_pool_id(kv_cache_config, tensor)

        offset = int(getattr(tensor, "offset", 0) or 0)
        size = int(getattr(tensor, "size", 0) or 0)
        layer_stride = int(getattr(tensor, "layer_stride", 0) or 0)
        block_stride = int(getattr(tensor, "block_stride", 0) or 0)
        if offset < 0:
            raise ValueError(f"KV cache tensor for layers {layers!r} has negative offset {offset}.")
        if size <= 0:
            raise ValueError(f"KV cache tensor for layers {layers!r} has non-positive size {size}.")
        if layer_stride < 0:
            raise ValueError(f"KV cache tensor for layers {layers!r} has negative layer_stride {layer_stride}.")
        if block_stride <= 0:
            raise ValueError(
                f"KV cache tensor for layers {layers!r} has non-positive block_stride {block_stride}."
            )

        tensor_end = offset
        for layer_index, layer_name in enumerate(layers):
            mapped_blocks = layer_blocks.get(layer_name)
            if mapped_blocks is not None and int(mapped_blocks) != blocks:
                raise ValueError(
                    f"Layer {layer_name!r} maps to {mapped_blocks} pool blocks but its descriptor "
                    f"declares {blocks}."
                )
            if page_sizes is not None and layer_name in page_sizes:
                page_len = _as_positive_int(page_sizes[layer_name], f"page size for layer {layer_name!r}")
            else:
                # One of the two strides is the per-layer page length for both
                # supported layouts: layer-outermost has layer_stride = blocks *
                # page, block-outermost has block_stride = num_layers * page.
                page_len = min(layer_stride, block_stride) if layer_stride > 0 else block_stride
            start = offset + layer_index * layer_stride
            end = start + (blocks - 1) * block_stride + page_len
            if end > size:
                raise ValueError(
                    f"KV cache region for layer {layer_name!r} (pool {pool_id}) ends at byte {end}, "
                    f"beyond its backing size {size}."
                )
            tensor_end = max(tensor_end, end)
        intervals_by_pool.setdefault(pool_id, []).append((offset, tensor_end))

    pool_spans = {
        pool_id: (min(start for start, _ in spans), max(end for _, end in spans))
        for pool_id, spans in intervals_by_pool.items()
    }
    intervals = sorted(
        (start, end, pool_id) for pool_id, spans in intervals_by_pool.items() for start, end in spans
    )
    for index, (start, end, pool_id) in enumerate(intervals):
        for other_start, other_end, other_pool in intervals[index + 1 :]:
            if other_start >= end:
                break
            if other_pool != pool_id and other_start < end and start < other_end:
                raise ValueError(
                    f"Private KV pools {pool_id} ({start}, {end}) and {other_pool} "
                    f"({other_start}, {other_end}) overlap in the backing allocation."
                )
    return pool_spans


def validate_registered_spans(
    spans_by_storage: Mapping[int, Iterable[tuple[int, int]]],
    register_ranges: Mapping[int, tuple[int, int]],
    *,
    context: str = "",
) -> None:
    """Check every cache tensor byte span falls inside its registered range."""
    prefix = f"{context}: " if context else ""
    for storage_key, spans in spans_by_storage.items():
        if storage_key not in register_ranges:
            raise ValueError(f"{prefix}no registration range covers storage {storage_key}.")
        register_start, register_end = register_ranges[storage_key]
        if register_end <= register_start:
            raise ValueError(
                f"{prefix}invalid registration range [{register_start}, {register_end}) for storage {storage_key}."
            )
        for start, end in spans:
            if start < register_start or end > register_end:
                raise ValueError(
                    f"{prefix}KV cache span [{start}, {end}) is outside the registered range "
                    f"[{register_start}, {register_end}) for storage {storage_key}."
                )
