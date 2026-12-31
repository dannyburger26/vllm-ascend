# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the per-pool mixed-precision zeroing decision (no NPU/vLLM)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

_SRC = Path(__file__).resolve().parents[4] / "container-vllm/vllm/v1/core/kv_cache_planning.py"


class AttentionSpec:
    def __init__(self, dtype, kv_quant_mode=None):
        self.dtype = dtype
        self.kv_quant_mode = kv_quant_mode


class MambaSpec:
    pass


def _load():
    tree = ast.parse(_SRC.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_needs_kv_cache_zeroing")
    ns = {"AttentionSpec": AttentionSpec, "MambaSpec": MambaSpec}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(_SRC), "exec"), ns)
    return ns["_needs_kv_cache_zeroing"]


needs = _load()


def _group(*specs, host_resident=False):
    return SimpleNamespace(kv_cache_specs={str(i): s for i, s in enumerate(specs)}, host_resident=host_resident)


def test_cross_group_mixed_precision_needs_no_zeroing_with_private_pools():
    target = _group(AttentionSpec("fp8"), AttentionSpec("fp8"))
    draft = _group(AttentionSpec("bf16"), AttentionSpec("bf16"))
    assert needs([target, draft], private_pools=True) is False


def test_cross_group_mixed_precision_still_needs_zeroing_on_shared_pool():
    target = _group(AttentionSpec("fp8"))
    draft = _group(AttentionSpec("bf16"))
    assert needs([target, draft]) is True


def test_one_group_with_two_precisions_still_needs_zeroing_with_private_pools():
    group = _group(AttentionSpec("fp8"), AttentionSpec("bf16"))
    assert needs([group], private_pools=True) is True


def test_mamba_still_needs_zeroing_with_private_pools():
    mamba = _group(MambaSpec())
    assert needs([mamba], private_pools=True) is True


def test_host_resident_groups_do_not_count():
    host = _group(AttentionSpec("fp32"), host_resident=True)
    device = _group(AttentionSpec("fp8"))
    assert needs([host, device], private_pools=True) is False
