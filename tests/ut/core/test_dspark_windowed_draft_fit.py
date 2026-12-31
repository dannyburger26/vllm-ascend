# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the windowed-draft page fit (PR #28812 port to MLA targets)."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

_SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/core/kv_cache_config_builder.py"


@dataclass(frozen=True)
class AttentionSpec:
    block_size: int
    per_token: int
    page_size_padded: int | None = None
    tokens_per_state: int = 1
    alignment: int = 1

    @property
    def unpadded_page_size_bytes(self):
        return self.block_size * self.per_token

    @property
    def page_size_bytes(self):
        return self.page_size_padded or self.unpadded_page_size_bytes

    def get_block_stride_alignment(self):
        return self.alignment


@dataclass(frozen=True)
class MLAAttentionSpec(AttentionSpec):
    pass


class SlidingWindowManager:
    pass


class FullAttentionManager:
    pass


@dataclass
class Config:
    spec: object
    manager_cls: type = FullAttentionManager
    is_draft: bool = False


def _load():
    tree = ast.parse(_SOURCE.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_fit_windowed_draft_pages")
    ns = {
        "AttentionSpec": AttentionSpec,
        "MLAAttentionSpec": MLAAttentionSpec,
        "SlidingWindowManager": SlidingWindowManager,
        "replace": replace,
    }
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(_SOURCE), "exec"), ns)
    return ns["_fit_windowed_draft_pages"]


fit = _load()
TARGET_TOKENS = 576           # MLA fp8 per layer per token
DRAFT_TOKENS = 12288          # 5-layer GQA draft K+V bf16 per layer per token


def _configs(block_size=4096, draft_block=4096, draft_manager=SlidingWindowManager):
    target = Config(spec=MLAAttentionSpec(block_size=block_size, per_token=TARGET_TOKENS))
    draft = Config(
        spec=AttentionSpec(
            block_size=draft_block,
            per_token=DRAFT_TOKENS,
            alignment=DRAFT_TOKENS,
        ),
        manager_cls=draft_manager,
        is_draft=True,
    )
    return {"target": target, "draft": draft}


def test_draft_block_shrinks_to_fit_target_page():
    out = fit(None, _configs())
    target_page = 4096 * TARGET_TOKENS
    assert out["target"] is not None
    draft = out["draft"]
    assert draft.spec.block_size == 128
    assert draft.spec.page_size_padded == target_page
    assert draft.manager_cls is SlidingWindowManager


def test_no_draft_is_unchanged():
    configs = {"target": Config(spec=MLAAttentionSpec(block_size=4096, per_token=TARGET_TOKENS))}
    assert fit(None, configs) is configs


def test_draft_already_fits_is_only_padded():
    configs = _configs(block_size=4096, draft_block=128)
    out = fit(None, configs)
    assert out["draft"].spec.block_size == 128
    assert out["draft"].spec.page_size_padded == 4096 * TARGET_TOKENS


def test_non_sliding_window_draft_is_left_alone():
    configs = _configs(draft_manager=FullAttentionManager)
    assert fit(None, configs) is configs


def test_small_target_block_is_scaled_to_fit_draft_page():
    for block_size in (128, 256):
        out = fit(None, _configs(block_size=block_size, draft_block=block_size))
        assert out["target"].spec.block_size == 2816
        assert out["target"].spec.page_size_bytes == 2816 * TARGET_TOKENS
        assert out["draft"].spec.block_size == 128
        assert out["draft"].spec.page_size_padded == 2816 * TARGET_TOKENS


def test_target_scaling_preserves_non_max_target_specs():
    configs = _configs(block_size=256, draft_block=256)
    configs["indexer"] = Config(
        spec=MLAAttentionSpec(block_size=256, per_token=TARGET_TOKENS // 2)
    )
    out = fit(None, configs)
    assert out["target"].spec.block_size == 2816
    assert out["indexer"].spec.block_size == 256
    assert out["draft"].spec.page_size_padded == 2816 * TARGET_TOKENS


def test_mla_draft_spec_is_refused():
    configs = _configs()
    configs["draft"] = Config(
        spec=MLAAttentionSpec(block_size=4096, per_token=TARGET_TOKENS),
        manager_cls=SlidingWindowManager,
        is_draft=True,
    )
    assert fit(None, configs) is configs
