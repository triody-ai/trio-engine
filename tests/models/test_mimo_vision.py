"""One independent image, with real attention boundaries and row/column transitions."""

import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from trio_engine.models import loader
from trio_engine.models.mimo_media import _band, _release, _screen_attention, _tile_vision


@pytest.mark.parametrize("length", [1, 63, 64, 65, 127, 128, 129, 192, 193, 337])
@pytest.mark.parametrize("width,biased", [(0, False), (64, False), (64, True)])
def test_visible_keys_and_first_position(length, width, biased):
    rng = torch.Generator().manual_seed(227)
    h, kv, d = 8, 2, 16
    q, k, v = torch.randn(length, h + 2 * kv, d, generator=rng).split((h, kv, kv), dim=1)
    sinks = torch.linspace(-12, 12, h) if biased else None
    scale = d**-0.5
    band = lru_cache(maxsize=1)(_band)
    actual = _screen_attention(q, k, v, scale, width, sinks, band)
    keys, values = (t.repeat_interleave(h // kv, dim=1) for t in (k, v))
    scores = torch.einsum("thd,khd->htk", q, keys) * scale
    if width:
        idx = torch.arange(length)
        scores.masked_fill_((idx[:, None] - idx).abs() > width, -torch.inf)
    if sinks is not None:
        scores[:, :, 0] += sinks[:, None]
    expected = torch.einsum("htk,khd->thd", scores.softmax(-1), values)
    torch.testing.assert_close(actual, expected.flatten(1), atol=2e-6, rtol=1e-5)
    if biased:
        # A previous layer's first-key bias must not leak into this one.
        again = _screen_attention(q, k, v, scale, width, -sinks, band)
        if length > width + 1:
            torch.testing.assert_close(actual[width + 1 :], again[width + 1 :], rtol=0, atol=0)
        assert band.cache_info().hits == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_tiled_release_tower_across_row_and_column_attention(dtype):
    from trio_engine.models.mimo_capture import vision_plan

    if not os.environ.get("TRIO_MIMO_REFERENCE"):
        pytest.skip("set TRIO_MIMO_REFERENCE to the pinned source and config directory")
    root = Path(os.environ["TRIO_MIMO_REFERENCE"])
    source = _release(root)
    cfg = loader.config(root)["vision_config"]
    # Preserve all 28 layers, the 4:1 GQA ratio, spatial merge and actual
    # pattern of row/column permutations. Shrink only the feature dimensions.
    cfg.update(
        hidden_size=32, intermediate_size=64, num_heads=4, num_key_value_heads=1, qk_channels=16, out_hidden_size=64
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(941)
        visual = source.MiMoVisionTransformer(SimpleNamespace(**cfg)).eval().to(dtype)
        for block in visual.blocks:
            if block.attn.sinks is not None:
                block.attn.sinks.copy_(torch.linspace(-4, 7, 4))
        cases = [
            (torch.randn(h * w, 1536), torch.tensor([[1, h, w]])) for h, w in ((18, 22), (18, 22), (8, 8), (10, 30))
        ]
    reference = [visual(*args) for args in cases]
    names = set(visual.state_dict())
    _tile_vision(visual, source)
    assert set(visual.state_dict()) == names
    for args, expected in zip(cases, reference, strict=True):
        actual = visual(*args)
        assert actual.isfinite().all()
        relative_l2 = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert relative_l2 < (1e-5 if dtype == torch.float32 else 0.03), relative_l2
    cache = visual.blocks[0].attn.band.cache_info()
    assert cache.currsize == 1
    assert cache.misses == 3
    assert cache.hits == 4 * 24 - 3
    plan = vision_plan(visual, cases[0][1])
    for pixels, grid in cases[:2]:
        torch.testing.assert_close(plan(pixels.to(dtype)), visual(pixels, grid), rtol=0, atol=0)
