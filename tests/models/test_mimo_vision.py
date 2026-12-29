"""One independent image, with real attention boundaries and row/column transitions."""

import os
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from trio_engine.models import loader
from trio_engine.models.mimo_media import _band, _release, _screen_attention, _tile_vision, _towers


@pytest.mark.parametrize("length", [1, 63, 64, 65, 127, 128, 129, 192, 193, 337])
@pytest.mark.parametrize("width,biased", [(0, False), (64, False), (64, True)])
def test_visible_keys_and_sink(length, width, biased):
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
        scores = torch.cat((scores, sinks[:, None, None].expand(-1, length, 1)), dim=-1)
    expected = torch.einsum("htk,khd->thd", scores.softmax(-1)[..., :length], values)
    dense = _screen_attention(q, k, v, scale, width, sinks, None)
    for output in (actual, dense):
        torch.testing.assert_close(output, expected.flatten(1), atol=2e-6, rtol=1e-5)
    if biased:
        # The shared mask must not cache another layer's sink.
        again = _screen_attention(q, k, v, scale, width, -sinks, band)
        torch.testing.assert_close(again, _screen_attention(q, k, v, scale, width, -sinks, None))
        assert band.cache_info().hits == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sink_absorbs_mass_even_when_key_zero_is_invisible(dtype):
    # Every visible value is one. Biasing a real key would always return one.
    q = torch.zeros(194, 4, 8, dtype=dtype)
    k = q[:, :1]
    sinks = torch.full((4,), 5.0, dtype=dtype)
    rows = torch.arange(len(q))
    visible = ((rows[:, None] - rows).abs() <= 64).sum(1)
    expected = visible / (visible + sinks[0].float().exp())
    for band in (_band, None):
        actual = _screen_attention(q, k, torch.ones_like(k), 0.5, 64, sinks, band)
        torch.testing.assert_close(actual, expected.to(dtype)[:, None].expand_as(actual))


@pytest.fixture
def release():
    if not os.environ.get("TRIO_MIMO_REFERENCE"):
        pytest.skip("set TRIO_MIMO_REFERENCE to the pinned source and config directory")
    root = Path(os.environ["TRIO_MIMO_REFERENCE"])
    return _release(root), loader.config(root)


def test_rl_merger_and_local_sinks(release):
    source, cfg = release
    with torch.device("meta"):
        visual = _towers(source, cfg).visual
    # The 9ab15d2 RL shard has no merger biases. Only the 24 local
    # attention blocks carry an independently learned sink per query head.
    assert set(visual.merger.state_dict()) == {"ln_q.weight", "mlp.0.weight", "mlp.2.weight"}
    assert isinstance(visual.merger.ln_q, torch.nn.RMSNorm)
    assert len(visual.blocks) - len(visual.fullatt_block_indexes) == 24
    for i, block in enumerate(visual.blocks):
        if i in visual.fullatt_block_indexes:
            assert block.attn.sinks is None
        else:
            assert block.attn.sinks.shape == (cfg["vision_config"]["num_heads"],)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_tiled_release_tower_across_row_and_column_attention(dtype, release):
    from trio_engine.models.mimo_capture import vision_plan

    source, config = release
    cfg = config["vision_config"]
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
    # The generic HF code biases key zero. Compare against dense RL attention,
    # including the unchanged release implementation for global layers.
    eager = deepcopy(visual)
    _tile_vision(eager, source, tiled=False)
    reference = [eager(*args) for args in cases]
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
