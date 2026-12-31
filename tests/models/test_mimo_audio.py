"""Bounded attention layouts for a single causal audio clip."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from trio_engine.models.mimo_media import _AudioAttention, _release, _tile_audio


@pytest.mark.parametrize("length", [1, 11, 127, 128, 129, 255, 256, 257, 384])
@pytest.mark.parametrize("width", [-1, 128])
def test_clip_boundaries(length, width):
    class Attention(torch.nn.Module):
        num_heads, head_dim, scaling = 2, 4, 0.5
        q_proj = k_proj = v_proj = out_proj = torch.nn.Identity()

        def _build_attn_mask(self, n, device, dtype):
            rows = torch.arange(n, device=device)
            delta = rows[:, None] - rows
            hidden = (delta < 0) | ((width > 0) & (delta > width))
            return torch.zeros_like(delta, dtype=dtype).masked_fill_(hidden, -torch.inf)

    block = _AudioAttention(Attention(), None)
    x = torch.randn(length, 8, generator=torch.Generator().manual_seed(139))
    actual = block(x, torch.tensor([0, length]), length)
    q = x.view(length, 2, 4).transpose(0, 1)
    expected = F.scaled_dot_product_attention(q, q, q, attn_mask=block.attn._build_attn_mask(length, x.device, x.dtype))
    torch.testing.assert_close(actual, expected.transpose(0, 1).reshape_as(x))


@pytest.mark.parametrize("cu", [[0, 385], [0, 3, 9], [0, 2048], [0, 0]])
def test_packed_and_unbounded_inputs_use_release(cu):
    class Release(torch.nn.Module):
        def forward(self, x, offsets, longest, rope_position_embeddings):
            assert offsets.tolist() == cu and rope_position_embeddings == "positions"
            return x + 42

    x = torch.zeros(cu[-1], 8)
    out = _AudioAttention(Release(), None)(x, torch.tensor(cu), cu[-1], "positions")
    assert torch.equal(out, x + 42)


def test_activation_is_explicit_and_device_local(monkeypatch):
    fake = SimpleNamespace(causal=True, num_heads=16, head_dim=64, window_size=(128, 0))
    block = SimpleNamespace(self_attn=fake)
    cuda = torch.device("cuda:1")
    source = SimpleNamespace(_at_apply_rotary_pos_emb=None)
    encoder = SimpleNamespace(layers=[block])
    monkeypatch.delenv("TRIO_MIMO_TILED_AUDIO", raising=False)
    monkeypatch.delenv("TRIO_REFERENCE_KERNELS", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3) if device == cuda else (10, 0))
    assert _tile_audio(encoder, source, cuda, torch.bfloat16) is None
    monkeypatch.setenv("TRIO_MIMO_TILED_AUDIO", "1")
    for device, dtype in (
        (torch.device("cuda:0"), torch.bfloat16),
        (cuda, torch.float16),
        (torch.device("cpu"), torch.bfloat16),
    ):
        assert _tile_audio(encoder, source, device, dtype) is None
    monkeypatch.setenv("TRIO_REFERENCE_KERNELS", "1")
    assert _tile_audio(encoder, source, cuda, torch.bfloat16) is None
    assert block.self_attn is fake
    monkeypatch.delenv("TRIO_REFERENCE_KERNELS")
    assert callable(_tile_audio(encoder, source, cuda, torch.bfloat16))
    assert isinstance(block.self_attn, _AudioAttention)


def test_pinned_release_with_rotary_and_real_mask(monkeypatch):
    if not os.getenv("TRIO_MIMO_REFERENCE"):
        pytest.skip("set TRIO_MIMO_REFERENCE to the pinned source and config directory")
    source = _release(Path(os.environ["TRIO_MIMO_REFERENCE"]))
    rng = torch.Generator().manual_seed(139)
    layouts = []
    orig = F.scaled_dot_product_attention

    def capture(q, k, v, **kwargs):
        layouts.append((q.shape, q.stride(), kwargs["attn_mask"].stride()))
        return orig(q, k, v, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", capture)
    for window in ((128, 0), (-1, -1)):
        layer = source.AudioTokenizerAttention(32, 4, window, True).eval()
        block = _AudioAttention(layer, source._at_apply_rotary_pos_emb)
        layouts.clear()
        block.warmup()
        warmed = set(layouts)
        assert {shape[2] for shape, _, _ in warmed} == {128, 256, 384}
        for n in (11, 128, 129, 154, 256, 284, 296, 384):
            x = torch.randn(n, 32, generator=rng)
            phase = torch.randn(n, 8, generator=rng)
            args = x, torch.tensor([0, n]), n, (phase.cos(), phase.sin())
            expected = layer(*args)
            actual = block(*args)
            torch.testing.assert_close(actual, expected)
            assert layouts[-1] in warmed


def test_short_clip_graph_plans_keep_the_same_codes():
    from trio_engine.models import loader
    from trio_engine.models.mimo_capture import audio_plan

    if not os.getenv("TRIO_MIMO_REFERENCE"):
        pytest.skip("set TRIO_MIMO_REFERENCE to the pinned source and config directory")
    root = Path(os.environ["TRIO_MIMO_REFERENCE"])
    source = _release(root)
    cfg = loader.config(root / "audio_tokenizer")
    cfg.update(d_model=32, encoder_attention_heads=4, encoder_ffn_dim=64, encoder_layers=4)
    encoder = source.MiMoAudioTokenizer(source.MiMoAudioTokenizerConfig(**cfg)).encoder.eval()
    assert {layer.self_attn.window_size for layer in encoder.layers} == {(128, 0), (-1, -1)}
    towers = SimpleNamespace(
        audio_encoder=SimpleNamespace(_process_audio_codes=lambda codes, _: codes), speech_embeddings=None
    )
    rng = torch.Generator().manual_seed(141)
    clips = [torch.randn(n, 128, generator=rng) for n in (21, 26, 34)]

    def run():
        return [audio_plan(encoder, towers, len(mel))(mel) for mel in clips]

    expected = run()
    for layer in encoder.layers:
        layer.self_attn = _AudioAttention(layer.self_attn, source._at_apply_rotary_pos_emb)
    for before, after in zip(expected, run()):
        assert torch.equal(before, after)
