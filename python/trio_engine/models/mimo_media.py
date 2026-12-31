"""MiMo-V2.6-Flash-RL image and independent PCM encoders for the native Trio worker."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import ImageOps
from safetensors import safe_open

from . import loader
from .mimo_input import image_grid

# Only the two encoder source files from the revision in mimo_input. Do
# not resolve arbitrary Python modules from a caller-supplied model folder.
_SOURCES = {
    "configuration_mimo_v2": "773062ac9850b908eb54751b3e4dbe00e653c0e80595599409e97d0c1af2ce3e",
    "modeling_mimo_v2": "a8c3cb3aae473bcc15f023010547c919f15eba6546e6ed7efb61a8937b12f3ad",
}


def _release(path):
    sources = {}
    for name, digest in _SOURCES.items():
        raw = (path / (name + ".py")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"expected the pinned MiMo-V2.6-Flash-RL release of {name}")
        sources[name] = raw
    package = "_trio_mimo_9ab15d2"
    if package + ".modeling_mimo_v2" in sys.modules:
        return importlib.import_module(package + ".modeling_mimo_v2")
    sys.modules[package] = ModuleType(package)
    try:
        for name, raw in sources.items():
            key = package + "." + name
            module = sys.modules[key] = ModuleType(key)
            module.__file__ = str(path / (name + ".py"))
            module.__package__ = package
            exec(compile(raw, module.__file__, "exec"), vars(module))
        return module
    except BaseException:
        for name in sources:
            sys.modules.pop(package + "." + name, None)
        sys.modules.pop(package, None)
        raise


def _towers(source, cfg):
    audio = SimpleNamespace(**cfg["audio_config"])
    towers = torch.nn.Module()
    towers.visual = source.MiMoVisionTransformer(SimpleNamespace(**cfg["vision_config"]))
    # The published RL shard uses RMSNorm and two bias-free projections
    # here. The generic HF constructor instead creates three extra biases.
    merger = towers.visual.merger
    merger.ln_q = torch.nn.RMSNorm(cfg["vision_config"]["hidden_size"], eps=1e-6)
    merger.mlp[0].bias = merger.mlp[2].bias = None
    towers.audio_encoder = source.MiMoAudioEncoder(audio)
    # Qwen's unused text lookup is absent in the released audio encoder.
    towers.audio_encoder.input_local_transformer.embed_tokens = None
    towers.speech_embeddings = source._build_speech_embeddings(audio)
    return towers


def _load(module, path, files, device, dtype):
    # Read just the shard(s) holding the towers. Reusing loader.tensors
    # here would prefetch the entire decoder once before loading it again.
    wanted = module.state_dict()
    found = {}
    for file in files:
        if Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError("unexpected MiMo media shard name")
        with safe_open(path / file, framework="pt", device="cpu") as sf:
            for name in wanted.keys() & set(sf.keys()):
                value = sf.get_tensor(name)
                # RVQ codebooks are searched in FP32. Preserve their original
                # precision through loading, including the first encode.
                cast = value.is_floating_point() and ".quantizer." not in name
                found[name] = value.to(device=device, dtype=dtype if cast else value.dtype)
    module.load_state_dict(found, strict=True, assign=True)
    return module.eval().requires_grad_(False).to(device=device)


def _pixels(image):
    """One screen, 16x16 RGB patches, two temporal copies, 2x2 spatial merge."""
    image = ImageOps.exif_transpose(image) if image.getexif().get(274, 1) != 1 else image
    a, b = image_grid(*image.size)
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()
    x = F.interpolate(x[None], (b * 32, a * 32), mode="bilinear", align_corners=False)[0]
    x.sub_(x.new_tensor([123.675, 116.28, 103.53])[:, None, None])
    x.div_(x.new_tensor([58.395, 57.12, 57.375])[:, None, None])
    # Group the four spatial neighbours together before flattening time.
    blocks = x.reshape(3, b, 2, 16, a, 2, 16).permute(1, 4, 2, 5, 0, 3, 6)
    return blocks.unsqueeze(-3).expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(4 * a * b, -1), torch.tensor(
        [[1, b * 2, a * 2]]
    )


def _band(length, width, group, device, dtype):
    """One additive mask per tile, shared by all KV heads and local layers."""
    tiles = (length + width - 1) // width
    row = torch.arange(width, device=device)[:, None]
    col = torch.arange(3 * width, device=device)[None, :] - width
    start = torch.arange(tiles, device=device)[:, None, None] * width
    hidden = ((row - col).abs() > width) | (start + col < 0) | (start + col >= length)
    mask = torch.zeros(hidden.shape, device=device, dtype=dtype).masked_fill_(hidden, -torch.inf)
    return mask.repeat_interleave(group, dim=1).unsqueeze(1)


def _local_sdpa(query, keys, values, mask, scale, sinks):
    if sinks is not None:
        # Each RL head has a learned logit with no value, even when its
        # window excludes patch zero. A zero K/V adds it only to the
        # softmax denominator. Never modify the shared window mask.
        tiles, kv, rows, _ = query.shape
        group = sinks.numel() // kv
        bias = sinks.to(query.dtype).view(kv, 1, group).expand(-1, rows // group, -1)
        tail = bias.reshape(1, kv, rows, 1).expand(tiles, -1, -1, -1)
        keys, values = (F.pad(t, (0, 0, 0, 1)) for t in (keys, values))
        mask = torch.cat((mask.expand(-1, kv, -1, -1), tail), dim=-1)
    return F.scaled_dot_product_attention(query, keys, values, attn_mask=mask, scale=scale)


def _screen_attention(q, k, v, scale, width, sinks, band):
    """A single screen. Fold each local KV head's query group into its tile."""
    length, heads, dim = q.shape
    kv = k.shape[1]
    group = heads // kv
    if width <= 0 or band is None:
        # Keep the release's full-attention layout. Folding heads into an
        # already long query hurts throughput here. No lengths.tolist() sync.
        query, keys, values = (t.transpose(0, 1)[None] for t in (q, k, v))
        if group > 1:
            keys, values = (t.repeat_interleave(group, dim=1) for t in (keys, values))
        if width > 0:
            idx = torch.arange(length, device=q.device)
            mask = q.new_zeros((length, length)).masked_fill_((idx[:, None] - idx).abs() > width, -torch.inf)
            y = _local_sdpa(query, keys, values, mask[None, None], scale, sinks)
        else:
            y = F.scaled_dot_product_attention(query, keys, values, scale=scale)
        return y[0].transpose(0, 1).reshape(length, -1)

    # Queries [i, i+W) see only [i-W, i+2W). Unfold returns overlapping
    # views. No padding position is visible, including at the last short tile.
    pad = -length % width
    query = F.pad(q, (0, 0, 0, 0, 0, pad)) if pad else q
    query = query.view(-1, width, kv, group, dim).transpose(1, 2).reshape(-1, kv, width * group, dim)

    def windows(t):
        padded = F.pad(t, (0, 0, 0, 0, width, width + pad))
        return padded.unfold(0, 3 * width, width).transpose(-1, -2)

    keys, values = windows(k), windows(v)
    mask = band(length, width, group, q.device, q.dtype)
    result = _local_sdpa(query, keys, values, mask, scale, sinks)
    return result.reshape(-1, kv, width, group, dim).transpose(1, 2).reshape(-1, heads * dim)[:length]


class _ScreenAttention(torch.nn.Module):
    """Keep the release tower's projections, rotary convention and row/column ordering."""

    def __init__(self, attn, rotate, band):
        super().__init__()
        self.qkv, self.proj, self.sinks = attn.qkv, attn.proj, attn.sinks
        self.heads, self.kv, self.dim = attn.num_heads, attn.num_kv_heads, attn.head_dim
        self.window, self.scale = attn.window_size, attn.scaling
        self.rotate, self.band = rotate, band

    def forward(self, hidden_states, cu_seqlens, position_embeddings, full_attn=False):
        if cu_seqlens.numel() != 2:
            raise ValueError("expected one screen per MiMo attachment")
        width = 0 if full_attn else self.window
        if width <= 0 and self.sinks is not None:
            raise ValueError("unexpected MiMo global vision bias")
        x = self.qkv(hidden_states).view(len(hidden_states), -1, self.dim)
        q, k, v = x.split((self.heads, self.kv, self.kv), dim=1)
        q, k = self.rotate(q, k, *position_embeddings)
        return self.proj(_screen_attention(q, k, v, self.scale, width, self.sinks, self.band))


def _tile_vision(visual, source, *, tiled=True):
    # A resolution change replaces the mask. Cache no image-dependent data.
    band = lru_cache(maxsize=1)(_band) if tiled else None
    for block in visual.blocks:
        # The generic HF forward adds the sink to patch zero, so local
        # attention needs the RL correction even when tiling is disabled.
        if not tiled and block.attn.sinks is None:
            continue
        block.attn = _ScreenAttention(block.attn, source._apply_rotary_pos_emb_vision, band).eval()


class _AudioAttention(torch.nn.Module):
    """Keep the pinned projection and rotary semantics. Bucket only single-clip SDPA."""

    tile = 128
    limit = 3 * tile

    def __init__(self, attn, rotate):
        super().__init__()
        self.attn, self.rotate = attn, rotate

    def _attention(self, q, k, v):
        a = self.attn
        # Both supported masks are causal. Real queries cannot see a padded key.
        mask = a._build_attn_mask(q.size(2), q.device, q.dtype)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=a.scaling)

    @torch.inference_mode()
    def warmup(self):
        a = self.attn
        for rows in range(self.tile, self.limit + 1, self.tile):
            qkv = a.q_proj.weight.new_zeros((3, 1, a.num_heads, rows, a.head_dim))
            self._attention(*qkv.unbind())

    def forward(self, hidden_states, cu_seqlens, max_seqlen, rope_position_embeddings=None):
        a, n = self.attn, len(hidden_states)
        if cu_seqlens.numel() != 2 or not 0 < n <= self.limit or n != max_seqlen:
            return a(hidden_states, cu_seqlens, max_seqlen, rope_position_embeddings)
        q, k, v = (proj(hidden_states).view(n, a.num_heads, a.head_dim) for proj in (a.q_proj, a.k_proj, a.v_proj))
        if rope_position_embeddings is not None:
            q, k = self.rotate(q, k, *rope_position_embeddings)

        def padded(t):
            x = t.transpose(0, 1)[None]
            pad = -n % self.tile
            return F.pad(x, (0, 0, 0, pad)) if pad else x.contiguous()

        out = self._attention(padded(q), padded(k), padded(v))
        return a.out_proj(out[0, :, :n].transpose(0, 1).reshape(n, -1))


def _tile_audio(encoder, source, device, dtype):
    if (
        os.getenv("TRIO_MIMO_TILED_AUDIO") != "1"
        or os.getenv("TRIO_REFERENCE_KERNELS")
        or dtype != torch.bfloat16
        or torch.device(device).type != "cuda"
        or torch.cuda.get_device_capability(device) != (10, 3)
        or not encoder.layers
    ):
        return None
    for layer in encoder.layers:
        a = layer.self_attn
        if not a.causal or (a.num_heads, a.head_dim) != (16, 64) or a.window_size not in ((128, 0), (-1, -1)):
            return None
    masks = {}
    for layer in encoder.layers:
        a = layer.self_attn
        layer.self_attn = _AudioAttention(a, source._at_apply_rotary_pos_emb).eval()
        masks.setdefault(a.window_size, layer.self_attn)

    def warmup():
        for block in masks.values():
            block.warmup()

    return warmup


class Encoders:
    def __init__(self, path, device="cuda", dtype=torch.bfloat16, *, eager=False):
        from torchaudio.transforms import MelSpectrogram, Resample

        path = Path(path)
        source = _release(path)
        cfg = loader.config(path)
        towers = _towers(source, cfg)
        index = json.loads((path / "model.safetensors.index.json").read_bytes())["weight_map"]
        files = {index[name] for name in towers.state_dict()}
        self.towers = _load(towers, path, files, device, dtype)
        self.tiled = not os.environ.get("TRIO_REFERENCE_KERNELS") and os.getenv("TRIO_MIMO_TILED_VISION", "1") == "1"
        _tile_vision(self.towers.visual, source, tiled=self.tiled)
        audio = path / "audio_tokenizer"
        codec = source.MiMoAudioTokenizer(source.MiMoAudioTokenizerConfig(**loader.config(audio)))
        self.codec = _load(codec, audio, ["model.safetensors"], device, dtype)
        self.warm_audio = _tile_audio(self.codec.encoder, source, device, dtype)
        self.mel = MelSpectrogram(sample_rate=24000, n_fft=960, hop_length=240, n_mels=128, power=1.0)
        self.resample = Resample(16000, 24000)
        self.graphs = None
        if (
            not eager
            and self.tiled
            and torch.device(device).type == "cuda"
            and os.getenv("TRIO_MIMO_MEDIA_GRAPHS") == "1"
        ):
            from .mimo_capture import MediaGraphs

            self.graphs = MediaGraphs()

    @torch.inference_mode()
    def __call__(self, kind, value):
        if kind == "image":
            visual = self.towers.visual
            pixels, grid = _pixels(value)
            if self.graphs is not None and value.size == (1024, 662):
                from .mimo_capture import vision_plan

                key = ("image", tuple(grid[0].tolist()))
                return self.graphs.run(key, pixels, visual.patch_embed.proj.weight, lambda: vision_plan(visual, grid))
            return visual(pixels, grid)
        samples, rate = value
        if kind != "audio" or rate not in (16000, 24000):
            raise ValueError("expected 16 or 24 kHz audio")
        wave = torch.from_numpy(samples)
        if rate == 16000:
            wave = self.resample(wave)
        # Separate clips keep their own STFT padding and final RVQ group.
        mel = self.mel(wave).clamp_min_(1e-7).log_().T
        # 200, 250 and 333 ms observations. A different duration takes the
        # full encoder path without changing the length or padding the cut.
        if self.graphs is not None and len(mel) in (21, 26, 34):
            from .mimo_capture import audio_plan

            encoder = self.codec.encoder
            return self.graphs.run(
                ("audio", len(mel)), mel, encoder.conv1.weight, lambda: audio_plan(encoder, self.towers, len(mel))
            )
        return self.towers.audio_encoder.get_audio_feature([mel], self.towers.speech_embeddings, self.codec.encoder)
