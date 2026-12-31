"""Tiny hybrid MiMo checkpoints and an independent one-shot Trio decoder."""

import json

import numpy as np
import torch
from safetensors.torch import save_file

from trio_engine import pipeline
from trio_engine.engine import Engine
from trio_engine.models.mimo_native import MiMo
from trio_engine.recipe import START


def checkpoint(path, packed=False, *, release_heads=False, vocab_size=53):
    """A tiny three-layer hybrid with the same tensor names and mixed storage as the release."""
    d, v = (192, 128) if release_heads else (16, 8)
    config = dict(
        model_type="mimo_v2",
        hidden_size=64,
        vocab_size=vocab_size,
        max_position_embeddings=256,
        eos_token_id=52,
        num_hidden_layers=3,
        layernorm_epsilon=1e-6,
        attention_projection_layout="fused_qkv",
        num_attention_heads=8,
        num_key_value_heads=4 if packed else 1,
        head_dim=d,
        v_head_dim=v,
        swa_num_key_value_heads=8 if packed else 2,
        swa_num_attention_heads=8,
        swa_head_dim=d,
        swa_v_head_dim=v,
        add_swa_attention_sink_bias=True,
        hybrid_layer_pattern=[0, 1, 0],
        attention_value_scale=0.707,
        sliding_window=128 if release_heads else 4,
        rope_theta=10000000.0,
        swa_rope_theta=10000.0,
        partial_rotary_factor=0.334 if release_heads else 0.5,
        moe_layer_freq=[0, 1, 1],
        n_routed_experts=4,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        num_experts_per_tok=2,
        intermediate_size=128,
        moe_intermediate_size=64,
    )
    rng = np.random.default_rng(171)
    weights = {}
    expected = {}

    def store(name, value):
        weights[name] = expected[name] = value

    def noise(*shape):
        return torch.tensor(rng.standard_normal(shape), dtype=torch.float32)

    def projection(name, n, k, parts=None):
        if not packed:
            store(name + ".weight", noise(n, k) / 8)
        elif "experts" in name:
            codes = rng.integers(16, size=(n, k), dtype=np.uint8)
            powers = rng.integers(-7, -3, size=(n, k // 32))
            weights[name + ".weight"] = torch.from_numpy(codes[:, ::2] + 16 * codes[:, 1::2])
            weights[name + ".weight_scale"] = torch.from_numpy((powers + 127).astype(np.uint8))
            lut = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
            expected[name + ".weight"] = torch.tensor(
                np.ldexp(lut[codes], powers.repeat(32, axis=1)), dtype=torch.float32
            )
        else:
            shards = config["num_key_value_heads"] if parts else 1
            size = n // shards
            scales = noise(shards * ((size + 127) // 128), (k + 127) // 128).abs() + 1
            fp8 = (noise(n, k) / 12).to(torch.float8_e4m3fn)
            weights[name + ".weight_scale_inv"] = scales
            weights[name + ".weight"] = fp8
            rows = []
            for block, scale in zip(fp8.float().chunk(shards), scales.chunk(shards), strict=True):
                y = block * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)[:size, :k]
                rows.append(y.split(parts) if parts else (y,))
            expected[name + ".weight"] = torch.cat([torch.cat(group) for group in zip(*rows, strict=True)])

    for name in ("model.embed_tokens", "lm_head"):
        store(name + ".weight", noise(vocab_size, 64) / 8)
    store("model.norm.weight", torch.ones(64))
    for i, local in enumerate(config["hybrid_layer_pattern"]):
        layer = f"model.layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            store(layer + norm + ".weight", 1 + noise(64) / 8)
        groups = config["num_key_value_heads"]
        kv = config["swa_num_key_value_heads"] if local else groups
        parts = (8 * d // groups, d * kv // groups, v * kv // groups)
        projection(layer + "self_attn.qkv_proj", groups * sum(parts), 64, parts)
        store(layer + "self_attn.o_proj.weight", noise(64, 8 * v) / (8 * v) ** 0.5)
        if i == 1:
            store(layer + "self_attn.attention_sink_bias", noise(8))
        if i:
            store(layer + "mlp.gate.weight", noise(4, 64) / 8)
            store(layer + "mlp.gate.e_score_correction_bias", noise(4) / 4)
        middle = 64 if i else 128
        for expert in range(4 if i else 1):
            mlp = layer + ("mlp." if not i else f"mlp.experts.{expert}.")
            projection(mlp + "gate_proj", middle, 64)
            projection(mlp + "up_proj", middle, 64)
            projection(mlp + "down_proj", 64, middle)

    if packed:
        config["quantization_config"] = dict(
            quant_method="fp8", store_dtype="mxfp4", mxfp4_block_size=32, weight_block_size=[128, 128]
        )
    (path / "config.json").write_text(json.dumps(config))
    save_file(weights, path / "model.safetensors")
    return config, expected


def run(path, budget, prompts, logits=None, *, compact=False):
    class Capture(MiMo):
        def forward(self, batch, feeds, **kwargs):
            output = super().forward(batch, feeds, **kwargs)
            if logits is not None and output is not None:
                logits.append(output)
            return output

    with Engine(START, "cpu", memory=32 << 20) as engine:
        lm = Capture(path, budget, tokens_per_page=3, compact_kv=compact)
        engine.add(lm)
        records = []
        for prompt in prompts:
            records.append([])
            engine.open(
                pipeline.llm("lm"),
                {"lm": ("tokens", prompt)},
                {"lm": {"temperature": 0.0, "max_new": 6, "eos": []}},
                on_event=records[-1].append,
            )
        while engine.step():
            pass
        return [[e.data[0] for e in record if e.kind == "output"] for record in records]
