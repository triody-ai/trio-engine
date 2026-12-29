"""MiMo-V2.6-Flash-RL decoder on the same pages as the other Trio decoders."""

import json
import math
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from trio_engine import pipeline
from trio_engine.arena import weight_bytes
from trio_engine.engine import Engine, Refused, chunk_for
from trio_engine.models.mimo_native import MiMo, _weights
from trio_engine.recipe import START
from trio_engine.stepper import Manifest, Stepper

PROMPTS = [[3, 18, 27, 7, 16, 38, 9, 21, 2, 4], [16, 9], [1, 13, 19, 14, 6, 20]]


def checkpoint(path, packed=False, *, release_heads=False):
    """A tiny three-layer hybrid with the same tensor names and mixed storage as the release."""
    d, v = (192, 128) if release_heads else (16, 8)
    config = dict(
        model_type="mimo_v2",
        hidden_size=64,
        vocab_size=53,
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
        store(name + ".weight", noise(53, 64) / 8)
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


@pytest.mark.parametrize("packed", [False, True])
def test_mimo_matches_vendor(tmp_path, packed):
    # The published MiMoV2ForCausalLM at 9ab15d2b, eager, on the expected tensors above.
    checkpoint(tmp_path, packed)
    expected = (
        [[42, 6, 6, 6, 16, 52], [44, 35, 42, 6, 12, 42], [18, 22, 3, 17, 37, 22]]
        if packed
        else [[45, 5, 5, 5, 5, 47], [5, 50, 50, 50, 1, 1], [5, 18, 9, 9, 9, 26]]
    )
    assert run(tmp_path, 64, PROMPTS) == expected
    assert run(tmp_path, 3, PROMPTS) == expected
    first = (
        [0.0248027, 1.2300937, 0.2608981, 0.728323, 0.1226953, -1.3769568]
        if packed
        else [-0.9520935, -1.2974527, 0.0532068, -1.708473, -0.1948212, 1.0896112]
    )
    trace = []
    run(tmp_path, 3, PROMPTS[:1], trace)
    torch.testing.assert_close(trace[0][0, :6], torch.tensor(first), atol=2e-5, rtol=2e-5)


def test_mixed_storage_and_plain_weights_give_the_same_logits(tmp_path):
    """The loader must restart FP8 scales per shard, then deinterleave Q/K/V before RoPE."""
    config, plain = checkpoint(tmp_path, packed=True)
    packed_logits, plain_logits = [], []
    run(tmp_path, 64, PROMPTS, packed_logits)
    config.pop("quantization_config")
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file(plain, tmp_path / "model.safetensors")
    run(tmp_path, 64, PROMPTS, plain_logits)
    torch.testing.assert_close(torch.cat(packed_logits), torch.cat(plain_logits))


def release_config(tmp_path):
    """Shapes from model_pp0_ep0_shard0 of 9ab15d2b, including the extra two full-attention scales."""
    config, _ = checkpoint(tmp_path, packed=True)
    config.update(
        num_hidden_layers=48,
        max_position_embeddings=1048576,
        hidden_size=4096,
        vocab_size=152576,
        hybrid_layer_pattern=[int(i not in (0, 5, 11, 17, 23, 29, 35, 41, 47)) for i in range(48)],
        sliding_window=128,
        partial_rotary_factor=0.334,
        num_attention_heads=64,
        head_dim=192,
        v_head_dim=128,
        swa_num_attention_heads=64,
        swa_head_dim=192,
        swa_v_head_dim=128,
        intermediate_size=16384,
        moe_intermediate_size=2048,
        moe_layer_freq=[0] + [1] * 47,
        n_routed_experts=256,
        num_experts_per_tok=8,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    return config


def test_release_layout_without_allocating_weights(tmp_path):
    config = release_config(tmp_path)
    lm = MiMo(tmp_path, dtype=torch.bfloat16)
    assert lm.manifest.state_bytes_per_token == 222720
    compact = MiMo(tmp_path, dtype=torch.bfloat16, compact_kv=True)
    assert compact.manifest.state_bytes_per_token == 23040
    assert compact.manifest.state_pages == (655360, 39)
    assert lm.specs[0].rotary == lm.specs[1].rotary == 64
    shape = {k: size for k, size, _ in _weights(config, lm.specs[:2], lm.dtype)}
    assert shape["model.layers.0.self_attn.qkv_proj.weight"] == (13568, 4096)
    assert shape["model.layers.0.self_attn.qkv_proj.weight_scale_inv"] == (108, 32)
    assert shape["model.layers.1.self_attn.qkv_proj.weight"] == (14848, 4096)
    assert shape["model.layers.1.self_attn.qkv_proj.weight_scale_inv"] == (116, 32)
    assert shape["model.layers.1.mlp.experts.0.down_proj.weight"] == (4096, 1024)
    assert shape["model.layers.1.mlp.experts.0.down_proj.weight_scale"] == (4096, 64)


@pytest.mark.parametrize("compact", [False, True])
def test_incremental_media_pages_match_full_context(tmp_path, compact):
    """Replace two token 19s with encoder outputs and append while the same KV pages are live."""
    _, weights = checkpoint(tmp_path, packed=True)
    embeddings = weights["model.embed_tokens.weight"]
    embedding = embeddings[19]

    class Feed(Stepper):
        manifest = Manifest(name="encoder", stride=64, emit=64 * 4, max_num_batched_tokens=64)

        def bind(self, b):
            self.pages = b.arena.pages(b.emit_class, (64,), torch.float32)
            self.id = b.emit_class

        def step(self, steps):
            out = []
            for step in steps:
                ids = list(step.emit)
                ppc = self.pages.shape[1]
                for page in ids:
                    self.pages[page // ppc, page % ppc].copy_(embedding)
                out.append([(("pages", self.id, ids), len(ids))])
            return out

    positions = []

    class Trace(MiMo):
        def step(self, steps):
            for step in steps:
                positions.extend(range(step.start, step.start + len(step.tokens)))
            return super().step(steps)

    def open_turn(eos=range(53)):
        return engine.open(
            pipeline.llm("lm", "encoder", buffer=64),
            {"lm": ("tokens", [])},
            {"lm": {"max_new": 4, "eos": list(eos), "temperature": 0.0}},
            on_event=records.append,
        )

    records = []
    with Engine(START, "cpu", memory=32 << 20) as engine:
        engine.add(Feed())
        engine.add(Trace(tmp_path, 3, tokens_per_page=2, compact_kv=compact))
        sid = open_turn()
        fragment = [3, 18, -1, -1, 7]
        media = [(("bytes", b"a"), 2)]
        for prefix, error in [
            (-1, OverflowError),
            (2 * sys.maxsize + 2, OverflowError),
            (1.2, TypeError),
            (None, TypeError),
        ]:
            with pytest.raises(error):
                engine.start_live(sid, fragment, media, limit=64, prefix=prefix)
            assert not engine.step() and not records
        assert engine.start_live(sid, fragment, media, limit=64, prefix=2 * sys.maxsize + 1) == 0
        history = []
        for i in range(3):
            if i:
                assert engine.inject(sid, fragment, media, limit=64) == i
            while engine.step():
                pass
            history.extend([3, 18, 19, 19, 7])
            assert positions == list(range(len(history)))
            generated = [e.data[0] for e in records if e.kind == "output"]
            assert len(generated) == i + 1
            assert generated[-1] == run(tmp_path, 64, [history])[0][0]
            # The last sample is the first input of the next append.
            history.append(generated[-1])
        engine.abort(sid)
        # A second screen has the same placeholder IDs but different embeddings.
        embedding = embeddings[23]
        records.clear()
        sid = open_turn()
        assert engine.start_live(sid, fragment, [(("bytes", b"b"), 2)], limit=64, prefix=4) == 0
        while engine.step():
            pass
        engine.abort(sid)
        expected = run(tmp_path, 64, [[3, 18, 23, 23, 7]])[0]
        assert [e.data[0] for e in records if e.kind == "output"] == expected[:1]

        # The caller allows four tokens in total, split across two requests without a stop token.
        records.clear()
        positions.clear()
        sid = open_turn(eos=[])
        prompt = PROMPTS[0]
        assert engine.start_live(sid, prompt, [], limit=17, prefix=0, request_max_new=1) == 0
        while engine.step():
            pass
        first = run(tmp_path, 64, [prompt])[0][0]
        assert [e.data[0] for e in records if e.kind == "output"] == [first]

        tail = [-1, -1, 7]
        # Reject both an excessive session allowance and a one-position context overrun before queuing media.
        for limit, count in [(32, 4), (16, 3)]:
            with pytest.raises(ValueError, match="live context exhausted"):
                engine.inject(sid, tail, media, limit=limit, request_max_new=count)
            assert not engine.step()
        assert engine.inject(sid, tail, media, limit=17, request_max_new=3) == 1
        while engine.step():
            pass
        expected = run(tmp_path, 64, [prompt + [first, 23, 23, 7]])[0][:3]
        assert [e.data[0] for e in records if e.kind == "output"] == [first, *expected]
        assert positions == list(range(16))
        engine.abort(sid)


def test_incompatible_expert_format_is_rejected(tmp_path):
    config, _ = checkpoint(tmp_path, packed=True)
    config["quantization_config"]["mxfp4_block_size"] = 16
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="blocks of 32"):
        MiMo(tmp_path)


def test_sliding_window_boundary(tmp_path):
    """Official widths (192/128), rotary 64 and window 128, with a smaller head count."""
    checkpoint(tmp_path, packed=True, release_heads=True)
    prompts = [[(i * 17 + 13) % 53 for i in range(length)] for length in (127, 128, 129)]
    # Greedy tokens from recomputing the full prompt with the same HF revision as above.
    oracle = [[46, 22, 12, 15, 44, 25], [36, 9, 25, 6, 25, 43], [22, 2, 22, 48, 25, 43]]
    assert run(tmp_path, 512, prompts) == run(tmp_path, 23, prompts) == oracle


@pytest.mark.parametrize("budget", [3, 64, 512])
def test_compact_kv_multiple_sessions_and_wraps(tmp_path, budget):
    checkpoint(tmp_path, packed=True, release_heads=True)
    prompts = [[(i * 17 + n) % 53 for i in range(n)] for n in (127, 128, 129, 273)]
    reference, actual = [], []
    expected = run(tmp_path, budget, prompts, reference)
    assert run(tmp_path, budget, prompts, actual, compact=True) == expected
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)


def test_compact_kv_shared_prefix_stays_read_only(tmp_path):
    checkpoint(tmp_path, packed=True, release_heads=True)
    prefix = [7, 2, 1, 3, 8, 16, 5, 9] * 18
    other = [9, *prefix[1:]]
    # Mark three more positions than fit into the last complete four-token page.
    cases = [
        (prefix, [2, 4, 5, 6], 0),
        (prefix, [22, 4, 17, 21, 33, 9, 23], len(prefix)),
        (prefix, [2, 4, 5, 6], len(prefix)),
        (other, [2, 4, 5, 6], 0),
    ]

    class Feed(Stepper):
        manifest = Manifest(name="encoder", stride=64, emit=64 * 4, max_num_batched_tokens=64)

        def bind(self, b):
            pass

    actual = []

    class Capture(MiMo):
        def forward(self, batch, feeds, **kwargs):
            logits = super().forward(batch, feeds, **kwargs)
            if logits is not None:
                actual.append(logits)
            return logits

    def open_turn():
        return engine.open(
            pipeline.llm("lm", "encoder", buffer=128),
            {"lm": ("tokens", [])},
            {"lm": {"max_new": 1, "temperature": 0.0}},
        )

    with Engine(START, "cpu", memory=32 << 20) as engine:
        engine.add(Feed())
        engine.add(Capture(tmp_path, 16, tokens_per_page=4, compact_kv=True))
        for head, suffix, cached in cases:
            sid = open_turn()
            assert engine.start_live(sid, head + suffix, [], limit=256, prefix=len(head) + 3) == cached
            while engine.step():
                pass
            engine.abort(sid)
            # Cancel a different window before its checkpoint. The previous prefix remains valid.
            sid = open_turn()
            assert engine.start_live(sid, [11] * 150, [], limit=256, prefix=144) == 0
            assert engine.step()
            engine.abort(sid)
    assert len(actual) == len(cases)
    for output, (head, suffix, _) in zip(actual, cases, strict=True):
        baseline = []
        run(tmp_path, 16, [head + suffix], baseline)
        torch.testing.assert_close(output, baseline[0], rtol=0, atol=0)


def test_compact_kv_rewinds_after_ring_wrap(tmp_path):
    checkpoint(tmp_path, packed=True)
    prompt = PROMPTS[0]
    expected = run(tmp_path, 32, [prompt])[0]
    events = []
    with Engine(START, "cpu", memory=32 << 20, overlap=False) as engine:
        engine.add(MiMo(tmp_path, 32, tokens_per_page=2, compact_kv=True))
        sid = engine.open(
            pipeline.llm("lm"),
            {"lm": ("tokens", prompt)},
            {"lm": {"max_new": 6, "temperature": 0.0, "eos": []}},
            on_event=events.append,
        )
        for _ in range(5):
            engine.step()
        engine.truncate(sid, "lm.text", 1)
        events.clear()
        while engine.step():
            pass
    assert [e.data[0] for e in events if e.kind == "output"] == expected[1:]


def test_compact_kv_live_capacity(tmp_path, monkeypatch):
    """Real scheduler and release page classes. Count positions on meta without executing a GPU model."""
    config = release_config(tmp_path)
    limit, outputs = 524288, 10
    # Shape of a captured Taco cut, with synthetic IDs and media. No prompt or source image is needed.
    media = [(("bytes", b"audio"), 2), (("bytes", b"image"), 672)]
    holes = sum(count for _, count in media)
    cut = [3] * 3810 + [-1] * 2 + [4] * 29 + [-1] * 672 + [5] * 201
    prefix = limit - len(cut) - outputs
    prompt = [1] * prefix + cut

    class Encoder(Stepper):
        manifest = Manifest(name="encoder", stride=holes, emit=config["hidden_size"] * 4)

        def bind(self, binding):
            self.page = binding.emit_class

        def step(self, steps):
            return [[(("pages", self.page, list(step.emit)), len(step.emit))] for step in steps]

    class Count(MiMo):
        def step(self, steps):
            for step in steps:
                calls.append((step.start, len(step.tokens), len(step.restore)))
                assert step.tokens.count(-1) == len(step.embeds)
                assert len(step.state) == rings
                assert len(step.pages) <= limit // self.tpp
            return [42 if step.sample else None for step in steps]

    model = Count(tmp_path, 512, dtype=torch.bfloat16, compact_kv=True)
    weights = weight_bytes([(shape, dtype) for _, shape, dtype in _weights(config, model.specs, model.dtype)])
    chunk = chunk_for([model])
    state_bytes, rings = model.manifest.state_pages

    def reserve(path, arena, *args):
        arena.reserve(weights)
        return {}

    monkeypatch.setattr("trio_engine.models.mimo_native._load", reserve)
    # One frozen prefix, one private continuation, and the encoder's outstanding page credit.
    chunks = math.ceil(weights / chunk)
    chunks += math.ceil((limit // model.tpp) / (chunk // model.manifest.kv_page_bytes))
    chunks += math.ceil(2 * rings / (chunk // state_bytes))
    chunks += math.ceil(holes / (chunk // Encoder.manifest.emit))

    def open_turn(engine, events):
        return engine.open(
            pipeline.llm("lm", "encoder", buffer=holes),
            {"lm": ("tokens", [])},
            {"lm": {"max_new": outputs, "eos": [], "temperature": 0.0}},
            on_event=events.append,
        )

    for capacity in (chunks - 1, chunks):
        with Engine(START, "meta", memory=capacity * chunk, chunk_bytes=chunk, overlap=False) as engine:
            engine.add(Encoder())
            engine.add(model)
            for warm in (False, True):
                calls, events = [], []
                if warm and capacity < chunks:
                    with pytest.raises(Refused, match="memory"):
                        open_turn(engine, events)
                    break
                sid = open_turn(engine, events)
                hit = engine.start_live(sid, prompt, media, limit=limit, prefix=prefix)
                assert hit == (prefix if warm else 0)
                while engine.step():
                    pass
                engine.abort(sid)
                assert [e.data[0] for e in events if e.kind == "output"] == [42] * outputs
                if warm:
                    assert calls[0][2] == rings
                    assert [n for _, n, _ in calls] == [512] * 9 + [106] + [1] * (outputs - 1)
                cursor = hit
                for start, n, _ in calls:
                    assert start == cursor
                    cursor += n
                assert cursor == limit - 1  # The last sample has no next step.


def test_live_request_budget_counts_the_sample_in_flight(tmp_path):
    checkpoint(tmp_path, packed=True)
    events = []

    class Feed(Stepper):
        manifest = Manifest(name="encoder", stride=64, emit=64 * 4)

        def bind(self, binding):
            pass

    class Append(MiMo):
        def step(self, steps):
            if steps[0].start == 0:
                # Ten input tokens, the current sample, one appended input and two further samples.
                with pytest.raises(ValueError, match="live context exhausted"):
                    engine.inject(sid, [8], [], limit=13, request_max_new=2)
                assert engine.inject(sid, [8], [], limit=14, request_max_new=2) == 1
                # The queued token now also counts. Rejecting another append must leave it intact.
                with pytest.raises(ValueError, match="live context exhausted"):
                    engine.inject(sid, [9], [], limit=14, request_max_new=2)
            return super().step(steps)

    with Engine(START, "cpu", memory=32 << 20, overlap=False) as engine:
        engine.add(Feed())
        model = Append(tmp_path, 64, compact_kv=True)
        engine.add(model)
        graph = pipeline.llm("lm", "encoder", buffer=64)
        for invalid in (True, 1.5, 0, model.cfg.max_position + 1):
            with pytest.raises(ValueError):
                model.check_live_capacity(engine, graph, limit=invalid)
        with pytest.raises(ValueError):
            model.check_live_capacity(engine, pipeline.llm("lm"), limit=14)
        model.check_live_capacity(engine, graph, limit=17)
        sid = engine.open(
            graph,
            {"lm": ("tokens", [])},
            {"lm": {"max_new": 6, "eos": [], "temperature": 0.0}},
            on_event=events.append,
        )
        prompt = PROMPTS[0]
        with pytest.raises(ValueError, match="invalid live request budget"):
            engine.inject(sid, prompt, [], limit=14, request_max_new=0)
        assert engine.inject(sid, prompt, [], limit=14, request_max_new=1) == 0
        while engine.step():
            pass
        first = run(tmp_path, 64, [prompt])[0][0]
        more = run(tmp_path, 64, [prompt + [first, 8]])[0][:2]
        assert [event.data[0] for event in events if event.kind == "output"] == [first, *more]
        assert engine.inject(sid, [7], [], limit=15, prefill_only=True, request_max_new=0) == 3
        while engine.step():
            pass
        assert engine.inject(sid, [5], [], limit=17, request_max_new=1) == 3
        while engine.step():
            pass
        engine.abort(sid)
        last = run(tmp_path, 64, [prompt + [first, 8, *more, 7, 5]])[0][0]
        assert [event.data[0] for event in events if event.kind == "output"] == [first, *more, last]


@pytest.mark.parametrize(
    "limit,tpp,chunk,buffer,pinned,minimum",
    [
        # Observed boundaries with the release layout, including partial KV and media pages.
        (524288, 4, None, 1344, 0, 185251921920),
        (524288, 4, None, 4494, 0, 185304350720),
        (195474, 2, 4 << 20, 1600, 6, 177519722496),
        (77455, 8, 4 << 20, 160, 2, 174818590720),
    ],
)
def test_compact_live_preflight(tmp_path, monkeypatch, limit, tpp, chunk, buffer, pinned, minimum):
    config = release_config(tmp_path)

    class Encoder(Stepper):
        manifest = Manifest(name="encoder", stride=limit, emit=config["hidden_size"] * 4)

        def bind(self, b):
            self.page = b.emit_class
            if pinned:
                b.arena.reserve(pinned * b.arena.chunk_bytes - 1)

        def step(self, steps):
            return [[(("pages", self.page, list(s.emit)), len(s.emit))] for s in steps]

    class Count(MiMo):
        def step(self, steps):
            return [42 if s.sample else None for s in steps]

    model = Count(tmp_path, dtype=torch.bfloat16, tokens_per_page=tpp, compact_kv=True)
    weights = weight_bytes([(shape, dtype) for _, shape, dtype in _weights(config, model.specs, model.dtype)])

    def reserve(path, arena, *args):
        arena.reserve(weights)
        return {}

    monkeypatch.setattr("trio_engine.models.mimo_native._load", reserve)
    graph = pipeline.llm("lm", "encoder", buffer=buffer)
    chunk = chunk or chunk_for([model])

    def turn(end, media_tail):
        events = []
        sid = engine.open(
            graph,
            {"lm": ("tokens", [])},
            {"lm": {"max_new": 25, "eos": []}},
            on_event=events.append,
        )
        media = [(("bytes", b"image"), buffer)]
        history = [1] * (end - 7168 - buffer) + [-1] * buffer
        engine.inject(sid, history, media, limit=end, request_max_new=0, prefill_only=True)
        while engine.step():
            pass
        assert not events
        tail = [2] * 7143
        if media_tail:
            tail[-buffer:] = [-1] * buffer
        engine.inject(sid, tail, media if media_tail else [], limit=end, request_max_new=25)
        while engine.step():
            pass
        assert [e.data[0] for e in events if e.kind == "output"] == [42] * 25
        assert not any(e.kind == "failed" for e in events)
        engine.abort(sid)

    # Without the check the first layout emitted 10 of 25 tokens at 185225707520 bytes.
    for memory in (minimum - 10 * chunk, minimum - 1, minimum):
        with Engine(START, "meta", memory=memory, chunk_bytes=chunk, overlap=False) as engine:
            engine.add(Encoder())
            engine.add(model)
            if memory < minimum:
                with pytest.raises(MemoryError):
                    model.check_live_capacity(engine, graph, limit=limit)
                assert not engine.step()
                model.check_live_capacity(engine, graph, limit=limit // 2)
                turn(limit // 2, True)
            else:
                assert model.check_live_capacity(engine, graph, limit=limit) == minimum
                turn(limit, False)
                turn(limit, True)
                with pytest.raises(ValueError):
                    model.check_live_capacity(engine, graph, limit=limit)


def test_compact_live_history_reopen(tmp_path, monkeypatch):
    """Replay the positions of two Taco requests after an active task crosses windows."""
    config = release_config(tmp_path)
    limit, minimum = 524288, 185304350720
    prompt = [1] * 9688
    media = []
    for start, width in [(4510, 672), (5242, 672), (6116, 672), (6899, 1134), (8085, 672), (8831, 672)]:
        prompt[start : start + width] = [-1] * width
        media.append((("bytes", str(start).encode()), width))
    assert prompt.count(-1) == 4494

    class Encoder(Stepper):
        manifest = Manifest(name="encoder", stride=limit, emit=config["hidden_size"] * 4)

        def bind(self, binding):
            self.page = binding.emit_class

        def step(self, steps):
            for step in steps:
                emitted.extend(step.emit)
            return [[(("pages", self.page, list(step.emit)), len(step.emit))] for step in steps]

    class Count(MiMo):
        def step(self, steps):
            result = []
            for step in steps:
                assert step.start == len(seen)
                assert len(step.embeds) == step.tokens.count(-1)
                seen.extend(step.tokens)
                consumed.extend(step.embeds)
                calls.append((len(step.tokens), step.sample))
                result.append(next(samples) if step.sample else None)
            return result

    model = Count(tmp_path, 512, dtype=torch.bfloat16, tokens_per_page=4, compact_kv=True)
    weights = weight_bytes([(shape, dtype) for _, shape, dtype in _weights(config, model.specs, model.dtype)])

    def reserve(path, arena, *args):
        arena.reserve(weights)
        return {}

    monkeypatch.setattr("trio_engine.models.mimo_native._load", reserve)
    graph = pipeline.llm("lm", "encoder", buffer=4494)
    small = pipeline.llm("lm", "encoder", buffer=4493)
    with Engine(START, "meta", memory=minimum, chunk_bytes=chunk_for([model]), overlap=False) as engine:
        engine.add(Encoder())
        engine.add(model)
        assert model.check_live_capacity(engine, small, limit=limit) == minimum
        assert model.check_live_capacity(engine, graph, limit=limit) == minimum
        for layout in (small, graph, graph):
            events, calls, seen, emitted, consumed = [], [], [], [], []
            eos = 151645
            answer = [42] * 8 + [eos, 43, eos]
            samples = iter(answer)
            sid = engine.open(
                layout, {"lm": ("tokens", [])}, {"lm": {"max_new": limit, "eos": [eos]}}, on_event=events.append
            )
            if layout is small:
                with pytest.raises(ValueError, match="oversized live media fragment"):
                    engine.inject(sid, prompt, media, limit=limit, request_max_new=2048)
                assert not engine.step() and not events and not calls and not emitted
                assert engine.inject(sid, [3], [], limit=limit, request_max_new=1) == 0
                while engine.step():
                    pass
                assert seen == [3] and calls == [(1, True)]
                engine.abort(sid)
                continue
            assert engine.inject(sid, prompt, media, limit=limit, request_max_new=2048) == 0
            while engine.step():
                pass
            assert engine.inject(sid, [2] * 103, [], limit=limit, request_max_new=2048) == 9
            while engine.step():
                pass
            assert consumed == emitted and len(consumed) == 4494
            assert seen == prompt + answer[:9] + [2] * 103 + [43]
            assert calls == [(512, False)] * 18 + [(472, True)] + [(1, True)] * 8 + [(104, True), (1, True)]
            assert [(e.pos, e.data[0]) for e in events if e.kind == "output"] == list(enumerate(answer))
            engine.abort(sid)
