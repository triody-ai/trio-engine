"""MiMo native multi-token expert dispatch, packed strides and reference parity."""

import pytest
import torch

from trio_engine.models import mimo_native as mimo

NAME = "model.layers.0.mlp."
B300 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


def bank(count, hidden, middle, device):
    size = hidden * middle // 2
    raw = torch.empty((count, 3, size + size // 16), device=device, dtype=torch.uint8)
    raw[:, :, :size].random_(0, 256)
    raw[:, :, size:].random_(118, 121)
    w = {}
    for expert in range(count):
        for i, proj in enumerate(("gate", "up", "down")):
            rows = hidden if proj == "down" else middle
            prefix = f"{NAME}experts.{expert}.{proj}_proj.weight"
            w[prefix] = raw[expert, i, :size].view(rows, -1)
            w[prefix + "_scale"] = raw[expert, i, size:].view(rows, -1)
    return w


def test_prefill_views_reject_nonuniform_strides():
    w = bank(5, 64, 128, "cpu")
    views = mimo._expert_views(w, NAME, 5, 64, 128)
    key = NAME + "experts.4.down_proj.weight_scale"
    assert views[2][1][4].data_ptr() == w[key].data_ptr()
    w[key] = w[key].clone()
    assert mimo._expert_views(w, NAME, 5, 64, 128) is None


def test_prefill_dispatch():
    w = bank(3, 64, 64, "cpu")
    w[NAME + "gate.weight"] = torch.randn(3, 64)
    w[NAME + "gate.e_score_correction_bias"] = torch.randn(3)
    c = dict(num_experts_per_tok=2, norm_topk_prob=True, routed_scaling_factor=2.0)
    seen = []

    def check(x, ids, mix, weights):
        seen.append(len(x))
        torch.testing.assert_close(mix.sum(-1), torch.full((len(x),), 2.0))
        return x

    table = mimo._table("cpu")
    for n in (1, 2, 160, 512, 513, 747, 748, 1024, 1025):
        params = torch.randn(n, 64), w, NAME, c, table
        y = mimo._mlp(*params, prefill=(check, None))
        if n in (1, 1025):
            assert torch.equal(y, mimo._mlp(*params))
    assert seen == [2, 160, 512, 513, 747, 748, 1024]


@pytest.mark.skipif(not B300, reason="SM103")
@torch.inference_mode()
def test_prefill_exact(monkeypatch):
    torch.manual_seed(913)
    dev = torch.device("cuda")
    c = dict(
        hidden_size=4096,
        moe_intermediate_size=2048,
        n_routed_experts=256,
        num_experts_per_tok=8,
        moe_layer_freq=[1],
        quantization_config=True,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    w = bank(256, 4096, 2048, dev)
    w[NAME + "gate.weight"] = torch.randn((256, 4096), device=dev) / 64
    bias = w[NAME + "gate.e_score_correction_bias"] = torch.randn(256, device=dev) / 32
    table = mimo._table(dev)
    monkeypatch.setenv("TRIO_REFERENCE_KERNELS", "1")
    assert not mimo._prefill_layers(c, dev, torch.bfloat16, w)
    monkeypatch.delenv("TRIO_REFERENCE_KERNELS")
    from trio_engine.kernels import mimo_grouped, mimo_prefill

    before = torch.cuda.get_rng_state(dev)
    warmed = []
    original = mimo_grouped.warm_routes

    def warm(device, *, wide):
        warmed.append((device, wide))
        original(device, wide=wide)

    monkeypatch.setattr(mimo_grouped, "warm_routes", warm)
    fast = mimo._prefill_layers(c, dev, torch.bfloat16, w, wide=True)[0]
    assert torch.equal(before, torch.cuda.get_rng_state(dev))
    monkeypatch.setattr(mimo_grouped, "_native_unpack", lambda: False)
    fallback = mimo._prefill_layers(c, dev, torch.bfloat16, w)[0]
    assert fallback[0] is mimo_prefill.prefill
    assert warmed == ([(dev, True)] if fast[0] is mimo_grouped.direct else [])
    for n in (1, 2, 3, 32, 53, 127, 160, 512, 213, 235, 236, 513, 747, 748, 17, 160, 1024):
        if n == 17:
            # Force the final experts to span offsets beyond 2 GiB.
            bias[-8:] = 10
        args = torch.randn((n, 4096), dtype=torch.bfloat16, device=dev), w, NAME, c, table
        ref = mimo._mlp(*args)
        actual = mimo._mlp(*args, prefill=fast)
        assert torch.isfinite(ref).all() and torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))
        if n == 17:
            assert torch.equal(ref, mimo._mlp(*args, prefill=fallback))


@pytest.mark.skipif(not B300, reason="SM103")
def test_unpack_all_byte_and_scale_codes():
    from trio_engine.kernels.mimo_prefill import _unpack

    device = torch.device("cuda")
    codes = torch.arange(256, dtype=torch.uint8, device=device)
    w = codes.repeat(256).view(1, -1)
    scale = codes.repeat_interleave(16).view(1, -1)
    table = mimo._table(device)
    ids = torch.zeros(1, dtype=torch.int64, device=device)
    output = torch.empty(1, 2 * w.numel(), dtype=torch.bfloat16, device=device)
    _unpack[(w.numel() // 1024, 1)](
        w, scale, ids, output, w.stride(0), scale.stride(0), output.numel(), 1024, num_warps=2
    )
    ref = (table[w.long()].view(256, -1) * torch.exp2(codes.float() - 127)[:, None]).to(output.dtype)
    torch.testing.assert_close(output.view_as(ref), ref, atol=0, rtol=0, equal_nan=True)


@pytest.mark.skipif(not B300, reason="SM103")
@torch.inference_mode()
def test_grouped_prefill_all_expert_counts():
    from trio_engine.kernels import mimo_grouped, mimo_prefill

    if not mimo_grouped.supported(torch.device("cuda")):
        pytest.skip("unsupported cuBLAS reduction or compiler")
    torch.manual_seed(733)
    weights = mimo._expert_views(bank(256, 4096, 2048, "cuda"), NAME, 256, 4096, 2048)
    rows = torch.arange(512, device="cuda")[:, None]
    cols = torch.arange(8, device="cuda")[None, :]
    for start in range(1, 513, 8):
        # Split each route between two distinct experts. Counts cover 1..512
        # for high-offset weights, including partial tiles and empty experts.
        ids = cols + torch.where(rows < cols + start, 240, 0)
        mix = torch.rand(512, 8, device="cuda")
        x = torch.randn(512, 4096, device="cuda", dtype=torch.bfloat16)
        ref = mimo_prefill.prefill(x, ids, mix, weights)
        out = mimo_grouped.direct(x, ids, mix, weights)
        assert torch.equal(ref.view(torch.uint8), out.view(torch.uint8)), start


@pytest.mark.skipif(not B300, reason="SM103")
def test_gate_scale_tiles_preserve_bytes_and_skip_unused_experts():
    from trio_engine.kernels.mimo_grouped import _pack_scales

    # Even a row-contiguous scale bank may begin on an odd address.
    stride = 2048 * 128 + 1
    raw = torch.randint(0, 256, (2, 3, stride), dtype=torch.uint8, device="cuda")
    scales = raw[:, :, 1:].view(2, 3, 2048, 128)
    parts = torch.tensor([1, 0, 2], dtype=torch.int32, device="cuda")
    out = torch.full((2, 256, 32, 2048, 4), 99, dtype=torch.uint8, device="cuda")
    _pack_scales[(32, 3, 2)](scales[0], scales[1], out, parts, stride, num_warps=4)
    expected = scales.reshape(2, 3, 2048, 32, 4).transpose(2, 3)
    assert torch.equal(out[:, (0, 2)], expected[:, (0, 2)])
    assert (out[:, 1] == 99).all()


@pytest.mark.parametrize("paired", [False, True])
def test_warmup_reaches_short_and_wide_prefill(monkeypatch, paired):
    pytest.importorskip("triton")
    from trio_engine.kernels import mimo_grouped

    weights = object()
    calls = []

    def record(x, ids, mix, matrices, *, paired=False):
        assert matrices is weights
        assert ids.shape == mix.shape == (len(x), 8)
        calls.append((len(x) > 512, paired))

    monkeypatch.setattr(mimo_grouped, "direct", record)
    mimo_grouped.warm_direct(torch.device("cpu"), weights, paired=paired)
    assert calls == [(True, paired), (False, False)]


@pytest.mark.parametrize("n", [514, 747, 748, 1024])
def test_wide_linear_keeps_both_projection_shapes(n):
    x, w = torch.randn(n, 64), torch.randn(23, 64)
    expected = torch.cat([torch.nn.functional.linear(panel, w) for panel in (x[:512], x[512:])])
    assert torch.equal(mimo._paired_linear(x, w), expected)


@pytest.mark.skipif(not B300, reason="requires B300")
@torch.inference_mode()
def test_wide_grouped_preserves_old_reductions(monkeypatch):
    from trio_engine.kernels import mimo_grouped

    dev = torch.device("cuda")
    if not mimo_grouped.supported(dev, wide=True):
        pytest.skip("unrecognized cuBLAS reduction")
    monkeypatch.setenv("TRIO_MIMO_ONLINE_PREFILL", "fold4")
    torch.manual_seed(32)
    views = mimo._expert_views(bank(256, 4096, 2048, dev), NAME, 256, 4096, 2048)
    before = torch.cuda.get_rng_state(dev)
    for paired in (False, True):
        mimo_grouped.warm_direct(dev, views, paired=paired)
    assert torch.equal(before, torch.cuda.get_rng_state(dev))
    for q in (514, 747, 748, 1024):
        x = torch.randn((q, 4096), device=dev, dtype=torch.bfloat16)
        ids = torch.randn(q, 256, device=dev).topk(8, sorted=False).indices
        mix = torch.rand(q, 8, device=dev)
        y = mimo_grouped.direct(x, ids, mix, views, paired=True)
        chunks = zip(x.split(512), ids.split(512), mix.split(512))
        ref = torch.cat([mimo_grouped.direct(*args, views) for args in chunks])
        assert torch.equal(y.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.skipif(not B300, reason="requires B300")
@torch.inference_mode()
def test_grouped_wide_tiles_match_original_groups(monkeypatch):
    from trio_engine.kernels import mimo_grouped

    if not mimo_grouped.supported(torch.device("cuda"), wide=True):
        pytest.skip("unrecognized cuBLAS reduction")
    monkeypatch.delenv("TRIO_MIMO_ONLINE_PREFILL", raising=False)
    torch.manual_seed(933)
    views = mimo._expert_views(bank(256, 4096, 2048, "cuda"), NAME, 256, 4096, 2048)
    project = mimo_grouped._project_wide
    flags = []

    class Unmerged:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                flags.append(kwargs.pop("MERGE"))
                return project[grid](*args, **kwargs, MERGE=False)

            return launch

    for q in (512, 513, 514, 746, 747, 748, 749, 1024):
        x = torch.randn((q, 4096), device="cuda", dtype=torch.bfloat16)
        mix = torch.rand(q, 8, device="cuda")
        # Maximum legal run and nonuniform remainders on high-offset experts.
        rows = torch.arange(q, device="cuda")[:, None]
        cols = torch.arange(8, device="cuda")[None, :]
        counts = torch.where(cols == 0, q, cols * 33)
        ids = cols + torch.where(rows < counts, 248, 0)
        actual = mimo_grouped.direct(x, ids, mix, views)
        flags.clear()
        with monkeypatch.context() as patch:
            patch.setattr(mimo_grouped, "_project_wide", Unmerged())
            expected = mimo_grouped._direct_wide(x, ids, mix, views, paired=False)
        assert flags == [q >= 514, False, q >= 514]
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        with monkeypatch.context() as patch:
            patch.setenv("TRIO_MIMO_ONLINE_PREFILL", "fold4")
            patch.setattr(mimo_grouped, "_project_wide", Unmerged())
            flags.clear()
            online = mimo_grouped.direct(x, ids, mix, views)
        assert bool(flags) == (q > 512 and q not in (747, 748))
        assert torch.equal(online.view(torch.uint8), expected.view(torch.uint8))
