"""Packed MiMo single-token expert regression checks."""

import pytest
import torch

from trio_engine.models import mimo_native as mimo


def bank(count, hidden, middle, device):
    size = hidden * middle // 2
    raw = torch.empty((count, 3, size + size // 16), device=device, dtype=torch.uint8)
    raw[:, :, :size].random_(0, 256)
    raw[:, :, size:].random_(118, 121)
    w = {}
    for expert in range(count):
        for i, proj in enumerate(("gate", "up", "down")):
            rows = hidden if proj == "down" else middle
            prefix = f"model.layers.0.mlp.experts.{expert}.{proj}_proj.weight"
            w[prefix] = raw[expert, i, :size].view(rows, -1)
            w[prefix + "_scale"] = raw[expert, i, size:].view(rows, -1)
    return w


def test_interleaved_views():
    w = bank(5, 64, 128, "cpu")
    name = "model.layers.0.mlp."
    matrices = mimo._expert_views(w, name, 5, 64, 128)
    for i in range(5):
        for proj, pair in zip(("gate", "up", "down"), matrices, strict=True):
            for suffix, matrix in zip(("weight", "weight_scale"), pair, strict=True):
                tensor = w[f"{name}experts.{i}.{proj}_proj.{suffix}"]
                assert matrix[i].data_ptr() == tensor.data_ptr()
                assert matrix[i].shape == tensor.shape
    key = name + "experts.3.down_proj.weight_scale"
    w[key] = w[key].clone()
    assert mimo._expert_views(w, name, 5, 64, 128) is None


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3), reason="B300")
@torch.inference_mode()
def test_cuda_packed_experts(monkeypatch):
    torch.manual_seed(913)
    dev = torch.device("cuda")
    cfg = dict(
        hidden_size=4096,
        moe_intermediate_size=2048,
        n_routed_experts=256,
        num_experts_per_tok=8,
        moe_layer_freq=[1],
        quantization_config=True,
        norm_topk_prob=True,
    )
    name = "model.layers.0.mlp."
    w = bank(256, 4096, 2048, dev)
    w[name + "gate.weight"] = torch.randn((256, 4096), device=dev) / 64
    bias = w[name + "gate.e_score_correction_bias"] = torch.randn(256, device=dev) / 32
    table = mimo._table(dev)
    monkeypatch.setenv("TRIO_REFERENCE_KERNELS", "1")
    assert not mimo._decode_layers(cfg, dev, torch.bfloat16, w)
    monkeypatch.delenv("TRIO_REFERENCE_KERNELS")
    decoder = mimo._decode_layers(cfg, dev, torch.bfloat16, w)[0]
    graph = mimo._capture_experts({0: decoder}, w, cfg, table)[0]
    for n in (1, 2, 1):
        x = torch.randn((n, 4096), dtype=torch.bfloat16, device=dev)
        expected = mimo._mlp(x, w, name, cfg, table)
        actual = mimo._mlp(x, w, name, cfg, table, decoder)
        assert torch.equal(actual, expected)
        if n == 1:
            graph.inputs[0].copy_(x)
            assert torch.equal(graph(), expected)
        # Select the highest experts so index arithmetic crosses the 2 GiB offset.
        bias[-8:] = 10


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3), reason="B300")
def test_unpack_all_byte_and_scale_codes():
    from trio_engine.kernels.mimo_decode import _unpack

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


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3), reason="B300")
def test_global_kv_gather():
    from trio_engine.kernels.mimo_decode import gather

    layer = torch.randn((5, 4, 32, 1600), device="cuda", dtype=torch.bfloat16)[:, :3, :, 160:1440]
    for n in (1, 3, 257, 512):
        pos = torch.arange(n, device="cuda")
        page = ((pos // 32 + 7) % 15).int()
        address = (page // 3, page % 3, pos % 32)
        assert torch.equal(layer[address], gather(layer, address))


def test_reference_skips_capture():
    assert mimo._capture_experts({}, {}, {}, None) == {}


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 3)
    or torch.__version__ != "2.14.0+cu130",
    reason="B300 single-token PV",
)
@pytest.mark.parametrize("odd", [True, False], ids=["odd_global_pv", "even_global_pv"])
@torch.inference_mode()
def test_global_pv(odd):
    from trio_engine.kernels.mimo_decode import even_pv, gather, odd_pv, project

    torch.manual_seed(831)
    layer = torch.randn((4096, 4, 32, 1600), device="cuda", dtype=torch.bfloat16)[..., 160:1440]
    q = torch.randn((1, 4, 16, 192), device="cuda", dtype=torch.bfloat16)
    q[..., 0] = q[..., 127] = 256
    layer[..., 0:768:192] = 256
    layer[..., 127:768:192] = -256
    pages = torch.randperm(16384, device="cuda")
    if odd:
        lengths = (16385, 32489, 32499, 32767, 65535, 65537, 163841, 163843, 205001, 471859, 524285, 524287)
    else:
        lengths = (32490, 32766, 65534, 65538, 163834, 163838, 471850, 471852, 471854, 524282, 524284, 524286)
    for n in lengths:
        pos = torch.arange(n, device="cuda")
        page = pages[pos // 32]
        address = (page // 4, page % 4, pos % 32)
        kv = gather(layer, address)
        values = kv[:, 768:].view(n, 4, 128)
        scores = torch.einsum("thrd,khd->hrtk", q, kv[:, :768].view(n, 4, 192)).flatten(0, 1)
        projected, packed = project(q, layer, address)
        assert torch.equal(projected.view(torch.int16), scores.view(torch.int16)), n
        weights = scores.mul_(192**-0.5).softmax(-1, dtype=torch.float32).bfloat16()
        if not odd:
            # Opposite large terms expose a change in the first reduction tile.
            gap, pad = n % 64, -n % 16
            assert torch.equal(packed[:gap], values[:gap])
            assert not packed[gap : gap + pad].count_nonzero()
            assert torch.equal(packed[gap + pad :], values[gap:])
            values[31], values[158] = 256, -256
            packed[31 + pad * (31 >= gap)], packed[158 + pad] = 256, -256
            weights[..., 31] = weights[..., 158] = 1
        expected = torch.einsum("hrtk,khd->thrd", weights.unflatten(0, (4, 16)), values).reshape(1, -1)
        actual = (odd_pv if odd else even_pv)(weights, packed)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), n
