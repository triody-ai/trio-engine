"""Validate the packed grouped path against direct per-expert unpack and linear layers."""

import pytest
import torch
from torch.nn import functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [1, 2, 3, 31, 257, 928])
def test_mimo_grouped(tokens):
    from trio_engine.kernels.mimo_moe import grouped
    from trio_engine.kernels.reference import E2M1

    torch.manual_seed(31)
    count, hidden, middle = 16, 512, 256
    table = torch.tensor((*E2M1, *(-x for x in E2M1)), device="cuda")
    size = hidden * middle
    arena = torch.randint(256, (count, 3, size // 2 + size // 32), dtype=torch.uint8, device="cuda")
    weights, matrices = [], []
    for i in range(3):
        n, k = (hidden, middle) if i == 2 else (middle, hidden)
        data, scales = arena[:, i].split([size // 2, size // 32], dim=1)
        scales.remainder_(4).add_(119)
        weights.append((data.view(count, n, k // 2), scales.view(count, n, k // 32)))
        values = table[torch.stack((data & 15, data >> 4), -1).long()].view(count, -1, 32)
        matrices.append((values * torch.exp2(scales.float() - 127)[:, :, None]).view(count, n, k).bfloat16())

    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
    scores = torch.rand(tokens, count, device="cuda")
    scores[:, -1] += 1
    scores[:, 0] = 0
    mix, ids = scores.topk(8, sorted=False)
    mix /= mix.sum(-1, keepdim=True)
    ref = torch.zeros_like(x, dtype=torch.float32)
    gate, up, down = matrices
    for expert in range(count):
        rows, cols = torch.where(ids == expert)
        h = F.silu(F.linear(x[rows], gate[expert])) * F.linear(x[rows], up[expert])
        ref[rows] += mix[rows, cols, None] * F.linear(h, down[expert])
    actual = grouped(x, ids, mix, weights)
    assert actual.dtype == x.dtype and actual.shape == x.shape
    delta = (actual.float() - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-8)
    assert delta.max().item() < 0.02


@pytest.mark.gpu
@pytest.mark.parametrize(
    "tokens, offset, separate",
    [
        (928, 0, False),
        (2048, 0, False),
        (2049, 0, False),
        (2486, 0, False),
        (672, 1, False),
        (672, 4, False),
        (672, 0, True),
    ],
)
def test_mimo_grouped_full_stride(tokens, offset, separate):
    """Include the last expert in each sampled row of a full-size prefill."""
    from trio_engine.kernels.mimo_moe import grouped
    from trio_engine.kernels.reference import E2M1

    torch.manual_seed(109)
    size = 4096 * 2048
    span = size // 2 + size // 32
    data = torch.randint(256, (256 * 3 * span + offset,), device="cuda", dtype=torch.uint8)
    if offset:
        # Imported storage can start at an unaligned address with zero offset.
        data = torch.from_dlpack(data[offset:])
        assert data.storage_offset() == 0 and data.data_ptr() % 16 == offset
    data = data.view(256, 3, span)
    views = []
    for i in range(3):
        n, k = (4096, 2048) if i == 2 else (2048, 4096)
        packed, scales = data[:, i].split([size // 2, size // 32], dim=1)
        scales.remainder_(4).add_(118)
        views.append((packed.view(256, n, k // 2), scales.view(256, n, k // 32)))
    if separate:
        # An independently allocated up projection has a different expert stride.
        views[1] = tuple(t.contiguous() for t in views[1])
    x = torch.randn(tokens, 4096, device="cuda", dtype=torch.bfloat16)
    mix, ids = torch.rand(tokens, 256, device="cuda").topk(8, sorted=False)
    rows = [0, tokens // 2, tokens - 1]
    ids[rows] = torch.tensor([255, 0, 192, 128, 64, 96, 217, 127], device="cuda")
    mix /= mix.sum(-1, keepdim=True)
    actual = grouped(x, ids, mix, views)

    table = torch.tensor((*E2M1, *(-v for v in E2M1)), device="cuda")

    def linear(h, pair, e):
        packed, scales = pair
        values = packed[e]
        v = table[torch.stack((values & 15, values >> 4), -1).long()].view(*scales[e].shape, 32)
        w = v * torch.exp2(scales[e].float() - 127)[:, :, None]
        return F.linear(h, w.flatten(1).bfloat16())

    expected = torch.zeros((len(rows), 4096), device="cuda")
    for j, e in enumerate(ids[0].tolist()):
        h = F.silu(linear(x[rows], views[0], e)) * linear(x[rows], views[1], e)
        expected += mix[rows, j, None] * linear(h, views[2], e)
    err = (actual[rows].float() - expected).norm(dim=1) / expected.norm(dim=1).clamp_min(1e-8)
    assert err.max().item() < 0.02


@pytest.mark.gpu
@pytest.mark.parametrize("block", [64, 128])
def test_mimo_alignment_hot_expert(block):
    from trio_engine.kernels.mimo_moe import _align_prefill

    # All routes choose the same eight experts, leaving 248 empty buckets.
    ids = torch.arange(248, 256, device="cuda").repeat(2486, 1)
    order, experts = _align_prefill(ids, block)
    live = order < ids.numel()
    assert torch.equal(order[live].sort().values, torch.arange(ids.numel(), device="cuda"))
    assert torch.equal(experts.repeat_interleave(block)[live], ids.flatten()[order[live]])


@pytest.mark.gpu
def test_mimo_prefill_scale_codes():
    """Cross every E2M1 value with every scale code, including subnormals and NaNs."""
    from trio_engine.kernels.mimo_moe import _project
    from trio_engine.kernels.reference import E2M1

    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("SM103 prefill decode")
    x = torch.eye(64, dtype=torch.bfloat16, device="cuda")
    order = torch.arange(64, device="cuda", dtype=torch.int32)
    expert = torch.zeros(1, dtype=torch.int32, device="cuda")
    codes = torch.arange(256).repeat_interleave(16)
    idx = torch.arange(16).repeat(256)
    w = (idx * 17).to(torch.uint8)[:, None].expand(-1, 32).contiguous().cuda()
    scales = codes.to(torch.uint8)[:, None].expand(-1, 2).contiguous().cuda()
    # The native dot_scaled path decodes scale byte 0 as zero on SM103.
    factor = torch.exp2(codes.double() - 127)
    factor[codes == 0] = 0
    factor[codes == 255] = torch.nan
    values = torch.tensor((*E2M1, *(-x for x in E2M1)), dtype=torch.float64)
    dense = (values[idx] * factor).bfloat16()[:, None].expand(-1, 64).contiguous().cuda()
    expected = F.linear(x, dense)
    assert expected[0, 17].item() == 2**-127
    for fast in (False, True):
        out = torch.empty_like(expected)
        grid = (32, 1) if fast else (1, 32)
        _project[grid](
            x,
            w,
            scales,
            order,
            expert,
            out,
            64,
            1,
            4096,
            64,
            w.numel(),
            scales.numel(),
            1,
            False,
            fast,
            64,
            128,
            64,
            num_warps=4,
            num_stages=4,
        )
        torch.testing.assert_close(out, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.gpu
@pytest.mark.parametrize("block,depth,bulk", [(64, 128, True), (64, 128, False), (128, 64, False)])
def test_mimo_prefill_nibble_order(block, depth, bulk):
    """Identity rows expose any permutation across byte, word and scale boundaries."""
    from trio_engine.kernels.mimo_moe import _project
    from trio_engine.kernels.reference import E2M1

    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("SM103 prefill decode")
    gen = torch.Generator(device="cuda").manual_seed(1007)
    offset = 16 if bulk else 4
    packed = torch.randint(256, (128 * 64 + offset,), device="cuda", dtype=torch.uint8, generator=gen)[offset:].view(
        128, 64
    )
    scales = torch.randint(116, 133, (128, 4), device="cuda", dtype=torch.uint8, generator=gen)
    table = torch.tensor((*E2M1, *(-v for v in E2M1)), device="cuda")
    vals = table[torch.stack((packed & 15, packed >> 4), -1).long()]
    expected = (vals.view(128, 4, 32) * torch.exp2(scales.float() - 127)[..., None]).flatten(1).T.bfloat16()
    x = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    order = torch.arange(128, device="cuda", dtype=torch.int32)
    experts = torch.zeros(128 // block, device="cuda", dtype=torch.int32)
    out = torch.empty_like(x)
    if bulk:
        from triton.tools.tensor_descriptor import TensorDescriptor

        packed = TensorDescriptor.from_tensor(packed[None].view(torch.int32), [1, 128, 16])
    _project[(1, len(experts))](
        x,
        packed,
        scales,
        order,
        experts,
        out,
        128,
        1,
        128,
        128,
        128 * 64,
        scales.numel(),
        1,
        False,
        True,
        block,
        128,
        depth,
        BULK=bulk,
        num_warps=4,
        num_stages=3 if block == 64 else 4,
    )
    assert torch.equal(out, expected)


@pytest.mark.gpu
def test_mimo_prefill_exact_unpack():
    """Every byte crossed with every scale, including both signs of zero."""
    import triton
    import triton.language as tl

    from trio_engine.kernels.mimo_moe import _native_unpack, _unpack
    from trio_engine.kernels.reference import E2M1

    if torch.cuda.get_device_capability() != (10, 3) or not _native_unpack():
        pytest.skip("SM103 with PTX 9.2 or later")

    @triton.jit
    def unpack(W, S, O, DIRECT: tl.constexpr):
        i = tl.program_id(0)
        words = tl.load(W + i * 256 + tl.arange(0, 256)).reshape(32, 8)
        scale = tl.load(S + i * 64 + tl.arange(0, 64)).reshape(32, 2)
        v = _unpack(words, scale, 32, 64, DIRECT)
        tl.store(O + i * 2048 + tl.arange(0, 2048), v.reshape(2048))

    # Each scale applies to all 256 packed byte values.
    packed = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(256, 1)
    scale = torch.arange(256, device="cuda", dtype=torch.uint8)[:, None].expand(-1, 16).contiguous()
    values = torch.tensor((*E2M1, *(-v for v in E2M1)), device="cuda")
    decoded = values[torch.stack((packed & 15, packed >> 4), -1).long()].flatten(1)
    factor = torch.exp2(scale[:, 0].float() - 127)
    factor[0], factor[255] = 0, torch.nan
    expected = (decoded * factor[:, None]).bfloat16()
    for direct in (False, True):
        out = torch.empty_like(expected)
        unpack[(64,)](packed.view(torch.int32), scale, out, direct)
        assert torch.equal(out[:-1].view(torch.int16), expected[:-1].view(torch.int16))
        assert out[-1].isnan().all()


@pytest.mark.gpu
def test_mimo_unpack_assembler_guard(monkeypatch):
    """PTX 9.1 must retain the lookup even when a Blackwell device is present."""
    from types import SimpleNamespace

    from triton.backends.nvidia import compiler

    from trio_engine.kernels.mimo_moe import _native_unpack

    if not hasattr(compiler, "ptx_get_version") or not hasattr(compiler, "get_ptxas"):
        assert not _native_unpack()
        return
    monkeypatch.setattr(compiler, "ptx_get_version", lambda v: {"13.1": 91, "13.2": 92}[v])
    for version, supported in (("13.1", False), ("13.2", True)):
        monkeypatch.setattr(compiler, "get_ptxas", lambda _, v=version: SimpleNamespace(version=v))
        assert _native_unpack.__wrapped__() is supported
