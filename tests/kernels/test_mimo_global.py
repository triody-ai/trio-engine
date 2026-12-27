"""Check every query and head at causal, page and packed batch boundaries."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.gpu
@pytest.mark.parametrize("page", [4, 32])
@pytest.mark.parametrize(
    "sizes,window,bias",
    [
        ([(1, 73), (1, 8195)], 0, False),
        ([(257, 257)], 0, False),
        ([(257, 521), (33, 133), (8, 512)], 0, False),
        ([(256, 1087)], 0, False),
        ([(257, 32771)], 0, False),
        ([(255, 2047)], 0, False),
        ([(256, 985)], 0, True),
        ([(1, 512)], 128, True),
        ([(257, 671), (1, 513)], 128, True),
        ([(671, 947)], 128, True),
        ([(672, 672), (1, 1), (31, 123)], 128, True),
        ([(945, 1067), (7, 589)], 128, True),
        ([(945, 1173)], 128, False),
    ],
)
def test_paged_attention(page, sizes, window, bias):
    _check_attention(page, 3 if page == 4 else 1, sizes, window, bias)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "count,length",
    [(296, 16384), (297, 16385), (888, 16353), (889, 16352), (945, 32499), (992, 27869), (1024, 32735), (1025, 32735)],
)
def test_medium_prefill(count, length):
    _check_attention(32, 3, [(count, length)], 0, False)


@pytest.mark.gpu
def test_multipage_chunks():
    _check_attention(32, 3, [(257, 32771)], 0, False)


@pytest.mark.gpu
@pytest.mark.parametrize("count", [1024, 1025, 1365, 1366, 1912, 2486, 4096, 4097])
def test_long_prefill(count):
    _check_attention(32, 3, [(count, 32771)], 0, False)


def _check_attention(page, ppc, sizes, window, bias):
    from trio_engine.kernels.mimo_attention import attention

    g = torch.Generator(device="cuda").manual_seed(8)
    groups = 8 if window else 4
    sink = torch.linspace(-12, 12, 64, device="cuda") if bias else None
    positions = sum(q for q, _ in sizes)
    width = max((length + page - 1) // page for _, length in sizes)
    chunks = (width * len(sizes) + ppc - 1) // ppc
    table = torch.randperm(chunks * ppc, device="cuda", dtype=torch.int32, generator=g)[: width * len(sizes)]
    table = table.view(len(sizes), width)
    layer = torch.randn((chunks, ppc + 1, page, 256 + 320 * groups), device="cuda", dtype=torch.bfloat16, generator=g)[
        :, :ppc, :, 128:-128
    ]
    q = torch.randn((positions, 64 * 192 + 320 * groups), device="cuda", dtype=layer.dtype, generator=g)[:, : 64 * 192]
    q = q.view(positions, 64, 192)
    offsets, expected = [0], []
    for i, (count, length) in enumerate(sizes):
        pages = table[i].long()
        kv = layer[pages // ppc, pages % ppc].flatten(0, 1)[:length].float()
        k = kv[:, : groups * 192].view(length, groups, 192)
        v = kv[:, groups * 192 :].view(length, groups, 128)
        query = q[offsets[-1] : offsets[-1] + count].float().view(count, groups, 64 // groups, 192)
        # Bound the FP32 score matrix even when a query spans several launches.
        for first in range(0, count, 64):
            block = query[first : first + 64]
            logits = torch.einsum("tghd,ngd->tghn", block, k) / (192**0.5)
            end = length - count + torch.arange(first, first + len(block), device=q.device)
            age = end[:, None] - torch.arange(length, device=q.device)
            mask = age < 0
            if window:
                mask |= age >= window
            logits.masked_fill_(mask[:, None, None], -torch.inf)
            if sink is not None:
                logits = torch.cat([logits, sink.view(1, groups, -1, 1).expand(len(block), -1, -1, -1)], -1)
            prob = logits.softmax(-1)[..., :length]
            expected.append(torch.einsum("tghn,ngd->tghd", prob, v).flatten(1))
        offsets.append(offsets[-1] + count)
    spec = SimpleNamespace(heads=64, groups=groups, window=window)
    batch = SimpleNamespace(
        cu_seqlens_q=torch.tensor(offsets, device=q.device, dtype=torch.int32),
        seq_lens=torch.tensor([n for _, n in sizes], device=q.device, dtype=torch.int32),
        block_tables=table,
        max_seqlen_q=max(t for t, _ in sizes),
    )
    actual = attention(q, layer, spec, batch, sink)
    ref = torch.cat(expected)
    assert actual.dtype == q.dtype
    diff = actual.float() - ref
    row_error = diff.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-8)
    head_error = diff.view(-1, 64, 128).norm(dim=-1) / ref.view(-1, 64, 128).norm(dim=-1).clamp_min(1e-8)
    assert row_error.max().item() < 0.02
    assert head_error.max().item() < 0.02


@pytest.mark.gpu
@pytest.mark.parametrize("groups", [4, 8])
@pytest.mark.parametrize("rows,ppc,page", [(1, 1, 4), (35, 3, 32), (945, 1, 32)])
def test_mimo_prepare_qkv(groups, rows, ppc, page):
    from trio_engine.kernels.mimo_attention import prepare_qkv
    from trio_engine.kernels.paged import rope

    rng = torch.Generator(device="cuda").manual_seed(1327)

    def noise(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=rng)

    # Padded rows, chunk boundaries and shuffled cache slots. Compare the entire
    # backing allocation to catch writes to neighbouring layers or unused slots.
    width = 320 * groups
    chunks = rows // (ppc * page) + 2
    arena = noise(chunks, ppc, page, 128 + width)
    expected = arena.clone()
    layer = arena[..., 64:-64]
    ids = torch.randperm(chunks * ppc * page, generator=rng, device="cuda")[:rows]
    slots = torch.stack([ids // (ppc * page), ids // page % ppc, ids % page], 1)
    if ppc > 1:
        slots = slots.int()
    angles = torch.randn(rows, 32, generator=rng, device="cuda")
    cos, sin = angles.cos(), angles.sin()
    proj = noise(rows, 12288 + width + 128)[:, 64:-64]
    q, k, v = proj.clone().split((12288, groups * 192, groups * 128), -1)
    q = q.view(rows, 64, 192)
    k = k.view(rows, groups, 192)
    rope(q[..., :64], k[..., :64], cos, sin)
    expected[..., 64:-64][slots.unbind(1)] = torch.cat([k.flatten(1), v * 0.707], -1)
    before = proj[:, :12288].view(rows, 64, 192).clone()
    raw = proj[:, 12288:].clone()
    actual = prepare_qkv(proj, layer, slots, cos, sin)
    assert torch.equal(actual, q)
    assert torch.equal(arena, expected)
    assert torch.equal(proj[:, 12288:], raw)

    def rotated(t):
        x, y = t[..., :64].float().chunk(2, -1)
        c, s = cos[:, None], sin[:, None]
        return torch.cat([x * c - y * s, y * c + x * s, t[..., 64:].float()], -1)

    # Independent FP32 reference before BF16 rounding.
    orig = raw[:, : 192 * groups].view(rows, groups, 192)
    stored = layer[slots.unbind(1)][:, : 192 * groups].view(rows, groups, 192)
    torch.testing.assert_close(stored.float(), rotated(orig), rtol=0.004, atol=2e-6)
    torch.testing.assert_close(actual.float(), rotated(before), rtol=0.004, atol=2e-6)
