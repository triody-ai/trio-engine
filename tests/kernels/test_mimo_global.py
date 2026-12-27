"""Check every query and head at causal, page and packed batch boundaries."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.gpu
@pytest.mark.parametrize("page", [4, 32])
@pytest.mark.parametrize("sizes", [[(1, 73)], [(257, 257)], [(257, 521), (33, 133), (8, 512)], [(256, 1087)]])
def test_global(page, sizes):
    from trio_engine.kernels.mimo_attention import attention

    g = torch.Generator(device="cuda").manual_seed(8)
    positions = sum(q for q, _ in sizes)
    ppc = 3 if page == 4 else 1
    width = max((length + page - 1) // page for _, length in sizes)
    chunks = (width * len(sizes) + ppc - 1) // ppc
    table = torch.randperm(chunks * ppc, device="cuda", dtype=torch.int32, generator=g)[: width * len(sizes)]
    table = table.view(len(sizes), width)
    layer = torch.randn((chunks, ppc, page, 1536), device="cuda", dtype=torch.bfloat16, generator=g)[..., 128:1408]
    q = torch.randn((positions, 64 * 192 + 1280), device="cuda", dtype=layer.dtype, generator=g)[:, : 64 * 192]
    q = q.view(positions, 64, 192)
    offsets, expected = [0], []
    for i, (count, length) in enumerate(sizes):
        pages = table[i].long()
        kv = layer[pages // ppc, pages % ppc].flatten(0, 1)[:length].float()
        k = kv[:, :768].view(length, 4, 192)
        v = kv[:, 768:].view(length, 4, 128)
        query = q[offsets[-1] : offsets[-1] + count].float().view(count, 4, 16, 192)
        logits = torch.einsum("tghd,ngd->tghn", query, k) / (192**0.5)
        end = length - count + torch.arange(count, device=q.device)
        mask = torch.arange(length, device=q.device)[None] > end[:, None]
        prob = logits.masked_fill(mask[:, None, None], -torch.inf).softmax(-1)
        expected.append(torch.einsum("tghn,ngd->tghd", prob, v).flatten(1))
        offsets.append(offsets[-1] + count)
    spec = SimpleNamespace(heads=64, groups=4, window=0)
    batch = SimpleNamespace(
        cu_seqlens_q=torch.tensor(offsets, device=q.device, dtype=torch.int32),
        seq_lens=torch.tensor([n for _, n in sizes], device=q.device, dtype=torch.int32),
        block_tables=table,
        max_seqlen_q=max(t for t, _ in sizes),
    )
    actual = attention(q, layer, spec, batch, None)
    ref = torch.cat(expected)
    assert actual.dtype == q.dtype
    assert ((actual.float() - ref).norm(dim=1) / ref.norm(dim=1)).max().item() < 0.02
