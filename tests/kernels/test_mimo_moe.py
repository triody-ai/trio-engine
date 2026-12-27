"""Validate the packed grouped path against direct per-expert unpack and linear layers."""

import pytest
import torch
from torch.nn import functional as F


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
