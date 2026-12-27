"""Grouped MiMo projections on packed MXFP4 weights. Keep BF16 activations."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .moe import align


@triton.jit(do_not_specialize=["pairs"])
def _project(
    X,
    W,
    Scale,
    Order,
    Experts,
    Out,
    pairs,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    TOP: tl.constexpr,
    SINGLE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    group = tl.program_id(0)
    # The last experts start beyond 2 GiB in a release layer.
    expert = tl.load(Experts + group).to(tl.int64)
    if expert >= E:
        return
    m = tl.arange(0, BM)
    if SINGLE:
        pair = tl.where(m == 0, group, pairs)
    else:
        pair = tl.load(Order + group * BM + m)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    valid = pair < pairs
    acc = tl.zeros((BM, BN), tl.float32)
    for base in range(0, K, BK):
        k = base + tl.arange(0, BK)
        x = tl.load(X + (pair[:, None] // TOP) * K + k[None, :], mask=valid[:, None], other=0.0)
        b = base // 2 + tl.arange(0, BK // 2)
        w = tl.load(W + expert * STRIDE + n[:, None] * (K // 2) + b[None, :])
        s = base // 32 + tl.arange(0, BK // 32)
        scale = tl.load(Scale + expert * SCALE_STRIDE + n[:, None] * (K // 32) + s[None, :])
        # Byte order is low nibble first. Scales keep their [N, K/32] layout.
        acc = tl.dot_scaled(x, None, "bf16", tl.trans(w), scale, "e2m1", acc)
    tl.store(Out + pair[:, None] * N + n[None, :], acc.to(tl.bfloat16), mask=valid[:, None])


def tiles(pairs, count, hidden, middle):
    """B300, packed MiMo Flash. Pad by the expected rows per expert, never the entire batch."""
    if (count, hidden, middle) != (256, 4096, 2048):
        return (16 if pairs <= count * 32 else 32, 64, 64, 4, 2)
    if pairs <= 16:
        return 16, 32, 256, 2, 3
    if pairs <= count * 8:
        return 16, 128, 128, 4, 3
    if pairs <= count * 48:
        return 32, 128, 64, 4, 3
    return 64, 128, 64, 4, 3


def grouped(x, ids, mix, weights, *, tile=None):
    gate, up, down = weights
    tokens, top = ids.shape
    pairs = tokens * top
    count = gate[0].shape[0]
    single = pairs <= 16
    block, bn, bk, warps, stages = tile or tiles(pairs, count, x.shape[1], gate[0].shape[1])
    if single:
        order = experts = ids.flatten()
    else:
        order, experts = align(ids, count, block)

    def project(inputs, matrices, routes):
        packed, scales = matrices
        width = packed.shape[1]
        if width % bn or inputs.shape[1] % bk:
            raise ValueError("MiMo projection requires whole N and K tiles")
        out = torch.empty((pairs, width), device=x.device, dtype=x.dtype)
        _project[(experts.numel(), width // bn)](
            inputs,
            packed,
            scales,
            order,
            experts,
            out,
            pairs,
            count,
            width,
            inputs.shape[1],
            packed.stride(0),
            scales.stride(0),
            routes,
            single,
            block,
            bn,
            bk,
            num_warps=warps,
            num_stages=stages,
        )
        return out

    gate_x = torch.nn.functional.silu(project(x, gate, top))
    gate_x.mul_(project(x, up, top))
    projected = project(gate_x, down, 1).view(tokens, top, -1)
    return (projected * mix[..., None]).sum(1).to(x.dtype)
