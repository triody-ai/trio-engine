"""SM103 MiMo grouped-query online prefill. This changes BF16 rounding."""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit(do_not_specialize=["Q", "K"], do_not_specialize_on_alignment=["Q", "K"])
def _stream(X, Big, Tail, Part, Stats, Q, K, S: tl.constexpr, B: tl.constexpr):
    # Each CTA shares a KV head across 8 time positions x 16 query heads.
    job = tl.program_id(0)
    # Visit consecutive query blocks of the same GQA head before changing
    # the KV partition. Neighbouring CTAs then reuse the same KV tiles.
    tiles = tl.cdiv(Q, 8)
    tile = job % tiles
    g, sp = (job // tiles) % 4, job // (tiles * 4)
    m = tl.arange(0, 128)
    r = tile * 8 + m // 16
    head = g * 16 + m % 16
    d = tl.arange(0, 128)
    e = tl.arange(0, 64)
    ptr = X + r * 13568 + head * 192
    a = tl.load(ptr[:, None] + d[None, :], r[:, None] < Q, 0.0)
    b = tl.load(ptr[:, None] + 128 + e[None, :], r[:, None] < Q, 0.0)
    peak = tl.full((128,), -float("inf"), tl.float32)
    den = tl.zeros((128,), tl.float32)
    acc = tl.zeros((128, 128), tl.float32)
    span = tl.cdiv(tl.cdiv(K, B), S) * B
    begin = sp * span
    end = tl.minimum(tl.minimum((sp + 1) * span, K), K - Q + tile * 8 + 8)
    stop = tl.minimum((sp + 1) * span, (K - Q + tile * 8 + 1) // B * B)
    # log2(e) / sqrt(192). All partitions have visible history in the supported range.
    L: tl.constexpr = 0.10411754627697264
    for phase in tl.static_range(2):
        start = begin if phase == 0 else stop
        finish = stop if phase == 0 else end
        for j in tl.range(start, finish, B, num_stages=2 if phase == 0 else 1):
            i = j + tl.arange(0, B)
            valid = i < end if phase == 1 else tl.full((B,), True, tl.int1)
            x = Big.load([j, g * 192])
            y = Tail.load([j, g * 192 + 128])
            dots = tl.dot(a, tl.trans(x))
            dots = tl.dot(b, tl.trans(y), dots)
            if phase == 1:
                dots = tl.where((i[None, :] <= (K - Q + r)[:, None]) & valid[None, :], dots, -float("inf"))
            pmax = tl.maximum(peak, tl.max(dots, 1))
            gain = tl.exp2((peak - pmax) * L)
            p = tl.exp2(dots * L - pmax[:, None] * L)
            den = den * gain + tl.sum(p, 1)
            v = Big.load([j, g * 128 + 768])
            acc = tl.dot(p.to(tl.bfloat16), v, acc * gain[:, None])
            peak = pmax
    offset = (r * 64 + head) * S + sp
    tl.store(Part + offset[:, None] * 128 + d[None, :], acc, r[:, None] < Q)
    tl.store(Stats + offset * 2, peak * L, r < Q)
    tl.store(Stats + offset * 2 + 1, den, r < Q)


@triton.jit
def _merge(Part, Stats, Out, S: tl.constexpr, P: tl.constexpr):
    h = tl.program_id(0) * 4 + tl.arange(0, 4)
    j = tl.arange(0, P)[None, :]
    off = h[:, None] * S + j
    peak = tl.load(Stats + off * 2, j < S, -float("inf"))
    den = tl.load(Stats + off * 2 + 1, j < S, 0.0)
    coeff = tl.exp2(peak - tl.max(peak, 1)[:, None])
    norm = tl.sum(den * coeff, 1)
    d = tl.arange(0, 128)
    block = tl.load(Part + off[:, :, None] * 128 + d[None, None, :], j[:, :, None] < S, 0.0)
    result = tl.sum(block * coeff[:, :, None], 1) / norm[:, None]
    tl.store(Out + h[:, None] * 128 + d[None, :], result)


def online(q, kv):
    n, k = len(q), len(kv)
    assert 128 <= n <= 1024 and 16384 <= k <= 524288
    assert q.shape == (n, 64, 192) and q.stride() == (13568, 192, 1)
    assert kv.shape == (k, 1280) and kv.stride() == (1280, 1)
    assert q.dtype == kv.dtype == torch.bfloat16
    splits = 5
    p = q.new_empty((n, 64, splits, 128), dtype=torch.float32)
    t = q.new_empty((n, 64, splits, 2), dtype=torch.float32)
    y = q.new_empty((n, 8192))
    big = TensorDescriptor.from_tensor(kv, [128, 128])
    tail = TensorDescriptor.from_tensor(kv, [128, 64])
    grid = (triton.cdiv(n, 8) * 4 * splits,)
    _stream[grid](q, big, tail, p, t, n, k, splits, 128, num_warps=8, num_stages=2)
    _merge[(n * 16,)](p, t, y, splits, 8, num_warps=4)
    return y
