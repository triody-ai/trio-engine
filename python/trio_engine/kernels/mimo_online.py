"""SM103 MiMo grouped-query online prefill. This changes BF16 rounding."""

import os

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


def _fold_enabled():
    return (
        os.getenv("TRIO_MIMO_ONLINE_PREFILL") in ("fold4", "fold4-b3")
        and torch.backends.cudnn.enabled
        and torch.backends.cudnn.version() == 92400
    )


def online(q, kv):
    n, k = len(q), len(kv)
    assert 128 <= n <= 1024 and 16384 <= k <= 524288
    assert q.shape == (n, 64, 192) and q.stride() == (13568, 192, 1)
    assert kv.shape == (k, 1280) and kv.stride() == (1280, 1)
    assert q.dtype == kv.dtype == torch.bfloat16
    if n > 512 and k - n > 65536 and _fold_enabled():
        from .mimo_folded import folded

        return folded(q, kv)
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


@triton.jit(do_not_specialize=["Q"], do_not_specialize_on_alignment=["Q"])
def _swa(X, KV, Sink, Y, Q, M: tl.constexpr):
    # Each CTA covers M/8 adjacent rows of one KV head inside a 128-row native subtile.
    job = tl.program_id(0)
    g = job % 8
    x = tl.arange(0, M)
    r = (job // 8) * (M // 8) + x // 8
    h = g * 8 + x % 8
    base = (job // 8) * (M // 8) // 128 * 128
    n = 127 + tl.minimum(128, Q - base)
    d = tl.arange(0, 128)
    e = tl.arange(0, 64)
    c = tl.arange(0, 256)
    src = X + r * 14848 + h * 192
    a = tl.load(src[:, None] + d[None, :], r[:, None] < Q, 0.0)
    b = tl.load(src[:, None] + 128 + e[None, :], r[:, None] < Q, 0.0)
    k = KV + (base + c) * 2560 + g * 192
    l = tl.load(k[:, None] + d[None, :], c[:, None] < n, 0.0)
    m = tl.load(k[:, None] + 128 + e[None, :], c[:, None] < n, 0.0)
    raw = tl.dot(a, tl.trans(l))
    raw = tl.dot(b, tl.trans(m), raw)
    logits = (raw.to(tl.bfloat16).to(tl.float32) * 0.07216878364870322).to(tl.bfloat16).to(tl.float32)
    age = r[:, None] - base + 127 - c[None, :]
    logits = tl.where((age >= 0) & (age < 128), logits, -float("inf"))
    sink = tl.load(Sink + h).to(tl.float32)
    logits = tl.where(c[None, :] == n, sink[:, None], logits)
    dif = logits - tl.max(logits, 1)[:, None]
    z = tl.exp(dif)
    p = z / tl.sum(z, 1)[:, None]
    p = tl.where(c[None, :] < n, p, 0.0).to(tl.bfloat16)
    col = c
    v = KV + (base + col) * 2560 + 1536 + g * 128
    vals = tl.load(v[:, None] + d[None, :], (col[:, None] >= 0) & (col[:, None] < n), 0.0)
    out = tl.dot(p, vals)
    tl.store(Y + (r * 64 + h)[:, None] * 128 + d[None, :], out, r[:, None] < Q)


def sliding(q, current, ring, rows, sink):
    # Snapshot the old ring first. No intermediate tile is visible to another
    # sequence, so only the final window has to reach the persistent ring.
    prior = rows[0][1][1]
    write = torch.cat([address[2] for _, address, _ in rows])[-128:]
    kv = torch.cat((ring[prior], current))
    ring[write] = current[-128:]
    out = q.new_empty((len(q), 8192))
    _swa[(triton.cdiv(len(q), 8) * 8,)](q, kv, sink, out, len(q), 64, num_warps=8)
    return out


def warm(device):
    # No model state or random generator.
    x = torch.zeros((128, 13568), device=device, dtype=torch.bfloat16)
    online(x[:, :12288].view(128, 64, 192), x.new_zeros((16384, 1280)))
    slab = x.new_zeros((128, 14848))
    _swa[(128,)](slab, x.new_zeros((255, 2560)), x.new_zeros((64,)), x.new_empty((128, 8192)), 128, 64, num_warps=8)

    warm_folded(device)


@torch.inference_mode()
def warm_folded(device):
    if _fold_enabled():
        # cuDNN caches these plans per thread. Use both fixed widths here,
        # before a real request first crosses the full-prefix threshold.
        shapes = [(768, 65537), (1024, 65537)]
        if os.getenv("TRIO_MIMO_ONLINE_PREFILL") == "fold4-b3":
            # The extra plan batches three complete non-causal history blocks.
            shapes.append((768, 3 * 65536 + 1))
        for n, past in shapes:
            frame = torch.zeros((n, 13568), device=device, dtype=torch.bfloat16)
            online(frame[:, :12288].view(n, 64, 192), frame.new_zeros((past + n, 1280)))
