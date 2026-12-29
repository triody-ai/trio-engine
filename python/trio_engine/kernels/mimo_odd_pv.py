"""PV on odd widths uses eight BF16 products per accumulation on SM103."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["K", "SW"])
def _pv(W, V, Y, K, M, SW, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    g = tl.program_id(2)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    w = W + (g * M + m).to(tl.int64)[:, None] * SW
    v = V + g * 128 + n[None, :]
    acc = tl.full((BM, BN), 0.0, tl.float32)
    step = BK // 2
    padding = 8 - K % 8
    # The leading partial tile ends here. Map each remaining eight products
    # to a 16-wide, zero-extended dot without allocating a second matrix.
    gap = K % 32
    u = tl.arange(0, BK)
    for i in range(0, K, step):
        ix = i + (u // 16) * 8 + (u % 8)
        active = (u % 16 < 8) & ((ix < gap) | (ix >= gap + padding))
        src = tl.where(ix < gap, ix, ix - padding)
        valid = active & (src < K)
        a = tl.load(w + src[None, :], valid[None, :], other=0.0)
        b = tl.load(v + src[:, None] * 1280, valid[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
    tl.store(Y + (g * M + m)[:, None] * 128 + n[None, :], acc.to(tl.bfloat16))


def odd_pv(weights, v):
    w = weights.view(4, -1, weights.shape[-1])
    bm, bn, bk, nw = (128 if weights.shape[1] == 512 else 64), 128, 64, 4
    _, m, k = w.shape
    out = w.new_empty((4, m, 128))
    _pv[(m // bm, 128 // bn, 4)](w, v, out, k, m, w.stride(1), bm, bn, bk, num_warps=nw, num_stages=3)
    return out.view(4, 16, -1, 128)
