"""PV on odd widths uses eight BF16 products per accumulation on SM103."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["K", "SW"])
def _pv(W, V, Y, K, M, SW, BM: tl.constexpr, BK: tl.constexpr, TAIL: tl.constexpr):
    g = tl.program_id(1)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.arange(0, 128)
    w = W + (g * M + m).to(tl.int64)[:, None] * SW
    v = V + g * 128 + n[None, :]
    acc = tl.full((BM, 128), 0.0, tl.float32)
    padding = 8 - K % 8
    gap = K % 32
    u = tl.arange(0, BK)
    p = tl.arange(0, BK * 2)
    for i in range(0, K, BK):
        # Insert a gap at the end of the first partial tile, then extend
        # each group of eight products with eight zero terms in registers.
        ix = i + u
        src = tl.where(ix < gap, ix, ix - padding)
        valid = ((ix < gap) | (ix >= gap + padding)) & (src < K)
        if TAIL:
            a = tl.load(w + src[None, :], (m[:, None] < M) & valid[None, :], other=0.0)
        else:
            a = tl.load(w + src[None, :], valid[None, :], other=0.0)
        pair = tl.join(a, tl.full((BM, BK), 0.0, tl.bfloat16))
        a2 = tl.reshape(tl.permute(tl.reshape(pair, (BM, BK // 8, 8, 2)), (0, 1, 3, 2)), (BM, BK * 2))
        ix2 = i + (p // 16) * 8 + p % 8
        src2 = tl.where(ix2 < gap, ix2, ix2 - padding)
        mask = (p % 16 < 8) & ((ix2 < gap) | (ix2 >= gap + padding)) & (src2 < K)
        b2 = tl.load(v + src2[:, None] * 1280, mask[:, None], other=0.0)
        acc = tl.dot(a2, b2, acc)
    out = Y + (g * M + m)[:, None] * 128 + n[None, :]
    if TAIL:
        tl.store(out, acc.to(tl.bfloat16), m[:, None] < M)
    else:
        tl.store(out, acc.to(tl.bfloat16))


def odd_pv(weights, v):
    w = weights.view(4, -1, weights.shape[-1])
    bm = 128 if weights.shape[1] == 512 else 64
    _, m, k = w.shape
    out = w.new_empty((4, m, 128))
    _pv[(triton.cdiv(m, bm), 4)](w, v, out, k, m, w.stride(1), bm, 64, m % bm != 0, num_warps=4, num_stages=3)
    return out.view(4, 16, -1, 128)
