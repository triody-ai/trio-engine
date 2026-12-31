"""Experimental odd-width PV. Keep the original eight-term product order."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["K", "SW"])
def _consume(W, V, Y, STATS, CHECK, K, M, SW, BM: tl.constexpr, BK: tl.constexpr):
    g = tl.program_id(1)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.arange(0, 128)
    row = g * M + m
    w = W + row.to(tl.int64)[:, None] * SW
    v = V + g * 128 + n[None, :]
    acc = tl.full((BM, 128), 0.0, tl.float32)
    mx = tl.load(STATS + row * 2)
    total = tl.load(STATS + row * 2 + 1)
    padding = 8 - K % 8
    gap = K % 32
    u = tl.arange(0, BK)
    p = tl.arange(0, BK * 2)
    # Both tile sizes must include the same final all-zero MMA groups.
    stop = (K + 63) // 64 * 64 if BK == 32 else K
    for i in range(0, stop, BK):
        ix = i + u
        src = tl.where(ix < gap, ix, ix - padding)
        valid = ((ix < gap) | (ix >= gap + padding)) & (src < K)
        raw = tl.load(w + src[None, :], valid[None, :], other=0.0)
        scaled = (raw.to(tl.float32) * 0.07216878364870322).to(tl.bfloat16, fp_downcast_rounding="rtne")
        numer = libdevice.exp(scaled.to(tl.float32) - mx[:, None])
        prob = tl.div_rn(numer, tl.broadcast_to(total[:, None], BM, BK))
        # A zero input score generally produces a nonzero probability.
        a = tl.where(valid[None, :], prob, 0.0).to(tl.bfloat16, fp_downcast_rounding="rtne")
        if CHECK is not None:
            z = CHECK + row.to(tl.int64)[:, None] * SW
            tl.store(z + src[None, :], a, mask=valid[None, :])
        pair = tl.join(a, tl.full((BM, BK), 0.0, tl.bfloat16))
        a2 = tl.reshape(tl.permute(tl.reshape(pair, (BM, BK // 8, 8, 2)), (0, 1, 3, 2)), (BM, BK * 2))
        ix2 = i + (p // 16) * 8 + p % 8
        src2 = tl.where(ix2 < gap, ix2, ix2 - padding)
        mask = (p % 16 < 8) & ((ix2 < gap) | (ix2 >= gap + padding)) & (src2 < K)
        b2 = tl.load(v + src2[:, None] * 1280, mask[:, None], other=0.0)
        acc = tl.dot(a2, b2, acc)
    tl.store(Y + row[:, None] * 128 + n[None, :], acc.to(tl.bfloat16))


def consume(scores, v, stats, check, *, bk=64):
    _, q, k = scores.shape
    m, bm = 16 * q, 128 if q == 512 else 64
    assert bk == 64 or (bk == 32 and q == 512)
    assert q in (160, 512) and m % bm == 0 and k % 2
    assert v.shape == (k, 512) and v.stride() == (1280, 1)
    assert stats.shape == (4 * m, 2) and stats.is_contiguous()
    if check is not None:
        assert check.shape == scores.shape and check.stride() == scores.stride()
    out = scores.new_empty((4, m, 128))
    _consume[(m // bm, 4)](
        scores,
        v,
        out,
        stats,
        check,
        k,
        m,
        scores.stride(1),
        bm,
        bk,
        num_warps=4,
        num_stages=3,
        enable_reflect_ftz=False,
    )
    return out.view(4, 16, q, 128).permute(2, 0, 1, 3).reshape(q, -1)
