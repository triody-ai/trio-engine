"""Benchmark only. Emit raw BF16 global scores and one causal maximum per 128 keys."""

import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, K, S, PART, Q, M, N, SK, PITCH, LEAD, TILES, ODD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    g = tl.program_id(2)
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for i in tl.static_range(3):
        c = i * 64 + tl.arange(0, 64)
        x = tl.load(X + (g * M + row[:, None]) * 192 + c[None, :], mask=row[:, None] < M, other=0.0)
        k = tl.load(K + col[None, :] * SK + g * 192 + c[:, None], mask=col[None, :] < N, other=0.0)
        if ODD:
            # Preserve the 8-product accumulation groups with zero expansion.
            x2 = tl.reshape(
                tl.permute(tl.reshape(tl.join(x, tl.full((BM, 64), 0.0, tl.bfloat16)), (BM, 8, 8, 2)), (0, 1, 3, 2)),
                (BM, 128),
            )
            k2 = tl.reshape(
                tl.permute(tl.reshape(tl.join(k, tl.full((64, BN), 0.0, tl.bfloat16)), (8, 8, BN, 2)), (0, 3, 1, 2)),
                (128, BN),
            )
            acc = tl.dot(x2, k2, acc)
        else:
            acc = tl.dot(x, k, acc)
    raw = acc.to(tl.bfloat16, fp_downcast_rounding="rtne")
    s = raw.to(tl.float32)
    live = col[None, :] < N - Q + 1 + row[:, None] % Q
    offset = (g * M + row).to(tl.int64)
    tl.store(
        S + offset[:, None] * PITCH + LEAD + col[None, :],
        raw,
        mask=(row[:, None] < M) & (col[None, :] < N),
    )
    # Match fmaxf. Leave the actual score mask and all ordered sums to NVRTC.
    part = tl.max(tl.where(live & (s == s), s, -float("inf")), 1)
    tl.store(PART + offset * TILES + tl.program_id(1), part.to(tl.bfloat16), mask=row < M)


def project(x, k):
    q, n = len(x), len(k)
    assert x.shape == (q, 4, 16, 192) and k.shape == (n, 768) and k.stride() == (1280, 1)
    assert (
        128 <= q <= 512
        and 32000 <= n <= 524288
        and x.is_cuda
        and x.device == k.device
        and x.dtype == k.dtype == torch.bfloat16
    )
    m = q * 16
    pitch = n + (-n % (8 if n % 2 else 16) if q in (160, 512) and n % 8 else 0)
    lead = pitch - n if n % 2 == 0 else 0
    tx = x.permute(1, 2, 0, 3).contiguous()
    scratch = x.new_empty((64, q, pitch))
    tiles = (n + 127) // 128
    part = x.new_empty((64 * q, tiles))
    _project[(triton.cdiv(m, 64), tiles, 4)](
        tx,
        k,
        scratch,
        part,
        q,
        m,
        n,
        k.stride(0),
        pitch,
        lead,
        tiles,
        n % 2 == 1,
        64,
        128,
        num_warps=4,
        num_stages=2,
        enable_reflect_ftz=False,
    )
    return scratch[..., :n], part
