"""Experimental score-free attention. Compile for sm_103, no production dispatch."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _warp(a, BM: tl.constexpr):
    # The two reductions use the same offsets as #90's __shfl_down_sync.
    for p in tl.static_range(5):
        lo, hi = tl.split(tl.permute(tl.reshape(a, (BM, 2, 16 >> p)), (0, 2, 1)))
        a = lo + hi
    return tl.reshape(a, (BM,))


@triton.jit
def _query(X, row, valid_row, BM: tl.constexpr):
    ptr = X + row[:, None] * 192 + tl.arange(0, 64)[None, :]
    return (
        tl.load(ptr, mask=valid_row[:, None], other=0.0),
        tl.load(ptr + 64, mask=valid_row[:, None], other=0.0),
        tl.load(ptr + 128, mask=valid_row[:, None], other=0.0),
    )


@triton.jit
def _expand_query(x, BM: tl.constexpr):
    return tl.reshape(
        tl.permute(tl.reshape(tl.join(x, tl.full((BM, 64), 0.0, tl.bfloat16)), (BM, 8, 8, 2)), (0, 1, 3, 2)),
        (BM, 128),
    )


@triton.jit
def _dot(
    query, K, col, valid_col, g, ODD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, EXPANDED: tl.constexpr = False
):
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for i in tl.static_range(3):
        c = i * 64 + tl.arange(0, 64)
        x = query[i]
        k = tl.load(K + col[None, :] * 1280 + g * 192 + c[:, None], mask=valid_col[None, :], other=0.0)
        if ODD:
            if EXPANDED:
                x2 = x
            else:
                x2 = _expand_query(x, BM)
            k2 = tl.reshape(
                tl.permute(tl.reshape(tl.join(k, tl.full((64, BN), 0.0, tl.bfloat16)), (8, 8, BN, 2)), (0, 3, 1, 2)),
                (128, BN),
            )
            acc = tl.dot(x2, k2, acc)
        else:
            acc = tl.dot(x, k, acc)
    return acc.to(tl.bfloat16, fp_downcast_rounding="rtne")


@triton.jit(do_not_specialize=["Q", "N", "M"])
def _stats(X, K, PART, MX, Q, N, M, PHASES: tl.constexpr, ODD: tl.constexpr, BM: tl.constexpr, SUM: tl.constexpr):
    group = tl.program_id(2)
    stripe = tl.program_id(1)
    p = tl.program_id(0)
    # Rows sharing a logical alignment can use the same K addresses.
    phase = p % PHASES
    m = (p // PHASES * BM + tl.arange(0, BM)) * PHASES + phase
    row = group * M + m
    query = _query(X, row, m < M, BM)
    seen = N - Q + 1 + m % Q
    off = tl.arange(0, 64)
    shift = phase * N % 4
    lead = tl.where(shift != 0, 1024 - shift, 0)
    tiles = (N - lead) // 4096
    if SUM:
        mx = tl.load(MX + row, mask=m < M, other=0.0)
        lanes = tl.full((BM, 32), 0.0, tl.float32)
    else:
        peak = tl.full((BM,), -float("inf"), tl.float32)
    # Each stripe owns one original warp. Split each four-term visit in two.
    # A shifted row starts with one scalar, then ends with up to four scalar tails.
    first = tl.where(shift != 0, -1, 0)
    for step in range(first, tiles * 2 + 2):
        j = (step & 1) * 2 + (off & 1)
        idx = lead + step // 2 * 4096 + stripe * 128 + (off // 2) * 4 + j
        idx = tl.where(step >= tiles * 2, lead + tiles * 4096 + stripe * 32 + off // 2 + j * 1024, idx)
        idx = tl.where(step < 0, stripe * 32 + off // 2 - shift, idx)
        valid = (idx >= 0) & (idx < N) & ((step >= 0) | (off % 2 == 0))
        z = _dot(query, K, idx, valid, group, ODD, BM, 64)
        raw = tl.where((idx[None, :] < seen[:, None]) & valid[None, :], z.to(tl.float32), -float("inf"))
        if SUM:
            scaled = (raw * 0.07216878364870322).to(tl.bfloat16, fp_downcast_rounding="rtne")
            nums = libdevice.exp(scaled.to(tl.float32) - mx[:, None])
            e0, e1 = tl.split(tl.reshape(tl.where(valid[None, :], nums, 0.0), (BM, 32, 2)))
            lanes = (lanes + e0) + e1
        else:
            peak = tl.maximum(peak, tl.max(tl.where(raw == raw, raw, -float("inf")), 1))
    if SUM:
        partial = _warp(lanes, BM)
    else:
        partial = peak
    tl.store(PART + row * 32 + stripe, partial, mask=m < M)


@triton.jit
def _finish(PART, RESULT, ROWS, BM: tl.constexpr, SUM: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    p = tl.load(PART + row[:, None] * 32 + tl.arange(0, 32)[None, :], mask=row[:, None] < ROWS, other=0.0)
    if SUM:
        value = _warp(p, BM)
    else:
        value = (tl.max(p, 1) * 0.07216878364870322).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    tl.store(RESULT + row, value, mask=row < ROWS)


@triton.jit(do_not_specialize=["Q", "N", "M"])
def _output(
    X,
    K,
    V,
    MX,
    DEN,
    Y,
    EXPECTED,
    WRONG,
    PITCH,
    EXTRA,
    Q,
    N,
    M,
    ODD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PACKED: tl.constexpr = False,
):
    group = tl.program_id(1)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    row = group * M + m
    query = _query(X, row, m < M, BM)
    if PACKED:
        query = (
            _expand_query(query[0], BM),
            _expand_query(query[1], BM),
            _expand_query(query[2], BM),
        )
    seen = N - Q + 1 + m % Q
    off = tl.arange(0, BN)
    d = tl.arange(0, 128)
    mx = tl.load(MX + row, mask=m < M, other=0.0)
    den = tl.load(DEN + row, mask=m < M, other=1.0)
    acc = tl.full((BM, 128), 0.0, tl.float32)
    if ODD:
        pad = (8 - N % 8) % 8
        front = N % 32
    else:
        pad = (16 - N % 16) % 16
        front = N % 64
    wrong = tl.full((), 0, tl.int32)
    for i in range(0, (N + 63) // 64 * 64, BN):
        p = i + off
        col = tl.where(p < front, p, p - pad)
        valid = ((p < front) | (p >= front + pad)) & (col < N)
        z = _dot(query, K, col, valid, group, ODD, BM, BN, PACKED)
        raw = tl.where(col[None, :] < seen[:, None], z.to(tl.float32), -float("inf"))
        scaled = (raw * 0.07216878364870322).to(tl.bfloat16, fp_downcast_rounding="rtne")
        nums = libdevice.exp(scaled.to(tl.float32) - mx[:, None])
        p32 = tl.div_rn(nums, tl.broadcast_to(den[:, None], BM, BN))
        prob = tl.where(valid[None, :], p32, 0.0).to(tl.bfloat16, fp_downcast_rounding="rtne")
        if EXPECTED is not None:
            # A inserts an even-width alignment gap after its first partial tile.
            src = tl.where(col < N % 64, col, col + EXTRA)
            live = (m[:, None] < M) & valid[None, :]
            ref = tl.load(EXPECTED + row.to(tl.int64)[:, None] * PITCH + src[None, :], live, other=0.0)
            bad = ref.to(tl.int16, bitcast=True) != prob.to(tl.int16, bitcast=True)
            wrong += tl.sum((live & bad).to(tl.int32))
        v = tl.load(V + col[:, None] * 1280 + group * 128 + d[None, :], valid[:, None], other=0.0)
        if ODD:
            a = tl.reshape(
                tl.permute(
                    tl.reshape(tl.join(prob, tl.full((BM, BN), 0.0, tl.bfloat16)), (BM, BN // 8, 8, 2)), (0, 1, 3, 2)
                ),
                (BM, BN * 2),
            )
            b = tl.reshape(
                tl.permute(
                    tl.reshape(tl.join(v, tl.full((BN, 128), 0.0, tl.bfloat16)), (BN // 8, 8, 128, 2)), (0, 3, 1, 2)
                ),
                (BN * 2, 128),
            )
            acc = tl.dot(a, b, acc)
        else:
            acc = tl.dot(prob, v, acc)
    if EXPECTED is not None:
        tl.store(WRONG + group * tl.num_programs(0) + tl.program_id(0), wrong)
    tl.store(Y + row[:, None] * 128 + d[None, :], acc.to(tl.bfloat16), mask=m[:, None] < M)
