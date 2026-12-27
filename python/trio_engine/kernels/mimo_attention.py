"""MiMo Flash causal GQA on Trio's interleaved KV pages (192-D keys, 128-D values)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .paged import _decode_merge


@triton.jit
def _window_tile(
    KV,
    TABLE,
    first,
    pos,
    length,
    h,
    q0,
    q1,
    PPC: tl.constexpr,
    TPP: tl.constexpr,
    chunk: tl.constexpr,
    page: tl.constexpr,
    row: tl.constexpr,
    N: tl.constexpr,
):
    k = first + tl.arange(0, N)
    ok = (k >= 0) & (k < length)
    pid = tl.load(TABLE + k // TPP, mask=ok, other=0)
    base = (pid // PPC).to(tl.int64) * chunk + (pid % PPC) * page + (k % TPP) * row
    x = KV + base[:, None] + h * 192
    k0 = tl.load(x + tl.arange(0, 128)[None, :], mask=ok[:, None], other=0.0)
    k1 = tl.load(x + 128 + tl.arange(0, 64)[None, :], mask=ok[:, None], other=0.0)
    score = tl.dot(q0, tl.trans(k0))
    score = tl.dot(q1, tl.trans(k1), score)
    age = pos[:, None] - k[None, :]
    score = tl.where((age >= 0) & (age < 128) & ok[None, :], score * 0.07216878364870322, -float("inf"))
    value = KV + base[:, None] + tl.num_programs(1) * 192 + h * 128
    v = tl.load(value + tl.arange(0, 128)[None, :], mask=ok[:, None], other=0.0)
    return score, v


@triton.jit
def _scale_pair(score, peak, SCALE: tl.constexpr):
    # Scale adjacent scores in one FP32x2 FMA. The per-row offset is
    # broadcast by Triton. Keep both results in FP32 for the softmax sum.
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b64 values, offsets, scale, result;
            mov.b64 values, {$2, $3};
            mov.b64 offsets, {$4, $5};
            mov.b64 scale, {$6, $7};
            fma.rn.f32x2 result, values, scale, offsets;
            mov.b64 {$0, $1}, result;
        }
        """,
        constraints="=r,=r,r,r,r,r,r,r",
        dtype=tl.float32,
        is_pure=True,
        pack=2,
        args=[score, (peak * -SCALE)[:, None], tl.full((), SCALE, tl.float32)],
    )


@triton.jit(do_not_specialize=["table_stride", "tiles"])
def _paged(
    Q,
    KV,
    O,
    LSE,
    CU,
    LENGTH,
    TABLE,
    SINK,
    q_stride,
    chunk_stride: tl.constexpr,
    page_stride: tl.constexpr,
    token_stride: tl.constexpr,
    table_stride,
    tiles,
    PPC: tl.constexpr,
    TPP: tl.constexpr,
    GROUP: tl.constexpr,
    WINDOW: tl.constexpr,
    BIAS: tl.constexpr,
    SPLITS: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    PAIR: tl.constexpr = False,
):
    # Query heads in a group share each load of the same KV head.
    pid = tl.program_id(0)
    b, tile = pid // tiles, pid % tiles
    h, split = tl.program_id(1), tl.program_id(2)
    if M == 128 and SPLITS > 1:
        # Launch adjacent splits of a query tile together on long prefixes.
        work = split * tiles + tile
        tile, split = work // SPLITS, work % SPLITS
    start = tl.load(CU + b)
    count = tl.load(CU + b + 1) - start
    if tile * M >= count * GROUP:
        return
    length = tl.load(LENGTH + b)
    r = tile * M + tl.arange(0, M)
    loc = r // GROUP
    valid = loc < count
    head = h * GROUP + r % GROUP
    pos = length - count + loc
    d = tl.arange(0, 128)
    tail = tl.arange(0, 64)
    q_ptr = Q + (start + loc).to(tl.int64) * q_stride + head * 192
    q0 = tl.load(q_ptr[:, None] + d[None, :], mask=valid[:, None], other=0.0)
    q1 = tl.load(q_ptr[:, None] + 128 + tail[None, :], mask=valid[:, None], other=0.0)
    if WINDOW == 128 and M == 128 and GROUP == 8 and BIAS:
        # Sixteen adjacent queries span at most 143 distinct keys. Load a
        # full window plus a 16-key tail and normalize once, including the sink.
        first_window = length - count + tile * (M // GROUP) - 127
        table = TABLE + b * table_stride
        logits, values = _window_tile(
            KV, table, first_window, pos, length, h, q0, q1, PPC, TPP, chunk_stride, page_stride, token_stride, 128
        )
        extra, more = _window_tile(
            KV, table, first_window + 128, pos, length, h, q0, q1, PPC, TPP, chunk_stride, page_stride, token_stride, 16
        )
        sink = tl.load(SINK + head).to(tl.float32)
        peak_window = tl.maximum(sink, tl.maximum(tl.max(logits, 1), tl.max(extra, 1)))
        prob = tl.exp(logits - peak_window[:, None])
        rest = tl.exp(extra - peak_window[:, None])
        total = tl.exp(sink - peak_window) + tl.sum(prob, 1) + tl.sum(rest, 1)
        weighted = tl.dot(prob.to(values.dtype), values)
        weighted = tl.dot(rest.to(more.dtype), more, weighted)
        out_offset = (start + loc) * (tl.num_programs(1) * GROUP) + head
        tl.store(O + out_offset[:, None] * 128 + d[None, :], weighted * (1.0 / total[:, None]), mask=valid[:, None])
        return
    if BIAS:
        # The LM sink has zero value and contributes exactly once to the denominator.
        peak = tl.load(SINK + head).to(tl.float32)
        denom = tl.full((M,), 1.0, tl.float32)
    else:
        peak = tl.full((M,), -float("inf"), tl.float32)
        denom = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, 128), tl.float32)
    end = tl.minimum(length, length - count + (tile + 1) * M // GROUP)
    if SPLITS > 1:
        span = tl.cdiv(tl.cdiv(length, N), SPLITS) * N
        first = split * span
        end = tl.minimum(end, first + span)
    elif WINDOW:
        # Jump to the oldest visible key instead of scanning the entire prefix.
        first = tl.maximum(0, length - count + tile * M // GROUP + 1 - WINDOW)
    else:
        first = 0
    GLOBAL_PREFILL: tl.constexpr = M == 128 and not WINDOW and not BIAS and Q.dtype.element_ty == tl.bfloat16
    SCALE: tl.constexpr = 0.07216878364870322
    LOG2_SCALE: tl.constexpr = SCALE * 1.4426950408889634
    # Every key through the first query's position is visible to the whole tile.
    if GLOBAL_PREFILL:
        boundary = (length - count + tile * M // GROUP + 1) // N * N
        stop = tl.maximum(first, tl.minimum(end, boundary))
    else:
        stop = first
    for phase in tl.static_range(0 if GLOBAL_PREFILL else 1, 2):
        masked = phase == 1
        lo = stop if masked else first
        hi = end if masked else stop
        # The masked prefill tail has at most two tiles. Pipeline the full
        # prefix only and preserve the launch defaults on other paths.
        for i in tl.range(lo, hi, N, num_stages=(3 - 2 * phase) if GLOBAL_PREFILL else None):
            idx = i + tl.arange(0, N)
            keep = idx < end if masked else tl.full((N,), True, tl.int1)
            if not masked and TPP == 32:
                # All rows can see these complete pages. Interleave them at
                # the same token offset for both K and V, and keep the tail in order.
                pages = tl.load(TABLE + b * table_stride + i // TPP + tl.arange(0, N // TPP))
                pagebase = (pages // PPC).to(tl.int64) * chunk_stride + (pages % PPC) * page_stride
                base = tl.reshape(pagebase[None, :] + tl.arange(0, TPP)[:, None] * token_stride, (N,))
            else:
                page = tl.load(TABLE + b * table_stride + idx // TPP, mask=keep, other=0)
                base = (page // PPC).to(tl.int64) * chunk_stride
                base += (page % PPC) * page_stride + (idx % TPP) * token_stride
            key = KV + base + h * 192
            k0 = tl.load(key[:, None] + d[None, :], mask=keep[:, None], other=0.0)
            k1 = tl.load(key[:, None] + 128 + tail[None, :], mask=keep[:, None], other=0.0)
            score = tl.dot(q0, tl.trans(k0))
            score = tl.dot(q1, tl.trans(k1), score)
            if not GLOBAL_PREFILL:
                score *= SCALE
            if masked:
                visible = (idx[None, :] <= pos[:, None]) & keep[None, :] & valid[:, None]
                if WINDOW:
                    visible &= idx[None, :] > pos[:, None] - WINDOW
                score = tl.where(visible, score, -float("inf"))
            new_peak = tl.maximum(peak, tl.max(score, 1))
            ref = tl.where(new_peak == -float("inf"), 0.0, new_peak)
            if GLOBAL_PREFILL:
                factor = tl.exp2((peak - ref) * LOG2_SCALE)
                if PAIR:
                    p = tl.exp2(_scale_pair(score, ref, LOG2_SCALE))
                else:
                    p = tl.exp2(score * LOG2_SCALE - ref[:, None] * LOG2_SCALE)
            else:
                factor = tl.exp(peak - ref)
                p = tl.exp(score - ref[:, None])
            denom = denom * factor + tl.sum(p, 1)
            value = KV + base + tl.num_programs(1) * 192 + h * 128
            v = tl.load(value[:, None] + d[None, :], mask=keep[:, None], other=0.0)
            acc = tl.dot(p.to(v.dtype), v, acc * factor[:, None])
            peak = new_peak
    norm = tl.where(denom > 0.0, denom, 1.0)
    result = acc / norm[:, None]
    if SPLITS > 1:
        if GLOBAL_PREFILL:
            offset = (((start + loc) * tl.num_programs(1) + h) * SPLITS + split) * GROUP + r % GROUP
            peak *= SCALE
        else:
            offset = ((b * tl.num_programs(1) + h) * SPLITS + split) * M + r
        tl.store(LSE + offset, tl.where(denom > 0.0, peak + tl.log(norm), -float("inf")), mask=valid)
    else:
        offset = (start + loc) * (tl.num_programs(1) * GROUP) + head
    tl.store(O + offset[:, None] * 128 + d[None, :], result, mask=valid[:, None])


def _prefill_slices(total, short=False):
    # On 148 SMs, 37 query tiles x 4 KV heads fill a wave per split.
    # Three such sets of 8-row tiles give 888 queries. Reserve a final
    # slice with room for at least three FP32 partials per query.
    first = 0
    while total - first > 4096 // 3:
        yield first, first + 888, 4
        first += 888
    size = total - first
    tiles = triton.cdiv(size, 8)
    # Minimize waves times work per split under the same workspace cap.
    limit = min(4, 4096 // size)
    # A medium prefix cannot amortize a fourth partial. Prefer no merge
    # when 1, 2 and 3 splits have the same predicted wave time.
    choices = range(1, 4) if short else range(2, limit + 1)
    splits = min(choices, key=lambda s: triton.cdiv(tiles * s, 37) / s)
    yield first, total, splits


def attention(q, layer, spec, batch, sink):
    group = spec.heads // spec.groups
    n = batch.seq_lens.numel()
    decode = batch.max_seqlen_q == 1 and len(q) == n
    splits = 32 if decode and not spec.window and sink is None else 1
    plan = ((0, len(q), splits),)
    pair = False
    m, keys, warps, stages = (16 if decode else 64), 64, 4, 2
    if (
        spec.window == 128
        and group == 8
        and sink is not None
        and batch.max_seqlen_q >= 672
        and q.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(q.device) == (10, 3)
    ):
        m = 128
    elif not decode and not spec.window and torch.cuda.get_device_capability(q.device)[0] == 10:
        if batch.max_seqlen_q >= 256:
            m, keys, warps, stages = 128, 128, 8, 3
            pair = torch.cuda.get_device_capability(q.device) == (10, 3)
            # Four FP32 partials cost 129 MiB at 1024 queries. Short prefixes
            # rarely cover the extra reduction, so use the host-side table width.
            capacity = batch.block_tables.shape[1] * layer.shape[2]
            if n == 1 and capacity >= 16384 and sink is None and q.dtype == torch.bfloat16:
                short = capacity < 32768
                if not short and len(q) <= 1024:
                    plan = ((0, len(q), 4),)
                elif len(q) <= (1024 if short else 4096):
                    # Only the 148-SM B300 has been profiled for wave balancing.
                    device = torch.cuda.get_device_properties(q.device)
                    if device.minor == 3 and device.multi_processor_count == 148:
                        plan = tuple(_prefill_slices(len(q), short))
        else:
            keys, stages = 128, 3
    out = q.new_empty((len(q), spec.heads, 128))
    values, lse = out, out
    rows = batch.cu_seqlens_q
    if plan[0][2] > 1:
        # All slices share one workspace and the same identity row map.
        count = max((end - start) * parts for start, end, parts in plan) * spec.heads
        values = torch.empty((count, 128), device=q.device, dtype=torch.float32)
        lse = torch.empty(count, device=q.device, dtype=torch.float32)
        if not decode:
            rows = torch.arange(max(end - start for start, end, _ in plan), device=q.device, dtype=torch.int32)
    for start, end, splits in plan:
        size = end - start
        if size == len(q):
            query, dest = q, out
            cu, lengths = batch.cu_seqlens_q, batch.seq_lens
            max_q = batch.max_seqlen_q
        else:
            # The first query in this slice sees the original prefix plus
            # earlier slices. Only trim the unprocessed suffix from lengths.
            query, dest = q[start:end], out[start:end]
            cu = batch.cu_seqlens_q.clamp_max(size)
            lengths = batch.seq_lens - (len(q) - end)
            max_q = size
        tiles = triton.cdiv(max_q * group, m)
        _paged[(n * tiles, spec.groups, splits)](
            query,
            layer,
            values,
            lse,
            cu,
            lengths,
            batch.block_tables,
            sink if sink is not None else q,
            q.stride(0),
            layer.stride(0),
            layer.stride(1),
            layer.stride(2),
            batch.block_tables.stride(0),
            tiles,
            layer.shape[1],
            layer.shape[2],
            group,
            spec.window,
            sink is not None,
            splits,
            m,
            keys,
            PAIR=pair,
            num_warps=warps,
            num_stages=stages,
        )
        if splits > 1:
            _decode_merge[(size, spec.groups)](
                values,
                lse,
                dest,
                rows,
                out.stride(0),
                out.stride(1),
                G=group,
                GP=group,
                D=128,
                S=splits,
                num_warps=4,
            )
    return out.flatten(1)


@triton.jit
def _prepare(
    QKV,
    KV,
    SLOTS,
    COS,
    SIN,
    row_stride,
    chunk_stride: tl.constexpr,
    page_stride: tl.constexpr,
    token_stride: tl.constexpr,
    G: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1) * 4 + tl.arange(0, 4)
    qh = tl.program_id(1) * (64 // G * 4) + tl.arange(0, 64 // G * 4)
    x = QKV + t * row_stride
    d = tl.arange(0, 32)
    c = tl.load(COS + t * 32 + d)
    s = tl.load(SIN + t * 32 + d)
    # Match the native rotary kernel projection rounding, including FMA order.
    q = x + qh[:, None] * 192 + d[None, :]
    q1 = tl.load(q).to(tl.float32)
    q2 = tl.load(q + 32).to(tl.float32)
    tl.store(q, tl.fma(q1, c[None, :], -q2 * s[None, :]))
    tl.store(q + 32, tl.fma(q2, c[None, :], q1 * s[None, :]))
    chunk = tl.load(SLOTS + t * 3).to(tl.int64)
    page = tl.load(SLOTS + t * 3 + 1).to(tl.int64)
    token = tl.load(SLOTS + t * 3 + 2).to(tl.int64)
    # K and V are consumed only through this cache. Skip a write back into QKV.
    dest = KV + chunk * chunk_stride + page * page_stride + token * token_stride
    kd = h[:, None] * 192 + d[None, :]
    k = x + 12288
    k1 = tl.load(k + kd).to(tl.float32)
    k2 = tl.load(k + kd + 32).to(tl.float32)
    tl.store(dest + kd, tl.fma(k1, c[None, :], -k2 * s[None, :]))
    tl.store(dest + kd + 32, tl.fma(k2, c[None, :], k1 * s[None, :]))
    tail = h[:, None] * 192 + 64 + tl.arange(0, 128)[None, :]
    tl.store(dest + tail, tl.load(k + tail))
    vd = G * 192 + h[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(dest + vd, tl.load(k + vd).to(tl.float32) * 0.707)


def prepare_qkv(qkv, layer, slots, cos, sin):
    """Return rotated Q in place and write rotated K and V × 0.707 to distinct, valid MiMo cache slots.

    The packed projection is temporary. The Q view shares its storage and
    the original K/V slice stays untouched. Slots contain (chunk, page, token).
    """
    n = len(qkv)
    if layer.ndim != 4 or layer.shape[-1] not in (1280, 2560) or layer.stride(-1) != 1:
        raise ValueError("expected a paged MiMo layer with four or eight KV heads")
    if (
        qkv.shape != (n, 12288 + layer.shape[-1])
        or qkv.stride(1) != 1
        or slots.shape != (n, 3)
        or slots.dtype not in (torch.int32, torch.int64)
        or cos.shape != (n, 32)
        or sin.shape != cos.shape
        or qkv.dtype != torch.bfloat16
        or layer.dtype != qkv.dtype
        or cos.dtype != torch.float32
        or sin.dtype != cos.dtype
        or not all(t.is_contiguous() for t in (slots, cos, sin))
        or not all(t.device == qkv.device for t in (layer, slots, cos, sin))
    ):
        raise ValueError("expected a BF16 MiMo projection, slot triples and contiguous FP32 rotary angles")
    g = layer.shape[-1] // 320
    if n:
        _prepare[(n, g // 4)](qkv, layer, slots, cos, sin, qkv.stride(0), *layer.stride()[:3], g, num_warps=2)
    return qkv[:, :12288].view(n, 64, 192)
