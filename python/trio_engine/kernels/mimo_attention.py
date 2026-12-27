"""MiMo Flash causal GQA on Trio's interleaved KV pages (192-D keys, 128-D values)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .paged import _decode_merge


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
    chunk_stride,
    page_stride,
    token_stride,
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
):
    # Query heads in a group share each load of the same KV head.
    pid = tl.program_id(0)
    b, tile = pid // tiles, pid % tiles
    h, split = tl.program_id(1), tl.program_id(2)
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
    for i in range(first, end, N):
        idx = i + tl.arange(0, N)
        keep = idx < end
        page = tl.load(TABLE + b * table_stride + idx // TPP, mask=keep, other=0)
        base = (page // PPC).to(tl.int64) * chunk_stride
        base += (page % PPC) * page_stride + (idx % TPP) * token_stride
        key = KV + base + h * 192
        k0 = tl.load(key[:, None] + d[None, :], mask=keep[:, None], other=0.0)
        k1 = tl.load(key[:, None] + 128 + tail[None, :], mask=keep[:, None], other=0.0)
        score = tl.dot(q0, tl.trans(k0))
        score = tl.dot(q1, tl.trans(k1), score) * 0.07216878364870322
        visible = (idx[None, :] <= pos[:, None]) & keep[None, :] & valid[:, None]
        if WINDOW:
            visible &= idx[None, :] > pos[:, None] - WINDOW
        score = tl.where(visible, score, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(score, 1))
        ref = tl.where(new_peak == -float("inf"), 0.0, new_peak)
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
        offset = ((b * tl.num_programs(1) + h) * SPLITS + split) * M + r
        tl.store(LSE + offset, tl.where(denom > 0.0, peak + tl.log(norm), -float("inf")))
    else:
        offset = (start + loc) * (tl.num_programs(1) * GROUP) + head
    tl.store(O + offset[:, None] * 128 + d[None, :], result, mask=valid[:, None])


def attention(q, layer, spec, batch, sink):
    group = spec.heads // spec.groups
    n = batch.seq_lens.numel()
    decode = batch.max_seqlen_q == 1 and len(q) == n
    splits = 32 if decode and not spec.window and sink is None else 1
    m, keys, warps, stages = (16 if decode else 64), 64, 4, 2
    # Global prefill streams the whole prefix per tile. Amortize each KV
    # load over eight queries per grouped head at desktop-sized cuts.
    if not decode and not spec.window and torch.cuda.get_device_capability(q.device)[0] == 10:
        if batch.max_seqlen_q >= 256:
            m, keys, warps, stages = 128, 128, 8, 3
        else:
            keys, stages = 128, 3
    tiles = triton.cdiv(batch.max_seqlen_q * group, m)
    out = q.new_empty((len(q), spec.heads, 128))
    values, lse = out, out
    if splits > 1:
        # The full-attention layout is exactly one group of 16 per split.
        count = n * spec.groups * splits * m
        values = torch.empty((count, 128), device=q.device, dtype=torch.float32)
        lse = torch.empty(count, device=q.device, dtype=torch.float32)
    _paged[(n * tiles, spec.groups, splits)](
        q,
        layer,
        values,
        lse,
        batch.cu_seqlens_q,
        batch.seq_lens,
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
        num_warps=warps,
        num_stages=stages,
    )
    if splits > 1:
        _decode_merge[(n, spec.groups)](
            values,
            lse,
            out,
            batch.cu_seqlens_q,
            out.stride(0),
            out.stride(1),
            G=group,
            GP=m,
            D=128,
            S=splits,
            num_warps=4,
        )
    return out.flatten(1)
