"""Experimental B300 long-history attention using fixed cuDNN plans."""

import os

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["COUNT"], do_not_specialize_on_alignment=["COUNT"])
def _mix(X, L, T, TL, C, CL, Out, COUNT, WIDTH: tl.constexpr):
    # Four adjacent [q,head] rows, all 128 V components; dense heads are folded into time.
    row = tl.program_id(0) * 4 + tl.arange(0, 4)
    q = row // 64
    h = row % 64
    dense = (h // 4) * WIDTH * 4 + q * 4 + h % 4
    tail = h * WIDTH + q
    d = tl.arange(0, 128)
    it = row[:, None] * 128 + d[None, :]
    ix = dense[:, None] * 128 + d[None, :]
    rest = tl.load(TL + tail)
    live = tl.load(CL + tail)
    peak = tl.maximum(rest, live)
    for i in tl.static_range(7):
        if i < COUNT:
            peak = tl.maximum(peak, tl.load(L[i] + dense))
    wa = tl.exp(rest - peak)
    wb = tl.exp(live - peak)
    den = wa + wb
    acc = tl.load(T + it).to(tl.float32) * wa[:, None] + tl.load(C + it).to(tl.float32) * wb[:, None]
    for i in tl.static_range(7):
        if i < COUNT:
            w = tl.exp(tl.load(L[i] + dense) - peak)
            den += w
            acc += tl.load(X[i] + ix).to(tl.float32) * w[:, None]
    tl.store(Out + it, acc / den[:, None])


def _offsets(like, length):
    seq = like.new_empty(2, dtype=torch.int32)
    seq[0].zero_()
    seq[1].fill_(length)
    return seq


def _history(query, prefix, triple):
    # Batch only complete, fully visible 64K blocks. Keep one partial output
    # and LSE per block, in the same order as the single-block plan.
    width, block = len(query), 65536
    count = len(prefix) // block
    copies = 3 if triple else 1
    x = query.view(width, 16, 4, 192).transpose(0, 1)
    x = x.expand(copies, -1, -1, -1, -1).contiguous().view(copies, 16, width * 4, 192)
    outputs, logs = [], []
    i = 0
    while i < count:
        b = copies if count - i >= copies else 1
        rows = prefix[i * block : (i + b) * block]
        k = rows[:, :768].view(b, block, 4, 192).transpose(1, 2)
        v = rows[:, 768:].view(b, block, 4, 128).transpose(1, 2)
        o, z = torch.ops.aten._scaled_dot_product_cudnn_attention.default(
            x[:b], k, v, None, True, 0.0, False, False, scale=192**-0.5
        )[:2]
        assert o.is_contiguous() and z.is_contiguous()
        if b == 1:
            outputs.append(o)
            logs.append(z)
        else:
            outputs.extend(o.view(b, 16, width * 4, 128).split(1))
            logs.extend(z.view(b, 16, width * 4).split(1))
        i += b
    return outputs, logs


def folded(q, kv):
    """Fold four adjacent query heads into time only over unmasked history."""
    n, past = len(q), len(kv) - len(q)
    block = 65536
    assert 512 < n <= 1024 and past > block and len(kv) <= 524288
    width = 768 if n <= 768 else 1024
    # Keep 1..65536 keys in the variable-length tail. This also avoids
    # ever calling cuDNN with an empty sequence on an exact block edge.
    blocks = (past - 1) // block
    start = blocks * block
    query = q.new_zeros((width, 64, 192))
    query[:n].copy_(q)
    # The entire first region is visible to every query. Grouping heads
    # 4:1 preserves ownership because each KV head serves 16 query heads.
    triple = width == 768 and blocks >= 3 and os.getenv("TRIO_MIMO_ONLINE_PREFILL") == "fold4-b3"
    outputs, logs = _history(query, kv[:start], triple)
    seq = _offsets(q, n)

    def segment(region, size, causal):
        # Fixed physical sizes prevent a fresh plan on every K. Only
        # explicitly visible rows are read, even for a partial history.
        rows = kv.new_empty((size, 1280))
        rows[: len(region)].copy_(region)
        k = rows[:, :768].view(size, 4, 192)
        v = rows[:, 768:].view(size, 4, 128)
        return torch.ops.aten._cudnn_attention_forward.default(
            query,
            k,
            v,
            None,
            seq,
            seq if causal else _offsets(q, len(region)),
            width,
            size,
            True,
            0.0,
            causal,
            False,
            scale=192**-0.5,
        )[:2]

    rest, rl = segment(kv[start:past], block, False)
    live, ll = segment(kv[past:], width, True)
    assert rest.is_contiguous() and live.is_contiguous() and rl.is_contiguous() and ll.is_contiguous()
    # Pad pointer lists, not tensors. Runtime count masks the unused slots
    # so the merge compiles once per width across all seven block counts.
    out = q.new_empty(n, 8192)
    _mix[(n * 16,)](
        tuple(outputs + [outputs[0]] * (7 - blocks)),
        tuple(logs + [logs[0]] * (7 - blocks)),
        rest,
        rl,
        live,
        ll,
        out,
        blocks,
        width,
        num_warps=4,
    )
    return out
