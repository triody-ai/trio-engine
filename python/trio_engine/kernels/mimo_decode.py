"""One-token MiMo MXFP4 experts and global attention."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _unpack(W, S, IDS, OUT, WS: tl.constexpr, SS: tl.constexpr, SIZE: tl.constexpr, B: tl.constexpr):
    slot = tl.program_id(1)
    # A 256-expert layer spans more than 2 GiB.
    expert = tl.load(IDS + slot).to(tl.int64)
    i = tl.program_id(0) * B + tl.arange(0, B)
    byte = tl.load(W + expert * WS + i).to(tl.int32)
    power = tl.load(S + expert * SS + i // 16).to(tl.int32)
    # E8M0 code 0 means 2**-127, which exp2 can flush to zero.
    scale = tl.where(power == 0, 1 << 22, power << 23).to(tl.float32, bitcast=True)
    # E2M1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6. For normal values the
    # exponent and mantissa already occupy adjacent bits in the nibble.
    code = tl.join(byte & 15, byte >> 4)
    mag = code & 7
    bits = tl.where(mag > 1, (126 << 23) + (mag << 22), mag * (126 << 23))
    pair = (bits | ((code & 8) << 28)).to(tl.float32, bitcast=True)
    values = tl.reshape(pair * scale[:, None], (2 * B,))
    pos = slot * SIZE + tl.program_id(0) * (2 * B) + tl.arange(0, 2 * B)
    tl.store(OUT + pos, values.to(tl.bfloat16))


@triton.jit
def _combine(X, MIX, OUT, N: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    acc = tl.full((256,), 0, tl.float32)
    for j in tl.static_range(8):
        acc += tl.load(X + j * N + i).to(tl.float32) * tl.load(MIX + j)
    tl.store(OUT + i, acc)


def _expert_projection(hidden, matrices, ids, scratch, down=False):
    w, scale = matrices
    size = scratch.shape[1]
    out = []
    for start in (0, 4):
        _unpack[(size // 2048, 4)](
            w, scale, ids[:, start:], scratch, w.stride(0), scale.stride(0), size, 1024, num_warps=2
        )
        if down:
            y = torch.bmm(scratch.view(4, 4096, 2048), hidden[start : start + 4, :, None])
            out.append(y.squeeze(-1))
        else:
            # Wider GEMVs select a different accumulation order on SM103.
            for pair in scratch.split(2):
                out.append(F.linear(hidden, pair.view(4096, 4096)).view(2, 2048))
    return torch.cat(out)


def decode(x, ids, mix, weights):
    """Eight selected experts, processed in ascending expert order like the reference."""
    ids, order = ids.sort()
    mix = mix.gather(1, order)
    # Reuse 64 MiB between projections instead of decoding the whole expert bank.
    scratch = x.new_empty((4, 2048 * 4096))

    def project(hidden, matrices, down=False):
        return _expert_projection(hidden, matrices, ids, scratch, down)

    gate, up, down = weights
    y = project(F.silu(project(x, gate)) * project(x, up), down, down=True)
    out = torch.empty_like(x)
    _combine[(16,)](y, mix, out, 4096, enable_fp_fusion=False)
    return out


@triton.jit
def _route(IDS, SCORES, ORDERED, MIX):
    i = tl.arange(0, 8)
    ids = tl.load(IDS + i).to(tl.int32)
    # Top-k indices are distinct even when scores tie. Normalize in original
    # top-k order, then use the count of smaller indices as the destination.
    rank = tl.sum((ids[:, None] > ids[None, :]).to(tl.int32), 1)
    scores = tl.load(SCORES + ids)
    total = tl.sum(scores, 0)
    # Round exactly as the separate FP32 addition of 1e-20 and division.
    denom = tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, 0f1e3ce508;", constraints="=f,f", dtype=tl.float32, is_pure=True, pack=1, args=[total]
    )
    tl.store(ORDERED + rank, ids.to(tl.int64))
    tl.store(MIX + rank, tl.div_rn(scores, denom))


def route(ids, scores):
    ordered = torch.empty_like(ids)
    mix = scores.new_empty(1, 8)
    _route[(1,)](ids, scores, ordered, mix, num_warps=1, enable_fp_fusion=False)
    return ordered, mix


@triton.jit
def _append_window(RING, PRIOR, WRITE, CURRENT, OUT):
    row = tl.program_id(0)
    cols = tl.program_id(1) * 512 + tl.arange(0, 512)
    if row < 127:
        src = tl.load(PRIOR + row)
        value = tl.load(RING + src * 2560 + cols)
    else:
        slot = tl.load(WRITE)
        value = tl.load(CURRENT + cols)
        tl.store(RING + slot * 2560 + cols, value)
    tl.store(OUT + row * 2560 + cols, value)


def append_window(ring, prior, write, current):
    """Full active window only. The 127 reads exclude the slot being replaced."""
    out = torch.empty_like(ring)
    _append_window[(128, 5)](ring, prior, write, current, out, num_warps=2)
    return out


@triton.jit(do_not_specialize=["n"])
def _read(L, O, A, B, C, n, S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr):
    i = tl.program_id(0) * 2 + tl.arange(0, 2)
    chunk = tl.load(A + i, mask=i < n, other=0).to(tl.int64)
    page = tl.load(B + i, mask=i < n, other=0).to(tl.int64)
    token = tl.load(C + i, mask=i < n, other=0).to(tl.int64)
    offset = chunk * S0 + page * S1 + token * S2
    cols = tl.arange(0, 256)
    for j in tl.static_range(0, 1280, 256):
        v = tl.load(L + offset[:, None] + cols[None, :] + j, mask=i[:, None] < n, other=0.0)
        tl.store(O + i[:, None] * 1280 + cols[None, :] + j, v, mask=i[:, None] < n)


def gather(layer, address):
    """Copy two global KV rows per CTA, accounting for arena chunk padding."""
    n = address[0].numel()
    out = layer.new_empty(n, 1280)
    _read[(triton.cdiv(n, 2),)](layer, out, *address, n, *layer.stride()[:3], num_warps=2)
    return out


@triton.jit(do_not_specialize=["n"])
def _pv_segments(W, V, T, n, PARTS: tl.constexpr, STRIDE: tl.constexpr):
    # SM103 SIMT restarts its segments at each partition boundary.
    SEGMENT: tl.constexpr = 512 // PARTS
    p = tl.program_id(1)
    length = (n + PARTS - 1) // PARTS
    blocks = (length + SEGMENT - 1) // SEGMENT
    part = p // blocks
    start = part * length + (p % blocks) * SEGMENT
    end = tl.minimum(tl.minimum((part + 1) * length, n), start + SEGMENT)
    # Four adjacent queries share one KV head. Reuse one load of each V tile.
    row = tl.program_id(0) // 2 * 4 + tl.arange(0, 4)
    col = tl.program_id(0) % 2 * 64 + tl.arange(0, 64)
    a = W + row * n
    b = V + tl.program_id(0) // 8 * 128 + col
    acc = tl.full((4, 64), 0.0, tl.float32)
    for k in tl.range(start, end, loop_unroll_factor=8):
        w = tl.load(a + k).to(tl.float32)
        v = tl.load(b + k * STRIDE).to(tl.float32)
        acc = tl.fma(tl.broadcast_to(w[:, None], (4, 64)), tl.broadcast_to(v[None, :], (4, 64)), acc)
    tl.store(T + p * 8192 + row[:, None] * 128 + col[None, :], acc)


@triton.jit(do_not_specialize=["blocks"])
def _pv_finish(T, O, blocks, PARTS: tl.constexpr):
    off = tl.program_id(0) * 32 + tl.arange(0, 32)
    out = tl.full((32,), 0.0, tl.float32)
    for j in tl.static_range(PARTS):
        acc = tl.full((32,), 0.0, tl.float32)
        for i in tl.range(0, blocks, loop_unroll_factor=16):
            acc = acc + tl.load(T + (j * blocks + i) * 8192 + off)
        out = out + acc
    tl.store(O + off, out)


def odd_pv(weights, values):
    """Accumulate each partition in segment order, then round just the final result."""
    n = len(values)
    blocks = triton.cdiv(n, 512)
    parts = 4 if n <= 32767 else 2
    partials = weights.new_empty(parts * blocks, 8192, dtype=torch.float32)
    out = weights.new_empty(1, 8192)
    _pv_segments[(32, parts * blocks)](weights, values, partials, n, parts, values.stride(0), num_warps=2)
    _pv_finish[(256,)](partials, out, blocks, parts, num_warps=1)
    return out


def even_pv(weights, values):
    """Insert zeros in the probabilities at the same gap project() left in V."""
    n = weights.shape[-1]
    gap = n % 64
    pad = -n % 16
    scores = torch.cat((weights[..., :gap], weights.new_zeros((64, 1, pad)), weights[..., gap:]), dim=-1)
    return torch.bmm(scores.view(4, 16, n + pad), values.transpose(0, 1)).view(1, 8192)


@triton.jit(do_not_specialize=["n", "pad"])
def _project(Q, L, S, V, A, B, C, n, pad, S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, ODD: tl.constexpr):
    R: tl.constexpr = 32
    D: tl.constexpr = 32
    i = tl.program_id(0) * R + tl.arange(0, R)
    h = tl.program_id(1)
    off = (
        tl.load(A + i, mask=i < n, other=0).to(tl.int64) * S0
        + tl.load(B + i, mask=i < n, other=0).to(tl.int64) * S1
        + tl.load(C + i, mask=i < n, other=0).to(tl.int64) * S2
    )
    # Leave the leading incomplete reduction tile in place.
    vi = i + tl.where(i >= n % 64, pad, 0)
    m = h * 16 + tl.arange(0, 16)
    acc = tl.full((16, R), 0.0, tl.float32)
    for j in tl.static_range(0, 192, D):
        d = j + tl.arange(0, D)
        q = tl.load(Q + m[:, None] * 192 + d[None, :])
        k = tl.load(L + off[:, None] + h * 192 + d[None, :], mask=i[:, None] < n, other=0.0)
        if ODD:
            # Odd-width QK accumulates groups of eight. Fill the second half
            # of each 16-element MMA group with zeros in registers.
            qa = tl.reshape(q, (16 * D // 8, 8))
            kb = tl.reshape(k, (R * D // 8, 8))
            qa = tl.reshape(
                tl.permute(tl.join(qa, tl.full((16 * D // 8, 8), 0.0, tl.bfloat16)), (0, 2, 1)), (16, D * 2)
            )
            kb = tl.reshape(tl.permute(tl.join(kb, tl.full((R * D // 8, 8), 0.0, tl.bfloat16)), (0, 2, 1)), (R, D * 2))
            acc = tl.dot(qa, tl.trans(kb), acc)
        else:
            acc = tl.dot(q, tl.trans(k), acc)
    tl.store(S + m[:, None] * n + i[None, :], acc.to(tl.bfloat16), mask=i[None, :] < n)
    cols = tl.arange(0, 128) + 128 * h
    v = tl.load(L + off[:, None] + 768 + cols[None, :], mask=i[:, None] < n, other=0.0)
    tl.store(V + vi[:, None] * 512 + cols[None, :], v, mask=i[:, None] < n)


def project(q, layer, address):
    """Read each KV row once. Contract K directly and stage compact V for PV."""
    n = address[0].numel()
    pad = 0 if n % 2 else -n % 16
    s = layer.new_empty(64, 1, n)
    v = layer.new_empty(n + pad, 4, 128)
    if pad:
        v[n % 64 : n % 64 + pad].zero_()
    _project[(triton.cdiv(n, 32), 4)](q, layer, s, v, *address, n, pad, *layer.stride()[:3], n % 2 != 0, num_warps=1)
    return s, v


@triton.jit(do_not_specialize=["n", "span"], do_not_specialize_on_alignment=["n", "span"])
def _paged_split(
    Q, L, P, Stat, A, B, C, n, span, S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    g = pid % 4
    part = pid // 4
    head = g * 16 + tl.arange(0, 16)
    d = tl.arange(0, 128)
    e = tl.arange(0, 64)
    q0 = tl.load(Q + head[:, None] * 192 + d[None, :])
    q1 = tl.load(Q + head[:, None] * 192 + 128 + e[None, :])
    top = tl.full((16,), -float("inf"), tl.float32)
    den = tl.full((16,), 0.0, tl.float32)
    acc = tl.full((16, 128), 0.0, tl.float32)
    start = part * span
    end = tl.minimum(n, start + span)
    for pos in tl.range(start, end, BLOCK):
        i = pos + tl.arange(0, BLOCK)
        off = (
            tl.load(A + i, i < n, 0).to(tl.int64) * S0
            + tl.load(B + i, i < n, 0).to(tl.int64) * S1
            + tl.load(C + i, i < n, 0).to(tl.int64) * S2
        )
        k0 = tl.load(L + off[:, None] + g * 192 + d[None, :], i[:, None] < n, 0.0)
        k1 = tl.load(L + off[:, None] + g * 192 + 128 + e[None, :], i[:, None] < n, 0.0)
        v = tl.load(L + off[:, None] + 768 + g * 128 + d[None, :], i[:, None] < n, 0.0)
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), s)
        # log2(e) / sqrt(192) converts scaled logits to base two.
        s = tl.where(i[None, :] < n, s * 0.10411754627697264, -float("inf"))
        peak = tl.maximum(top, tl.max(s, 1))
        gain = tl.exp2(top - peak)
        p = tl.exp2(s - peak[:, None])
        den = den * gain + tl.sum(p, 1)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * gain[:, None])
        top = peak
    r = head * (tl.num_programs(0) // 4) + part
    tl.store(P + r[:, None] * 128 + d[None, :], acc)
    tl.store(Stat + r * 2, top)
    tl.store(Stat + r * 2 + 1, den)


@triton.jit(do_not_specialize=["count"], do_not_specialize_on_alignment=["count"])
def _paged_merge(P, Stat, Y, count, N: tl.constexpr, D: tl.constexpr):
    # One full reduction per output strip, no serial inner loop.
    pid = tl.program_id(0)
    h = pid // (128 // D)
    d = (pid % (128 // D)) * D + tl.arange(0, D)
    idx = tl.arange(0, N)
    off = h * count + idx
    m = tl.load(Stat + 2 * off, idx < count, -float("inf"))
    z = tl.load(Stat + 2 * off + 1, idx < count, 0.0)
    x = tl.load(P + off[:, None] * 128 + d[None, :], idx[:, None] < count, 0.0)
    w = tl.exp2(m - tl.max(m, 0))
    tl.store(Y + h * 128 + d, tl.sum(x * w[:, None], 0) / tl.sum(z * w, 0))


def paged_decode(q, layer, address):
    """One BF16 query, 16 heads sharing each of four paged KV groups.

    Split the sequence into at most 256 stripes, each a whole number of
    64-token tiles. Only the final tile can be short. Keep the maxima,
    denominators and unnormalized values in FP32 through the merge.
    """
    n = address[0].numel()
    span = triton.cdiv(n, 256 * 64) * 64
    count = triton.cdiv(n, span)
    partial = q.new_empty((64, count, 128), dtype=torch.float32)
    stats = q.new_empty((64, count, 2), dtype=torch.float32)
    out = q.new_empty((1, 8192))
    _paged_split[(count * 4,)](
        q, layer, partial, stats, *address, n, span, *layer.stride()[:3], 64, num_warps=2, num_stages=2
    )
    _paged_merge[(512,)](partial, stats, out, count, 256, 16, num_warps=4)
    return out
