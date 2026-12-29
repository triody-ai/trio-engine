"""One-token MiMo MXFP4 experts. Keep the routed indices on the device."""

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


def decode(x, ids, mix, weights):
    """Eight selected experts, processed in ascending expert order like the reference."""
    ids, order = ids.sort()
    mix = mix.gather(1, order)
    # Reuse 64 MiB between projections instead of decoding the whole expert bank.
    scratch = x.new_empty((4, 2048 * 4096))

    def project(hidden, matrices, down=False):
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

    gate, up, down = weights
    y = project(F.silu(project(x, gate)) * project(x, up), down, down=True)
    out = torch.empty_like(x)
    _combine[(16,)](y, mix, out, 4096, enable_fp_fusion=False)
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
def _pv_segments(W, V, T, n, PARTS: tl.constexpr):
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
        v = tl.load(b + k * 1280).to(tl.float32)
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
    _pv_segments[(32, parts * blocks)](weights, values, partials, n, parts, num_warps=2)
    _pv_finish[(256,)](partials, out, blocks, parts, num_warps=1)
    return out


@triton.jit(do_not_specialize=["n"])
def _insert_gap(V, OUT, n):
    rows = tl.program_id(0) * 2 + tl.arange(0, 2)
    cols = tl.arange(0, 512)
    gap = n % 64
    pad = 16 - n % 16
    dest = rows + tl.where(rows >= gap, pad, 0)
    x = tl.load(V + rows[:, None] * 1280 + cols[None, :])
    tl.store(OUT + dest[:, None] * 512 + cols[None, :], x)


def even_pv(weights, values):
    # The reference starts the K reduction with a partial 64-position tile.
    n = len(values)
    gap = n % 64
    pad = 16 - n % 16
    scores = torch.cat((weights[..., :gap], weights.new_zeros((64, 1, pad)), weights[..., gap:]), dim=-1)
    v = values.new_empty((n + pad, 4, 128))
    v[gap : gap + pad].zero_()
    _insert_gap[(n // 2,)](values, v, n, num_warps=2)
    return torch.bmm(scores.view(4, 16, n + pad), v.transpose(0, 1)).view(1, 8192)
