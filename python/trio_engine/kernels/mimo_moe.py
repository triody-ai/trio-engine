"""Grouped MiMo projections on packed MXFP4 weights. Keep BF16 activations."""

from __future__ import annotations

from functools import cache

import torch
import triton
import triton.language as tl

from .moe import align


@cache
def _native_unpack():
    # SM103 only. Triton chooses its PTX dialect from the assembler it
    # actually invokes, which can be newer than the PyTorch CUDA runtime.
    try:
        from triton.backends.nvidia.compiler import get_ptxas, ptx_get_version

        return ptx_get_version(get_ptxas(103).version) >= 92
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError):
        return False


@triton.jit
def _unpack(w, scale, BN: tl.constexpr, BK: tl.constexpr, DIRECT: tl.constexpr):
    # E2M1 stores the earlier element in the low nibble. PTX 9.2
    # converts both signed nibbles of a byte to BF16 in that order.
    # Older assemblers keep the byte lookup for the same eight BF16 values.
    convert: tl.constexpr = (
        """
            {
                .reg .b8 a,b,c,d;
                .reg .b32 y;
                mov.b32 {a,b,c,d}, $8;
                cvt.rn.bf16x2.e2m1x2 y, a;
                mov.b32 {$0,$1}, y;
                cvt.rn.bf16x2.e2m1x2 y, b;
                mov.b32 {$2,$3}, y;
                cvt.rn.bf16x2.e2m1x2 y, c;
                mov.b32 {$4,$5}, y;
                cvt.rn.bf16x2.e2m1x2 y, d;
                mov.b32 {$6,$7}, y;
            }
            """
        if DIRECT
        else """
            {
                .reg .b32 x, m, q, hi, lo1, hi1, lo2, hi2, t, y;
                mov.b32 x, $8;
                and.b32 m, x, 0x77777777;
                shr.u32 q, m, 16;
                prmt.b32 lo1, 0xc0800000, 0xc0804000, m;
                prmt.b32 lo2, 0xc0800000, 0xc0804000, q;
                prmt.b32 hi1, 0x3f3f3f00, 0x40404040, m;
                prmt.b32 hi2, 0x3f3f3f00, 0x40404040, q;
                shl.b32 t, x, 4;
                prmt.b32 hi, t, x, 0x5140;
                lop3.b32 hi, hi, 0x80808080, hi1, 0xea;
                prmt.b32 y, lo1, hi, 0x5140;
                mov.b32 {$0,$1}, y;
                prmt.b32 y, lo1, hi, 0x7362;
                mov.b32 {$2,$3}, y;
                prmt.b32 hi, t, x, 0x7362;
                lop3.b32 hi, hi, 0x80808080, hi2, 0xea;
                prmt.b32 y, lo2, hi, 0x5140;
                mov.b32 {$4,$5}, y;
                prmt.b32 y, lo2, hi, 0x7362;
                mov.b32 {$6,$7}, y;
            }
            """
    )
    a, b, c, d, e, f, g, h = tl.inline_asm_elementwise(
        convert,
        constraints="=h,=h,=h,=h,=h,=h,=h,=h,r",
        dtype=(tl.bfloat16,) * 8,
        is_pure=True,
        pack=1,
        args=[w],
    )
    # Pair bytes from each half so the final join restores a,b,...,h.
    p = tl.join(tl.join(a, e), tl.join(c, g))
    q = tl.join(tl.join(b, f), tl.join(d, h))
    v = tl.join(p, q).reshape(BN, BK // 32, 32)
    # Match dot_scaled on SM103. Code 0 maps to zero, 255 to a quiet NaN.
    scale = tl.where(scale == 255, 0x7FC0, scale.to(tl.int32) << 7).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    return tl.inline_asm_elementwise(
        "mul.rn.bf16x2 $0, $1, $2;",
        constraints="=r,r,r",
        dtype=tl.bfloat16,
        is_pure=True,
        pack=2,
        args=[v, scale[:, :, None]],
    ).reshape(BN, BK)


@triton.jit(do_not_specialize=["pairs"])
def _project(
    X,
    W,
    Scale,
    Order,
    Experts,
    Out,
    pairs,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    TOP: tl.constexpr,
    SINGLE: tl.constexpr,
    PREFILL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    DIRECT: tl.constexpr = False,
    BULK: tl.constexpr = False,
    Up=None,
    UpScale=None,
    UpOut=None,
):
    group = tl.program_id(1) if PREFILL else tl.program_id(0)
    # The last experts start beyond 2 GiB in a release layer.
    expert = tl.load(Experts + group).to(tl.int64)
    if expert >= E:
        return
    order = Order + group * BM if not SINGLE else Order
    # Scatter fills each expert from the left, with a suffix of sentinel
    # pairs. A sentinel at the midpoint proves the whole upper half is empty.
    narrow = tl.load(order + BM // 2) == pairs if DIRECT else False
    for trim in tl.static_range(2 if DIRECT else 1):
        if narrow == trim:
            m = tl.arange(0, BM >> trim)
            if SINGLE:
                pair = tl.where(m == 0, group, pairs)
            else:
                pair = tl.load(order + m)
            column = tl.program_id(0) if PREFILL else tl.program_id(1)
            n = column * BN + tl.arange(0, BN)
            valid = pair < pairs
            # Put the 128 decoded weight rows on the M axis for SM103 MMA.
            if PREFILL:
                acc = tl.zeros((BN, BM >> trim), tl.float32)
            else:
                acc = tl.zeros((BM >> trim, BN), tl.float32)
            if Up is not None:
                up_acc = tl.zeros((BN, BM >> trim), tl.float32)
            for base in range(0, K, BK):
                k = base + tl.arange(0, BK)
                x = tl.load(X + (pair[:, None] // TOP) * K + k[None, :], mask=valid[:, None], other=0.0)
                if BULK:
                    w = W.load([expert.to(tl.int32), column * BN, base // 8]).reshape(BN, BK // 8)
                elif PREFILL:
                    b = base // 8 + tl.arange(0, BK // 8)
                    w = tl.load(
                        W.to(tl.pointer_type(tl.uint32)) + expert * (STRIDE // 4) + n[:, None] * (K // 8) + b[None, :]
                    )
                else:
                    b = base // 2 + tl.arange(0, BK // 2)
                    w = tl.load(W + expert * STRIDE + n[:, None] * (K // 2) + b[None, :])
                s = base // 32 + tl.arange(0, BK // 32)
                scale = tl.load(Scale + expert * SCALE_STRIDE + n[:, None] * (K // 32) + s[None, :])
                if Up is not None:
                    codes = tl.load(UpScale + expert * SCALE_STRIDE + n[:, None] * (K // 32) + s[None, :])
                    second = Up.load([expert.to(tl.int32), column * BN, base // 8]).reshape(BN, BK // 8)
                    up_acc = tl.dot(_unpack(second, codes, BN, BK, DIRECT), tl.trans(x), up_acc)
                if PREFILL:
                    acc = tl.dot(_unpack(w, scale, BN, BK, DIRECT), tl.trans(x), acc)
                else:
                    acc = tl.dot_scaled(x, None, "bf16", tl.trans(w), scale, "e2m1", acc)
            if PREFILL:
                acc = tl.trans(acc)
            if Up is not None:
                tl.store(UpOut + pair[:, None] * N + n[None, :], tl.trans(up_acc).to(tl.bfloat16), mask=valid[:, None])
            tl.store(Out + pair[:, None] * N + n[None, :], acc.to(tl.bfloat16), mask=valid[:, None])


def tiles(pairs, count, hidden, middle):
    """B300, packed MiMo Flash. Pad by the expected rows per expert, never the entire batch."""
    if (count, hidden, middle) != (256, 4096, 2048):
        return (16 if pairs <= count * 32 else 32, 64, 64, 4, 2)
    if pairs <= 16:
        return 16, 32, 256, 2, 3
    if pairs <= count * 8:
        return 16, 128, 128, 4, 3
    if pairs <= count * 48:
        return 32, 128, 64, 4, 3
    return 64, 128, 64, 4, 3


@triton.jit
def _combine(P, Mix, Out, D: tl.constexpr, T: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    t = tl.arange(0, T)
    d = tl.program_id(1) * B + tl.arange(0, B)
    p = tl.load(P + (row * T + t[:, None]) * D + d[None, :])
    w = tl.load(Mix + row * T + t)
    tl.store(Out + row * D + d, tl.sum(p.to(tl.float32) * w[:, None], axis=0))


@triton.jit
def _prefix(Ids, Start, M, K: tl.constexpr, B: tl.constexpr):
    i = tl.arange(0, K)
    ids = tl.load(Ids + i, mask=i < M, other=0).to(tl.int32)
    cnt = tl.histogram(ids, 256, mask=(i < M) & (ids >= 0) & (ids < 256))
    padded = (cnt + B - 1) // B * B
    tl.store(Start + tl.arange(0, 256), tl.cumsum(padded, 0) - padded)


@triton.jit
def _scatter(Ids, Start, Order, Experts, M, B: tl.constexpr, L: tl.constexpr):
    i = tl.program_id(0) * L + tl.arange(0, L)
    e = tl.load(Ids + i, mask=i < M, other=0).to(tl.int32)
    valid = (i < M) & (e >= 0) & (e < 256)
    pos = tl.atomic_add(Start + e, 1, mask=valid, sem="relaxed")
    tl.store(Order + pos, i, mask=valid)
    tl.store(Experts + pos // B, e, mask=valid & ((pos % B) == 0))


def _align_prefill(ids, block):
    # At most block - 1 holes per expert. Atomic positions can reorder
    # pairs within an expert since _project scatters to original pair IDs.
    m = ids.numel()
    ids = ids.flatten()
    kwargs = dict(dtype=torch.int32, device=ids.device)
    start = torch.empty(256, **kwargs)
    n = (m + 256 * (block - 1)) // block
    order = torch.full((n * block,), m, **kwargs)
    experts = torch.full((n,), 256, **kwargs)
    _prefix[(1,)](ids, start, m, triton.next_power_of_2(m), block, num_warps=8)
    _scatter[(triton.cdiv(m, 512),)](ids, start, order, experts, m, block, 512)
    return order, experts


def grouped(x, ids, mix, weights, *, tile=None):
    gate, up, down = weights
    tokens, top = ids.shape
    pairs = tokens * top
    count = gate[0].shape[0]
    single = pairs <= 16
    prefill = (
        tile is None
        and 672 <= tokens <= 4096
        and (count, top, x.shape[1], gate[0].shape[1]) == (256, 8, 4096, 2048)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and ids.dtype in (torch.int32, torch.int64)
        and ids.is_contiguous()
        and mix.shape == ids.shape
        and mix.dtype == torch.float32
        and mix.is_contiguous()
        and all(t.dtype == torch.uint8 for pair in weights for t in pair)
        and all(
            packed.storage_offset() % 4 == 0 and packed.data_ptr() % 4 == 0 and packed.stride(0) % 4 == 0
            for packed, _ in weights
        )
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device) == (10, 3)
    )
    direct = prefill and _native_unpack()
    if prefill:
        # Once average fan-in exceeds 64, decoding weights twice per
        # expert costs more than padding. Keep shared memory bounded
        # by halving the K tile for the larger accumulator.
        if pairs > count * 64:
            block, columns, bk, warps, stages = 128, 128, 64, 4, 4
        else:
            block, columns, bk, warps, stages = 64, 128, 128, 4, 3
    else:
        block, columns, bk, warps, stages = tile or tiles(pairs, count, x.shape[1], gate[0].shape[1])
    if single:
        order = experts = ids.flatten()
    elif prefill:
        order, experts = _align_prefill(ids, block)
    else:
        order, experts = align(ids, count, block)

    def project(inputs, matrices, routes, gate_up=False):
        packed, scales = matrices
        width = packed.shape[1]
        # Direct unpack also pays for bulk transfers on the smaller K tile.
        bulk = (
            prefill
            and (bk == 128 or direct)
            and packed.data_ptr() % 16 == 0
            and packed.stride(1) == packed.shape[2]
            and packed.stride(2) == 1
            and packed.stride(0) % 16 == 0
        )
        # Use a broader output tile for the down projection to reuse
        # each loaded activation across twice as many output columns.
        bn = 256 if bulk and direct and routes == 1 and bk == 128 and width == 4096 else columns
        if width % bn or inputs.shape[1] % bk:
            raise ValueError("MiMo projection requires whole N and K tiles")
        out = torch.empty((pairs, width), device=x.device, dtype=x.dtype)
        grid = (width // bn, experts.numel()) if prefill else (experts.numel(), width // bn)
        up_matrix = up_scale = up_out = None
        matrix = packed
        if bulk:
            from triton.tools.tensor_descriptor import TensorDescriptor

            matrix = TensorDescriptor.from_tensor(packed.view(torch.int32), [1, bn, bk // 8])
            # The gate and up projections read the same routed activations.
            # Share each load only where both descriptors fit the measured tile.
            if (
                gate_up
                and direct
                and bk == 128
                and up[0].data_ptr() % 16 == 0
                and up[0].shape == packed.shape
                and up[0].stride() == packed.stride()
                and up[1].shape == scales.shape
                and up[1].stride() == scales.stride()
            ):
                up_matrix = TensorDescriptor.from_tensor(up[0].view(torch.int32), [1, bn, bk // 8])
                up_scale = up[1]
                up_out = torch.empty_like(out)
        _project[grid](
            inputs,
            matrix,
            scales,
            order,
            experts,
            out,
            pairs,
            count,
            width,
            inputs.shape[1],
            packed.stride(0),
            scales.stride(0),
            routes,
            single,
            prefill,
            block,
            bn,
            bk,
            DIRECT=direct,
            BULK=bulk,
            Up=up_matrix,
            UpScale=up_scale,
            UpOut=up_out,
            num_warps=warps,
            num_stages=stages,
        )
        return (out, up_out) if gate_up else out

    gate_x, up_x = project(x, gate, top, gate_up=True)
    gate_x = torch.nn.functional.silu(gate_x, inplace=up_x is not None)
    gate_x.mul_(project(x, up, top) if up_x is None else up_x)
    del up_x
    projected = project(gate_x, down, 1).view(tokens, top, -1)
    if prefill:
        result = torch.empty_like(x)
        _combine[(tokens, x.shape[1] // 1024)](projected, mix, result, x.shape[1], top, 1024)
        return result
    return (projected * mix[..., None]).sum(1).to(x.dtype)
