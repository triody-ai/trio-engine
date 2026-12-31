"""Grouped MiMo projections on packed MXFP4 weights. Keep BF16 activations."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


def _native_unpack():
    # SM103 only. Triton chooses its PTX dialect from the assembler it
    # actually invokes, which can be newer than the PyTorch CUDA runtime.
    try:
        from triton.backends.nvidia.compiler import get_ptxas, ptx_get_version

        return ptx_get_version(get_ptxas(103).version) >= 92
    except (ImportError, AttributeError, OSError, TypeError, ValueError, RuntimeError):
        return False


@torch.inference_mode()
def supported(device, *, wide=False):
    if (
        device.type != "cuda"
        or torch.__version__ != "2.14.0+cu130"
        or torch.version.cuda != "13.0"
        or not torch.cuda.get_device_name(device).startswith("NVIDIA B300")
        or torch.are_deterministic_algorithms_enabled()
        or not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        or not _native_unpack()
    ):
        return False

    # cuBLAS picks a different K reduction depending on M. Check its choices once before binding.
    generator = torch.Generator(device=device).manual_seed(718)
    limit = 1024 if wide else 512
    checks = []
    for k, n in ((2048, 4096), (4096, 2048)):
        x = torch.randn(limit, k, dtype=torch.bfloat16, device=device, generator=generator)
        w = torch.randn(n, k, dtype=torch.bfloat16, device=device, generator=generator)
        # The established 512-row contraction is the full-K reference.
        full = (
            torch.cat([torch.nn.functional.linear(panel, w) for panel in x.split(512)])
            if wide
            else torch.nn.functional.linear(x, w)
        )
        if k == 4096:
            a = x[:512].view(512, 2, -1).transpose(0, 1)
            b = w.view(n, 2, -1).permute(1, 2, 0)
            halves = torch.bmm(a, b, out_dtype=torch.float32)
            half = (halves[0] + halves[1]).to(x.dtype)
        for m in range(1, limit + 1):
            split = m <= 8 or m in (16, 64) or 32 <= m <= 40 or 49 <= m <= 56
            expected = half if k == 4096 and split else full
            checks.append((torch.nn.functional.linear(x[:m], w) == expected[:m]).all())
    return bool(torch.stack(checks).all())


@triton.jit
def _unpack(w, scale, BN: tl.constexpr, BK: tl.constexpr):
    # E2M1 stores the earlier element in the low nibble. PTX 9.2
    # converts both signed nibbles of a byte to BF16 in that order.
    convert: tl.constexpr = """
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
    # E8M0 code zero represents 2**-127, a BF16 subnormal.
    scale = tl.where(scale == 0, 0x40, scale.to(tl.int32) << 7).to(tl.uint16).to(tl.bfloat16, bitcast=True)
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
    N: tl.constexpr,
    K: tl.constexpr,
    SS: tl.constexpr,
    BN: tl.constexpr,
    PARTS: tl.constexpr,
    Up=None,
    UpScale=None,
    UpOut=None,
    Parts=None,
):
    group = tl.program_id(1)
    expert = tl.load(Experts + group // PARTS).to(tl.int64)
    if expert >= 256:
        return
    if Parts is not None:
        if tl.load(Parts + expert) != PARTS:
            return
    # One 64-row group shares a weight tile. Split-K gate/up needs two
    # accumulators per output, so give each half-group its own CTA.
    ROWS: tl.constexpr = 64 // PARTS
    order = Order + group * ROWS
    if PARTS == 2 and tl.load(order) == pairs:
        return
    trims = (tl.load(order + 16) == pairs).to(tl.int32)
    if PARTS == 1:
        trims += (tl.load(order + 32) == pairs).to(tl.int32)
    for trim in tl.static_range(3 if PARTS == 1 else 2):
        if trims == trim:
            m = tl.arange(0, ROWS >> trim)
            pair = tl.load(order + m)
            column = tl.program_id(0)
            n = column * BN + tl.arange(0, BN)
            valid = pair < pairs
            # Preserve the cuBLAS reduction order for the expert's whole routed population.
            for part in tl.static_range(PARTS):
                acc = tl.zeros((BN, ROWS >> trim), tl.float32)
                if Up is not None:
                    up_acc = tl.zeros((BN, ROWS >> trim), tl.float32)
                for tile in range(0, K // PARTS, 128):
                    base = tile + part * (K // PARTS)
                    k = base + tl.arange(0, 128)
                    row = pair // 8 if Up is not None else pair
                    x = tl.load(X + row[:, None] * K + k[None, :], mask=valid[:, None], other=0.0)
                    w = W.load([expert.to(tl.int32), column * BN, base // 8]).reshape(BN, 16)
                    if Up is not None:
                        ix = expert * SS + (base // 128 * N + n[:, None]) * 4 + tl.arange(0, 4)[None, :]
                        u = Up.load([expert.to(tl.int32), column * BN, base // 8]).reshape(BN, 16)
                        up_acc = tl.dot(_unpack(u, tl.load(UpScale + ix), BN, 128), tl.trans(x), up_acc)
                    else:
                        ix = expert * SS + n[:, None] * (K // 32) + base // 32 + tl.arange(0, 4)[None, :]
                    acc = tl.dot(_unpack(w, tl.load(Scale + ix), BN, 128), tl.trans(x), acc)
                if part == 0:
                    a0 = acc
                    if Up is not None:
                        u0 = up_acc
                else:
                    a0 = a0 + acc
                    if Up is not None:
                        u0 = u0 + up_acc
            dest = pair[:, None] * N + n[None, :]
            if Up is not None:
                tl.store(UpOut + dest, tl.trans(u0).to(tl.bfloat16), mask=valid[:, None])
            tl.store(Out + dest, tl.trans(a0).to(tl.bfloat16), mask=valid[:, None])


@triton.jit(do_not_specialize=["pairs"])
def _project_wide(
    X,
    W,
    Scale,
    Order,
    Experts,
    Out,
    pairs,
    N: tl.constexpr,
    K: tl.constexpr,
    SS: tl.constexpr,
    BN: tl.constexpr,
    PARTS: tl.constexpr,
    Up=None,
    UpScale=None,
    UpOut=None,
    Split=None,
    MERGE: tl.constexpr = False,
):
    group = tl.program_id(1)
    expert = tl.load(Experts + group).to(tl.int64)
    if expert >= 256:
        return
    order = Order + group * 32
    ROWS: tl.constexpr = 64 if MERGE else 32
    if MERGE:
        tl.static_assert(Split is None)
        # Groups of an expert are contiguous. Beyond 32 previous groups,
        # the lookback saturates and we process a single group.
        prior = group - 1 - tl.arange(0, 32)
        before = tl.load(Experts + prior, mask=prior >= 0, other=256)
        offset = tl.sum((before == expert).to(tl.int32), 0)
        if offset % 2 != 0:
            return
        other_expert = tl.load(Experts + group + 1, mask=group + 1 < tl.num_programs(1), other=256)
        merge_next = (offset < 32) & (other_expert == expert)
        trim_count = tl.where(merge_next, 0, 1 + (tl.load(order + 16) == pairs).to(tl.int32))
    else:
        trim_count = tl.load(order + 16) == pairs
    for trim in tl.static_range(3 if MERGE else 2):
        if trim_count == trim:
            m = tl.arange(0, ROWS >> trim)
            pair = tl.load(order + m)
            column = tl.program_id(0)
            n = column * BN + tl.arange(0, BN)
            valid = pair < pairs
            if Split is not None:
                a0 = tl.zeros((BN, ROWS >> trim), tl.float32)
                u0 = tl.zeros((BN, ROWS >> trim), tl.float32)
                left = tl.load(Split + expert)
                right = tl.load(Split + 256 + expert)
                split = tl.where(pair < 512 * 8, left, right) != 0
            # Preserve the cuBLAS reduction order for the expert's whole routed population.
            for part in tl.static_range(PARTS):
                acc = tl.zeros((BN, ROWS >> trim), tl.float32)
                if Up is not None:
                    up_acc = tl.zeros((BN, ROWS >> trim), tl.float32)
                if Split is not None and part == 1:
                    # Continue accumulating the unsplit rows in their original
                    # FP32 accumulators. Only the split rows start from zero.
                    acc = tl.where(split[None, :], 0.0, a0)
                    up_acc = tl.where(split[None, :], 0.0, u0)
                for tile in range(0, K // PARTS, 128):
                    base = tile + part * (K // PARTS)
                    k = base + tl.arange(0, 128)
                    row = pair // 8 if Up is not None else pair
                    x = tl.load(X + row[:, None] * K + k[None, :], mask=valid[:, None], other=0.0)
                    w = W.load([expert.to(tl.int32), column * BN, base // 8]).reshape(BN, 16)
                    ix = expert * SS + n[:, None] * (K // 32) + base // 32 + tl.arange(0, 4)[None, :]
                    if Up is not None:
                        u = Up.load([expert.to(tl.int32), column * BN, base // 8]).reshape(BN, 16)
                        up_acc = tl.dot(_unpack(u, tl.load(UpScale + ix), BN, 128), tl.trans(x), up_acc)
                    acc = tl.dot(_unpack(w, tl.load(Scale + ix), BN, 128), tl.trans(x), acc)
                if part == 0:
                    a0 = acc
                    if Up is not None:
                        u0 = up_acc
                elif Split is not None:
                    a0 = tl.where(split[None, :], a0 + acc, acc)
                    u0 = tl.where(split[None, :], u0 + up_acc, up_acc)
                else:
                    a0 = a0 + acc
                    if Up is not None:
                        u0 = u0 + up_acc
            dest = pair[:, None] * N + n[None, :]
            if Up is not None:
                tl.store(UpOut + dest, tl.trans(u0).to(tl.bfloat16), mask=valid[:, None])
            tl.store(Out + dest, tl.trans(a0).to(tl.bfloat16), mask=valid[:, None])


@triton.jit
def _combine(P, Mix, Out, D: tl.constexpr, T: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    d = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.full((B,), 0, tl.float32)
    for i in tl.static_range(8):
        acc += tl.load(P + (row * T + i) * D + d).to(tl.float32) * tl.load(Mix + row * T + i)
    tl.store(Out + row * D + d, acc)


@triton.jit(do_not_specialize=["M"])
def _prefix(Ids, Start, Half, M, K: tl.constexpr, B: tl.constexpr):
    i = tl.arange(0, K)
    ids = tl.load(Ids + i, mask=i < M, other=0).to(tl.int32)
    cnt = tl.histogram(ids, 256, mask=(i < M) & (ids >= 0) & (ids < 256))
    # This split is checked against the installed cuBLAS at bind, before any live input.
    split = (cnt <= 8) | (cnt == 16) | ((cnt >= 32) & (cnt <= 40)) | ((cnt >= 49) & (cnt <= 56)) | (cnt == 64)
    # Narrow launches also need to skip scale packing for inactive experts.
    parts = split.to(tl.int32)
    if B == 64:
        parts = tl.where(cnt == 0, 0, 1 + parts)
    tl.store(Half + tl.arange(0, 256), parts)
    padded = (cnt + B - 1) // B * B
    tl.store(Start + tl.arange(0, 256), tl.cumsum(padded, 0) - padded)


@triton.jit(do_not_specialize=["M"])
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
    half = torch.empty_like(start) if block == 64 else torch.zeros(257, **kwargs)
    # The 512-token warmup must cover short tails too. Mask inactive pairs
    # in the histogram instead of compiling a kernel for each route count.
    capacity = max(512 * 8, triton.next_power_of_2(m))
    _prefix[(1,)](ids, start, half, m, capacity, block, num_warps=8)
    _scatter[(triton.cdiv(m, 512),)](ids, start, order, experts, m, block, 512)
    return order, experts, half


def warm_routes(device, *, wide=False):
    # No weights, random state or KV. Warm both histogram capacities and the shared scatter.
    ids = torch.zeros((1024 if wide else 512, 8), dtype=torch.int64, device=device)
    _align_prefill(ids[:512], 64)
    if wide:
        _align_prefill(ids[:512], 32)
        _align_prefill(ids, 32)


@torch.inference_mode()
def warm_direct(device, weights, *, paired):
    # The smallest whole frame with a multi-row tail exercises the wide
    # histogram and both sides of the paired gate. No KV or RNG is used.
    x = torch.zeros((514, 4096), dtype=torch.bfloat16, device=device)
    ids = torch.arange(8, device=device).expand(len(x), -1)
    mix = torch.full(ids.shape, 0.125, dtype=torch.float32, device=device)
    direct(x, ids, mix, weights, paired=paired)
    # Short tails use separate packed-scale kernels even after a paired frame.
    direct(x[:64], ids[:64], mix[:64], weights)


def _direct_wide(x, ids, mix, weights, *, paired):
    """SM103. One or two FP32 dot products per gate and up row, then an unsplit down."""
    x = x.contiguous()
    ids, perm = ids.sort()
    mix = mix.gather(1, perm)
    (gate, gs), (up, us), (down, ds) = weights
    pairs = ids.numel()
    order, experts, half = _align_prefill(ids, 32)
    # Preserve the per-expert reduction order of the previous 512-row
    # scheduler step and its tail, while reading the weights only once.
    split = None
    if paired:
        assert 514 <= len(x) <= 1024
        split = torch.empty((2, 256), dtype=torch.int32, device=x.device)
        start = torch.empty_like(split[0])
        for i, part in enumerate(ids.split(512)):
            _prefix[(1,)](part, start, split[i], part.numel(), 4096, 32, num_warps=8)
        launches = ((2, experts),)
    else:
        mask = half[experts].bool()
        launches = ((1, torch.where(mask, 256, experts)), (2, torch.where(mask, experts, 256)))

    def matrix(w, columns):
        return TensorDescriptor.from_tensor(w.view(torch.int32), [1, columns, 16])

    g = x.new_empty((pairs, 2048))
    u = torch.empty_like(g)
    gw, uw = matrix(gate, 128), matrix(up, 128)
    # Gate and up use 128-column tiles. Down uses 256. Both produce 16 tiles.
    grid = (16, len(experts))
    # Four-warp split-K gate/up spills at 64 rows on SM103.
    merge = not paired and 514 <= len(x) <= 1024
    for parts, selected in launches:
        _project_wide[grid](
            x,
            gw,
            gs,
            order,
            selected,
            g,
            pairs,
            2048,
            4096,
            gs.stride(0),
            128,
            parts,
            uw,
            us,
            u,
            split,
            MERGE=merge and parts == 1,
            num_warps=4,
            num_stages=3,
        )
    h = torch.nn.functional.silu(g, inplace=True) * u
    y = x.new_empty((pairs, 4096))
    _project_wide[grid](
        h,
        matrix(down, 256),
        ds,
        order,
        experts,
        y,
        pairs,
        4096,
        2048,
        ds.stride(0),
        256,
        1,
        MERGE=merge,
        num_warps=4,
        num_stages=3,
    )
    out = torch.empty_like(x)
    _combine[(len(x), 4)](y, mix, out, 4096, 8, 1024, enable_fp_fusion=False)
    return out


@triton.jit
def _pack_scales(Gate, Up, Out, Parts, SS: tl.constexpr):
    # Each 128-wide K tile reads four adjacent E8M0 bytes per output
    # column. Put those quartets next to each other across columns.
    expert = tl.program_id(1)
    if tl.load(Parts + expert) == 0:
        return
    row = tl.program_id(0) * 64 + tl.arange(0, 64)
    src = tl.where(tl.program_id(2) == 0, Gate, Up)
    src += expert.to(tl.int64) * SS
    v = tl.load(src + row[:, None] * 128 + tl.arange(0, 128)[None, :])
    dst = Out + (expert + tl.program_id(2) * 256) * 2048 * 128
    group = tl.arange(0, 32)
    ix = (group[:, None, None] * 2048 + row[None, :, None]) * 4 + tl.arange(0, 4)[None, None, :]
    tl.store(dst + ix, tl.trans(v.reshape(64, 32, 4), 1, 0, 2))


def direct(x, ids, mix, weights, *, paired=False):
    """SM103. One or two FP32 dot products per gate and up row, then an unsplit down."""
    # A paired frame must keep the 512-row split. Only whole fold4 previews
    # have been verified with the packed 64-row tiles beyond that split.
    if paired or (len(x) > 512 and not (len(x) in (747, 748) and os.getenv("TRIO_MIMO_ONLINE_PREFILL") == "fold4")):
        return _direct_wide(x, ids, mix, weights, paired=paired)

    x = x.contiguous()
    ids, perm = ids.sort()
    mix = mix.gather(1, perm)
    (gate, gs), (up, us), (down, ds) = weights
    pairs = ids.numel()
    order, experts, parts = _align_prefill(ids, 64)

    # Only gate/up benefit. Keep the checkpoint layout shared with decode.
    packed = torch.empty((2, 256, 32, 2048, 4), device=x.device, dtype=torch.uint8)
    _pack_scales[(32, 256, 2)](gs, us, packed, parts, gs.stride(0), num_warps=4)
    gs, us = packed.unbind()

    def matrix(w, columns):
        return TensorDescriptor.from_tensor(w.view(torch.int32), [1, columns, 16])

    g = x.new_empty((pairs, 2048))
    u = torch.empty_like(g)
    gw, uw = matrix(gate, 128), matrix(up, 128)
    # Gate and up use 128-column tiles. Down uses 256. Both produce 16 tiles.
    for count in (1, 2):
        _project[(16, count * len(experts))](
            x,
            gw,
            gs,
            order,
            experts,
            g,
            pairs,
            2048,
            4096,
            gs.stride(0),
            128,
            count,
            uw,
            us,
            u,
            parts,
            num_warps=4,
            num_stages=3,
        )
    del packed, gs, us
    h = torch.nn.functional.silu(g, inplace=True) * u
    y = x.new_empty((pairs, 4096))
    _project[(16, len(experts))](
        h, matrix(down, 256), ds, order, experts, y, pairs, 4096, 2048, ds.stride(0), 256, 1, num_warps=4, num_stages=3
    )
    out = torch.empty_like(x)
    _combine[(len(x), 4)](y, mix, out, 4096, 8, 1024, enable_fp_fusion=False)
    return out
