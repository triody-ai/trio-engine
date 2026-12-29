"""Compare native MiMo global prefill against block maxima captured during QK."""

import argparse
import functools
import gc
import math
from pathlib import Path

import torch
from mimo_global_fused import compile_module, compile_stats, turns
from mimo_global_growth import PADDED, UNPADDED, measure, replay, shapes
from mimo_global_live_bench import SPEC
from mimo_global_tail_bench import combine as require_odd_pv
from mimo_global_tail_bench import exact

from trio_engine.kernels import mimo_global as op
from trio_engine.models import mimo_native as native


@functools.cache
def source():
    # Only replace the first score read. Preserve causal writes, lane order and probability rounding.
    src = op._SOURCE
    start = src.index("    float m = -__int_as_float")
    stop = src.index("    m = scaled(narrow(row_max(m)))")
    signature = "int k, int q, int pitch"
    assert src.count(signature) == 1 and start < stop
    src = (
        src[:start]
        + """    float m = -__int_as_float(0x7f800000);
    int tiles = (k + 127) / 128;
    for (int j=t; j<tiles; j+=256) m = fmaxf(m,widen(partials[blockIdx.x*tiles+j]));
"""
        + src[stop:]
    )
    return src.replace(signature, signature + ", const B *partials")


def normalize(scores, part):
    h, q, n = scores.shape
    pitch = scores.stride(1)
    assert scores.stride() == (q * pitch, pitch, 1) and scores.data_ptr() % 8 == 0
    assert part.shape == (h * q, (n + 127) // 128) and part.is_contiguous()
    kernel = compile_stats(scores.device, source())
    kernel(grid=(h * q, 1, 1), block=(256, 1, 1), args=[scores, n, q, pitch, part])
    return scores if n % 2 else scores.as_strided((h, q, pitch), scores.stride())


def combine(weights, v):
    if weights.shape[1] in (160, 512) and len(v) % 2:
        return require_odd_pv(weights, v)
    return op.combine(weights, v)


def attend(x, k, v):
    from mimo_global_qk import project

    return combine(normalize(*project(x, k)), v)


def logical(s):
    # For even padded K the first scores are at a positive offset before normalization.
    n, pitch = s.size(2), s.stride(1)
    if n % 2 or n == pitch:
        return s
    return s.as_strided((*s.shape[:2], pitch), s.stride())[..., pitch - n :]


def check_max(raw, part):
    # Bound diagnostic scratch independently of the 64-head allocation.
    h, q, n = raw.shape
    mask = torch.ones((q, q), dtype=torch.bool, device=raw.device).triu_(1)
    for scores, maxima in zip(raw.split(4), part.view(h, q, -1).split(4), strict=True):
        x = torch.nn.functional.pad(scores, (0, -n % 128), value=-torch.inf)
        x[..., n - q : n].masked_fill_(mask, -torch.inf)
        x.masked_fill_(x.isnan(), -torch.inf)
        exact(x.unflatten(-1, (-1, 128)).amax(-1), maxima)


def check(x, k, v):
    from mimo_global_qk import project

    raw = op.project(x, k)
    trial, part = project(x, k)
    assert raw.stride() == trial.stride()
    exact(logical(raw), logical(trial))
    check_max(logical(raw), part)
    expected = op.normalize(raw)
    assert expected is not None
    weights = normalize(trial, part)
    exact(expected, weights)
    q = len(x)
    future = torch.ones((q, q), dtype=torch.bool, device=x.device).triu_(1)
    assert not torch.count_nonzero(weights[..., -q:].masked_select(future))
    y = combine(expected, v)
    exact(y, combine(weights, v))
    return y


@functools.cache
def k8_stats(device):
    src = Path(__file__).with_name("mimo_global_k8.cu").read_text()
    return compile_module(device, src, ["peak", "denom"])


def ordered(x, k, v, *, expected=None, k8=False, pack=False, launches=None):
    from mimo_global_ordered import _finish, _output, _stats

    q, n = len(x), len(k)
    assert 128 <= q <= 512 and 32000 <= n <= 524288
    assert not pack or k8
    assert x.is_cuda and x.device == k.device == v.device
    assert x.dtype == k.dtype == v.dtype == torch.bfloat16
    assert x.shape == (q, 4, 16, 192)
    assert k.shape == (n, 768) and v.shape == (n, 512)
    assert k.stride() == v.stride() == (1280, 1)
    tx = x.permute(1, 2, 0, 3).contiguous()
    rows, m, bm = 64 * q, 16 * q, 128
    phases = 4 // math.gcd(4, n)
    part = x.new_empty((rows, 32), dtype=torch.float32)
    mx = x.new_empty((rows,), dtype=torch.float32)
    den = torch.empty_like(mx)
    y = x.new_empty((4, m, 128))
    blocks = math.ceil(m / bm)
    wrong = pitch = extra = None
    if expected is not None:
        pitch, extra = expected.stride(1), expected.size(-1) - n
        assert expected.shape[:2] == (64, q) and expected.stride() == (q * pitch, pitch, 1)
        wrong = x.new_full((4 * blocks,), -1, dtype=torch.int32)
    grid = (phases * math.ceil(m / (phases * bm)), 32, 4)
    odd = bool(n % 2)
    if k8:
        assert odd and tx.data_ptr() % 4 == k.data_ptr() % 4 == 0
        kernels = k8_stats(x.device)
    for is_sum, result in [(False, mx), (True, den)]:
        if k8:
            kernel = kernels["denom" if is_sum else "peak"]
            kernel(grid=grid, block=(128, 1, 1), args=[tx, k, part, mx, q, n])
        else:
            _stats[grid](
                tx, k, part, mx, q, n, m, phases, odd, bm, is_sum, num_warps=8, num_stages=1, enable_reflect_ftz=False
            )
        _finish[(rows // 32,)](part, result, rows, 32, is_sum, num_warps=4, num_stages=1, enable_reflect_ftz=False)
    output = _output[(blocks, 4)](
        tx,
        k,
        v,
        mx,
        den,
        y,
        expected,
        wrong,
        pitch,
        extra,
        q,
        n,
        m,
        odd,
        bm,
        32,
        PACKED=pack,
        num_warps=8,
        num_stages=1,
        enable_reflect_ftz=False,
    )
    if k8:
        # Check the launched specialization, even when both variants yield identical values.
        packed = output.src.constants[(_output.arg_names.index("PACKED"),)]
        assert packed is pack
        if launches is not None:
            launches.append((q, n, packed))
    out = y.view(4, 16, q, 128).permute(2, 0, 1, 3).reshape(q, -1)
    if expected is None:
        return out
    assert not wrong.count_nonzero().item()
    return out, torch.stack((mx, den), dim=1)


def check_ordered(x, k, v, *, stress=False, k8=False, pack=False):
    # Retain only A's scores. Compare probabilities in each challenger without allocating a second matrix.
    q, n = len(x), len(k)
    raw = op.project(x, k)
    stats = x.new_empty((q * 64, 2), dtype=torch.float32)
    kernel = compile_stats(x.device)
    kernel(grid=(q * 64, 1, 1), block=(256, 1, 1), args=[raw, n, q, raw.stride(1), stats])
    weights = op.normalize(raw)
    assert weights is not None
    if stress:
        assert weights[16, 2, 1].view(torch.int16).item() == 66
    expected = combine(weights, v)
    for packed in (False, True) if pack else (False,):
        out, actual = ordered(x, k, v, expected=weights, k8=k8, pack=packed)
        assert torch.equal(actual.view(torch.int32), stats.view(torch.int32))
        exact(expected, out)
        exact(expected, ordered(x, k, v, k8=k8, pack=packed))
    return expected


def probe_rounding(x, k):
    if len(k) >= 9 * 4096:
        # Head 32 starts on logical phase zero. The four leading keys of each tile
        # share lane zero, so a rounding difference can grow across all nine visits.
        x[0, 2, 0, 0] = 1
        k[:, 384] = -2048
        k[: 9 * 4096, 384].view(9, 4096)[:, :4] = k.new_tensor(
            [
                [-1160, -1240, -1296, -1120],
                [-1072, -1080, -1104, -1040],
                [-1008, -992, -952, -916],
                [-872, -824, -800, -764],
                [-744, -704, -660, -612],
                [-572, -604, -548, -506],
                [-476, -428, -390, -360],
                [-314, -286, -264, -220],
                [-187, -143, -186, -2048],
            ]
        )
        k[1024:1027, 384] = k.new_tensor([-87, -138, -186])
        k[2048, 384] = 0


def layer_arms(stream, k8, pack):
    assert not pack or k8
    if k8:
        assert stream
        return "AKP" if pack else "AK"
    return "AH" if stream else "AF"


def layer(q, n, *, stream=False, k8=False, pack=False):
    arms = layer_arms(stream, k8, pack)
    assert not k8 or n % 2
    verify = functools.partial(check_ordered, k8=k8, pack=pack) if stream else check
    x = torch.randn((q, 13568), device="cuda", dtype=torch.bfloat16)[:, :12288].view(q, 4, 16, 192)
    assert native._use_global_prefill(SPEC, x, n, None)
    k, v = x.new_empty((n, 1280)).normal_().split((768, 512), -1)
    x[..., 0] = x[..., 127] = 256
    k[:, ::192] = 256
    k[:, 127::192] = -256
    x[0] = 0
    # Probe eight- versus sixteen-product MMA groups at every shape.
    x[1, 0, 0] = 1
    k[:16, :192] = 0
    k[:16, 0] = 2**32
    k[:16, 1] = -(2**32)
    i = torch.arange(16, device=k.device)
    k[i, i + 2] = 1
    if stream:
        # A rounds the probability of key 1 to a BF16 subnormal.
        x[2, 1, 0] = 0
        x[2, 1, 0, 0] = 1
        k[:, 192] = -1216
        k[0, 192] = 0
        probe_rounding(x, k)
    k[-1] = torch.nan
    stress = verify(x, k, v, stress=True) if stream else verify(x, k, v)
    assert torch.isfinite(stress[:-1]).all()
    del stress
    k.normal_()
    x.normal_()
    expected = verify(x, k, v)
    assert torch.isfinite(expected).all()

    def run(arm):
        assert len(arm) == 1 and arm in arms
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        if arm == "A":
            got = combine(op.normalize(op.project(x, k)), v)
        elif stream:
            got = ordered(x, k, v, k8=k8, pack=arm == "P")
        else:
            got = attend(x, k, v)
        stop.record()
        stop.synchronize()
        peak = torch.cuda.max_memory_allocated() - before
        exact(expected, got)
        return start.elapsed_time(stop), peak

    return run


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turn", metavar="MODEL_DIR", help="load #88 synthetic weights after the layer checks")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ordered", action="store_true", help="compare A to H, recomputing QK without a score matrix")
    mode.add_argument(
        "--k8",
        nargs="?",
        const="stats",
        choices=("stats", "pack"),
        help="compare A to K on odd widths, optionally add P packing Q before the output loop",
    )
    parser.add_argument(
        "--unpadded",
        type=int,
        choices=tuple(UNPADDED),
        metavar="END",
        help="compare eight scripted turns ending at 471624, 471916, 521596 or 522870 without prefix padding",
    )
    args = parser.parse_args()
    k8, pack = args.k8 is not None, args.k8 == "pack"
    stream = args.ordered or k8
    if args.unpadded and not stream:
        parser.error("--unpadded requires --ordered or --k8")
    totals = (args.unpadded,) if args.unpadded else tuple(PADDED)
    if not __debug__ or not torch.cuda.is_available() or torch.__version__ != "2.14.0+cu130":
        parser.error("requires B300, PyTorch 2.14.0+cu130 and enabled assertions")
    assert torch.cuda.get_device_capability() == (10, 3) and op.available(torch.device("cuda:0"))
    arms = layer_arms(stream, k8, pack)
    for seed in (831, 1729):
        torch.manual_seed(seed)
        for total in totals:
            for q, n in shapes(list(replay(total))[-8:]):
                if not k8 or n % 2:
                    measure(seed, total, (q, n), arms, layer(q, n, stream=stream, k8=k8, pack=pack))
        torch.cuda.empty_cache()
    if args.turn:
        for seed in (831, 1729):
            if stream:
                turns(seed, args.turn, ordered=ordered, totals=totals, k8=k8, pack=pack)
            else:
                turns(seed, args.turn, project_max=attend)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
