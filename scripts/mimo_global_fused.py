"""Screen exact odd-width probabilities in PV, then optionally run paired native sessions."""

import argparse
import functools
import gc
from unittest.mock import patch

import torch
from mimo_global_growth import measure, replay, session
from mimo_global_live_bench import SPEC
from mimo_global_tail_bench import combine, exact

from trio_engine.kernels import mimo_global as op
from trio_engine.models import mimo_native as native


def source():
    # Retain the exact causal writes, row maximum and 1,024-lane sum from #90.
    signature = "void normalize(B *base, int k, int q, int pitch)"
    stop = "    if (offset && t >= offset) p[t] = narrow("
    assert op._SOURCE.count(signature) == op._SOURCE.count(stop) == 1
    prefix = op._SOURCE.split(stop)[0].replace(signature, signature[:-1] + ", float *stats)")
    return (
        prefix
        + """    if (t == 0) {
        stats[2*blockIdx.x] = m;
        stats[2*blockIdx.x+1] = sum;
    }
}
"""
    )


@functools.cache
def compile_stats(device, src=None):
    from cuda.bindings import nvrtc
    from torch.cuda._utils import _cuda_load_module

    def checked(status, value=None):
        if status != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"MiMo stats compilation failed with {status}")
        return value

    with torch.cuda.device(device):
        prog = checked(*nvrtc.nvrtcCreateProgram((src or source()).encode(), b"stats.cu", 0, [], []))
        try:
            checked(*nvrtc.nvrtcCompileProgram(prog, 1, [b"--gpu-architecture=sm_103"]))
            binary = bytes(checked(*nvrtc.nvrtcGetCUBINSize(prog)))
            checked(*nvrtc.nvrtcGetCUBIN(prog, binary))
        finally:
            checked(*nvrtc.nvrtcDestroyProgram(prog))
        return _cuda_load_module(binary, ["normalize"])["normalize"]


def apply(scores, v, check=None):
    from mimo_global_fused_pv import consume

    h, q, k = scores.shape
    pitch = k + (-k % 8)
    assert h == 64 and q in (160, 512) and 32000 <= k <= 524288 and k % 2
    assert scores.stride() == (q * pitch, pitch, 1) and scores.data_ptr() % 8 == 0
    assert scores.dtype == v.dtype == torch.bfloat16 and scores.device == v.device
    stats = scores.new_empty(h * q, 2, dtype=torch.float32)
    kernel = compile_stats(scores.device)
    kernel(grid=(h * q, 1, 1), block=(256, 1, 1), args=[scores, k, q, pitch, stats])
    return consume(scores, v, stats, check)


def fused(x, k, v):
    return apply(op.project(x, k), v)


def check(scores, v, stress):
    if stress:
        # These probabilities are smaller than the minimum normal BF16.
        scores[:, 0, :] = -1216
        scores[:, 0, 0] = 0
        scores[:, 1, :] = 0
        scores[0, 2, 0] = torch.inf
        scores[0, 3, 0] = torch.nan
        scores[:, :-1, -1] = torch.nan
    # Allocate the full final pitch too. Vector reads may touch right padding.
    h, q, k = scores.shape
    target = scores.new_empty((h, q, scores.stride(1)))[..., :k]
    weights = op.normalize(target.copy_(scores))
    assert weights is not None
    expected = combine(weights, v)
    trace = scores.new_empty((h, q, scores.stride(1)))[..., :k]
    trace.fill_(torch.finfo(trace.dtype).max)
    exact(expected, apply(scores, v, trace))
    exact(weights, trace)
    if stress:
        assert trace[0, 0, 1].view(torch.int16).item() == 66
    else:
        assert torch.isfinite(expected).all()
    del trace, weights, target
    # Triton specializes the timed kernel separately when CHECK is None.
    if stress:
        scores[:, :-1, -1] = torch.nan
    exact(expected, apply(scores, v))
    return expected


def layer(q, n):
    x = torch.randn((q, 13568), device="cuda", dtype=torch.bfloat16)[:, :12288].view(q, 4, 16, 192)
    assert native._use_global_prefill(SPEC, x, n, None)
    k, v = x.new_empty((n, 1280)).normal_().split((768, 512), -1)
    check(op.project(x, k), v, True)
    expected = check(op.project(x, k), v, False)

    def run(arm):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        raw = op.project(x, k)
        got = apply(raw, v) if arm == "E" else combine(op.normalize(raw), v)
        stop.record()
        stop.synchronize()
        peak = torch.cuda.max_memory_allocated() - before
        exact(expected, got)
        return start.elapsed_time(stop), peak

    return run


def shapes(rows):
    for row in rows:
        for j in reversed(range(row.full)):
            k = row.k - row.q - j * 512
            if k % 2:
                yield 512, k


def turns(seed, path, *, project_max=None):
    import mimo_kv_bench as bench

    from trio_engine.kernels import mimo_odd_pv

    torch.manual_seed(seed)
    model = native.MiMo(path, dtype=torch.bfloat16, tokens_per_page=4, compact_kv=True)
    assert len(model.specs) == 48 and model.cfg.max_position >= bench.CAPACITY
    pages, state = bench.allocate(model)
    for total in (471859, 524288):
        rows = list(replay(total))[-8:]
        run = session(bench, model, pages, state, rows, fused=project_max or fused)
        widths = [k for _, k in shapes(rows) for _ in range(9)]
        original = mimo_odd_pv.odd_pv

        def checked(arm):
            # op.combine can silently fall back to einsum. Require the intended A.
            calls = []

            def record(weights, v):
                calls.append(len(v))
                return original(weights, v)

            with patch.object(mimo_odd_pv, "odd_pv", record):
                result = run(arm)
            assert calls == ([] if arm == "E" else widths)
            return result

        measure(seed, total, "session", "AF" if project_max else "AE", checked)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turn", metavar="MODEL_DIR", help="load #88 synthetic weights after the layer checks")
    args = parser.parse_args()
    if not __debug__ or not torch.cuda.is_available() or torch.__version__ != "2.14.0+cu130":
        parser.error("requires B300, PyTorch 2.14.0+cu130 and enabled assertions")
    assert torch.cuda.get_device_capability() == (10, 3) and op.available(torch.device("cuda:0"))
    for seed in (831, 1729):
        torch.manual_seed(seed)
        for total in (471859, 524288):
            for q, n in shapes(list(replay(total))[-8:]):
                measure(seed, total, (q, n), "AE", layer(q, n))
        for n in (32489, 471849):
            measure(seed, n + 10, (160, n), "AE", layer(160, n))
        torch.cuda.empty_cache()
    if args.turn:
        for seed in (831, 1729):
            turns(seed, args.turn)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
