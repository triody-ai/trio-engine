"""Compare native MiMo global attention with aligned tail chunks on B300."""

import argparse
import gc
import json
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from trio_engine.kernels import mimo_global as op
from trio_engine.kernels.mimo_global import combine as normal_combine
from trio_engine.kernels.mimo_global import project as normal_project
from trio_engine.models import mimo_native as native

# (tail queries, visible keys, preceding 512-position chunks). Keep seed 831 in run order.
CASES = (
    (295, 519157, 0),
    (510, 518974, 9),
    (303, 519460, 0),
    (161, 471849, 1),
    (162, 524278, 1),
    (292, 518862, 0),
    (306, 519766, 0),
    (214, 520492, 1),
    (360, 522990, 1),
)


# One 747-position live preview, with a pending output on all but the first turn.
PREVIEWS = ((235, 521132, 1), (236, 521890, 1), (236, 522648, 1), (236, 523406, 1), (236, 524164, 1))


def projection(x, k, trial):
    if len(x) in (235, 236, 512):
        # Compare the actual dispatch to the previous production gate.
        return normal_project(x, k) if trial else op._project(x, k, align=len(x) == 512)
    return op._project(x, k, align=trial)


def combine(weights, v):
    if len(v) % 2:
        from trio_engine.kernels.mimo_odd_pv import odd_pv

        assert v.stride() == (1280, 1)
        return odd_pv(weights, v).permute(2, 0, 1, 3).reshape(weights.shape[1], -1)
    return normal_combine(weights, v)


def exact(a, b):
    assert a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def check(x, k, v):
    ref = projection(x, k, False)
    trial = projection(x, k, True)
    n, pitch = len(k), trial.stride(1)
    if len(x) == 512 or n % 8 == 0:
        assert ref.stride(1) == pitch == n + (-n % 16 if n % 8 else 0)
        exact(ref, trial)
        expected = op.combine(op.normalize(ref), v)
        exact(expected, op.combine(op.normalize(trial), v))
        return expected
    assert ref.stride(1) == n < pitch
    lead = pitch - n if n % 2 == 0 else 0
    padded = trial.as_strided((64, len(x), pitch), trial.stride())
    exact(ref, padded[..., lead : lead + n])
    a, b = op.normalize(ref), op.normalize(trial)
    assert a is not None and b is not None
    front = n % 64
    exact(a[..., :front], b[..., :front])
    assert not b[..., front : front + lead].count_nonzero().item()
    exact(a[..., front:], b[..., front + lead :])
    expected = op.combine(a, v)
    exact(expected, combine(b, v))
    return expected


def layer(q, n, *, strided=False):
    # Repeat the original contiguous sweep, then preserve the QKV split stride.
    width = 12288 + (1280 if strided else 0)
    x = torch.randn((q, width), device="cuda", dtype=torch.bfloat16)[:, :12288].view(q, 4, 16, 192)
    k, v = x.new_empty((n, 1280)).normal_().split((768, 512), -1)
    spec = SimpleNamespace(dim=192, groups=4, heads=64, value_dim=128, window=0)
    assert native._use_global_prefill(spec, x, n, None)
    x[: q // 2] = 0
    x[q // 2 :] *= 80
    for i in (0, 16, 31, 64, 130, n // 2, n - 800):
        v[i] = 256
        v[i + 127] = -256
    check(x, k, v)
    x.normal_()
    v.normal_()
    expected = check(x, k, v)

    def run(trial):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        scores = projection(x, k, trial)
        y = (combine if trial else op.combine)(op.normalize(scores), v)
        end.record()
        end.synchronize()
        peak = torch.cuda.max_memory_allocated() - before
        exact(y, expected)
        return start.elapsed_time(end), peak

    return run


def requests(bench, model, pages, state, q, n, full):
    start = n - q - full * 512
    parts = [list(range(1024, 1536))] * full + [list(range(1024, 1024 + q))]
    parts.extend([tok] for tok in bench.CLICK[: 10 if q in (235, 236) else 9])
    for i, ids in enumerate(parts):
        req = bench.request(model, pages, state, start, ids)
        req.sample = i >= full
        yield req
        start += len(ids)


def turns(path, cases=CASES):
    import mimo_kv_bench as bench  # Compact KV allocation from #88.

    m = native.MiMo(path, dtype=torch.bfloat16, tokens_per_page=4, compact_kv=True)
    assert len(m.specs) == 48 and m.cfg.max_position >= bench.CAPACITY
    pages, state = bench.allocate(m)
    if cases is PREVIEWS:
        from trio_engine.kernels import mimo_grouped

        assert len(m.prefillers) == len(m.decoders) == len(m.expert_graphs) == 47
        assert all(fn is mimo_grouped.direct for fn, _ in m.prefillers.values())
    rings = [m.local[divmod(i, m.local.shape[1])] for i in state]
    saved = [r.normal_(std=0.6).clone() for r in rings]
    for q, n, full in cases:
        steps = list(requests(bench, m, pages, state, q, n, full))
        yield turn(m, steps, rings, saved, q, n)


def turn(model, steps, rings, saved, q, n):
    project, sample = op.project, native.sample
    expected = None

    def run(trial):
        nonlocal expected
        logits = []
        hits = 0

        def project_tail(x, k):
            if (len(x), len(k)) == (q, n):
                return projection(x, k, trial)
            return project(x, k)

        def combine_tail(weights, v):
            nonlocal hits
            if (weights.shape[1], len(v)) == (q, n):
                hits += 1
                assert (weights.stride(1) > n) == (trial and n % 8 != 0)
                if trial:
                    return combine(weights, v)
            return normal_combine(weights, v)

        def capture(x, sampling):
            logits.append(x)
            return sample(x, sampling)

        for ring, initial in zip(rings, saved, strict=True):
            ring.copy_(initial)
        with (
            patch.object(op, "project", project_tail),
            patch.object(op, "combine", combine_tail),
            patch.object(native, "sample", capture),
        ):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin, split, sampled = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            begin.record()
            start = time.perf_counter()
            tokens = []
            for step in steps:
                tokens.append(model.step([step])[0])
                if len(tokens) == 1:
                    split.record()
                if len(tokens) == 2:
                    first = time.perf_counter()
                    sampled.record()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            peak = torch.cuda.max_memory_allocated()
        assert hits == 9 and len(logits) == (11 if q in (235, 236) else 10)
        values = torch.stack(logits).flatten(1)
        assert torch.isfinite(values).all() and values.argmax(-1).tolist() == tokens[-len(logits) :]
        if expected is None:
            assert not trial
            expected = values
        exact(expected, values)
        if q in (235, 236):
            assert not steps[0].sample and steps[1].sample and tokens[1] is not None
            return elapsed, peak, begin.elapsed_time(split), split.elapsed_time(sampled), (first - start) * 1000
        return elapsed, peak

    return run


def measure(run, seed, q, k, mode):
    run(False)
    run(True)
    samples, peaks = [[], []], [0, 0]
    chunks, tails, prefill = [[], []], [[], []], [[], []]
    for i in range(5):
        for trial in (True, False) if i % 2 else (False, True):
            ms, peak, *phases = run(trial)
            if phases:
                chunks[trial].append(phases[0])
                tails[trial].append(phases[1])
                prefill[trial].append(phases[2])
            samples[trial].append(ms)
            peaks[trial] = max(peaks[trial], peak)
    timing = {}
    if prefill[0]:
        timing = dict(
            cuda_first_ms=chunks,
            cuda_tail_ms=tails,
            prefill_ms=prefill,
            prefill_medians=list(map(statistics.median, prefill)),
            full_logits=11,
            layers=48,
            tail_hits=9,
        )
    print(
        json.dumps(
            dict(
                mode=mode,
                seed=seed,
                q=q,
                k=k,
                samples=samples,
                peaks=peaks,
                medians=list(map(statistics.median, samples)),
                exact=True,
                **timing,
            )
        ),
        flush=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turn", metavar="MODEL_DIR", help="run synthetic native turns with compact KV from #88")
    parser.add_argument("--preview", action="store_true", help="test live preview tails and unchanged controls")
    args = parser.parse_args()
    cases = PREVIEWS if args.preview else CASES
    if (
        not __debug__
        or not torch.cuda.is_available()
        or torch.__version__ != "2.14.0+cu130"
        or torch.cuda.get_device_capability() != (10, 3)
    ):
        parser.error("requires SM103, PyTorch 2.14.0+cu130 and enabled assertions")
    if args.turn:
        from importlib.util import find_spec

        if find_spec("mimo_kv_bench") is None:
            parser.error("--turn requires the compact KV integration and allocation helper from #88")
    assert op.available(torch.device("cuda:0"))
    for seed in (831, 1729):
        if args.turn:
            torch.manual_seed(seed)
            for (q, k, _), run in zip(cases, turns(args.turn, cases), strict=True):
                measure(run, seed, q, k, "turn")
                del run
        else:
            for strided in (True,) if args.preview else (False, True):
                torch.manual_seed(seed)
                for q, k, _ in cases + (((512, 521654, 0), (237, 521892, 1), (234, 521890, 1)) if args.preview else ()):
                    measure(layer(q, k, strided=strided), seed, q, k, "qkv" if strided else "layer")
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
