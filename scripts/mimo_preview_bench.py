"""Compare three native MiMo prefill paths on a B300 with the checkpoint config in the current directory.

A uses two steps, B uses one with the old projection order, D opts into online attention.
The scheduler cap is 1024. Each preview has only 747 or 748 actual input positions.
Weights and cached context are synthetic. The token IDs stand in for the image embedding
positions in the live trace. Timings cover MiMo.step through first sample and exclude the
scheduler, image encoder, prefix fill and setup. Use harness_replay for checkpoint quality.
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from contextlib import ExitStack
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mimo_kv_bench as bench
import numpy as np
import torch

from trio_engine.batch import ArBatch
from trio_engine.kernels import mimo_global as op
from trio_engine.models import mimo_native as native

TIERS = [32768, 65536, 131072, 262144, 524288]


def emit(kind, **data):
    print(json.dumps(dict(kind=kind, **data), allow_nan=False, separators=(",", ":")), flush=True)


def plan(model, pages, state, tier, j):
    end = tier - 3156 + 758 * j
    start = end - 747 - int(j != 0)
    ids = list(range(1024, 1536)) + list(range(1024, 1024 + end - start - 512))
    a = bench.request(model, pages, state, start, ids[:512])
    a.sample = False
    b = bench.request(model, pages, state, start + 512, ids[512:])
    c = bench.request(model, pages, state, start, ids)
    return [a, b], [c]


def delta(a, b):
    x, y = a.astype(np.float64), b.astype(np.float64)
    d = np.abs(x - y)
    changed = int(np.count_nonzero(a.view("u4") != b.view("u4")))
    return {
        "top1": [int(a.argmax()), int(b.argmax())],
        "same_top1": bool(a.argmax() == b.argmax()),
        "finite": True,
        "logits": int(a.size),
        "exact": not changed,
        "changed": changed,
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "rmse": float(np.sqrt((d * d).mean())),
        "cos_err": float(1 - (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())),
    }


def route_stats(a, b):
    # One row per MoE layer in each traced step. The direct path sorts IDs before _align_prefill.
    x, y = np.concatenate(a, axis=1), b[0]
    assert x.shape == y.shape and x.shape[0] == 47 and x.shape[2] == 8
    assert (x >= 0).all() and (y >= 0).all() and (x < 256).all() and (y < 256).all()

    def counts(ids):
        return np.stack([np.bincount(layer.ravel(), minlength=256) for layer in ids])

    left, right, merged = map(counts, (a[0], a[1], b[0]))

    def occupancy(c):
        return (
            (c > 0).sum(1),
            ((c + 31) // 32).sum(1),
            (((c - 1) % 32 >= 16) & (c > 0)).sum(1) + np.maximum((c - 1) // 32, 0).sum(1),
        )

    matched = np.zeros(47, dtype=np.int64)
    for i in range(8):
        matched += (x[:, :, i : i + 1] == y).any(axis=2).sum(axis=1)
    shared = ((left > 0) & (right > 0)).sum(1)
    rows = np.stack((*occupancy(left), *occupancy(right), *occupancy(merged), shared, matched), axis=1)
    return {"per_layer": rows.tolist(), "sums": rows.sum(0).tolist(), "pairs_per_layer": x.shape[1] * 8}


class Trace:
    """Counterfactual attribution in a separate run. Inclusive stream spans may contain host gaps."""

    def __init__(self, model):
        self.m = model
        self.pool = [torch.cuda.Event(enable_timing=True) for _ in range(768)]
        for event in self.pool:
            event.record()
        torch.cuda.synchronize()

    def trace(self, stack):
        self.at = 0
        self.spans, self.routes, self.qks, self.batches, self.values = [], [], [], [], []

        def probe(obj, name, category, observe=None):
            original = getattr(obj, name)

            def wrap(*a, **kw):
                label = category(*a) if callable(category) else category
                before, after = self.pool[self.at : self.at + 2]
                self.at += 2
                idx = self.idx
                before.record()
                result = original(*a, **kw)
                after.record()
                if observe:
                    observe(a, result)
                self.spans.append((idx, label, before, after))
                return result

            stack.enter_context(patch.object(obj, name, wrap))

        from trio_engine.kernels import mimo_grouped as mg

        probe(self.m, "forward", "forward", lambda a, y: self.batches.append(a[0]))
        probe(self.m, "_attention", lambda x, slots, layer, spec, *a: "swa" if spec.window else "global")
        probe(native, "_mlp", "mlp")
        probe(mg, "_align_prefill", "route", lambda a, y: self.routes.append((self.idx, a[0])))
        probe(op, "project", "qk", lambda a, y: self.qks.append((self.idx, len(a[0]), len(a[1]), y.stride(1))))
        from trio_engine.kernels import mimo_online

        probe(
            mimo_online, "online", "online", lambda a, y: self.qks.append((self.idx, len(a[0]), len(a[1]), len(a[1])))
        )
        if os.getenv("TRIO_MIMO_ONLINE_PREFILL") in ("fold4", "fold4-b3"):
            from trio_engine.kernels import mimo_folded

            probe(mimo_folded, "folded", "folded")
            probe(torch.ops.aten._scaled_dot_product_cudnn_attention, "default", "history")
        probe(mimo_online, "sliding", "sliding")
        probe(native, "_read_prefill", "gather")
        probe(op, "normalize", "norm")
        probe(op, "combine", "pv")
        probe(native, "sample", "sample", lambda a, y: self.values.append(a[0]))

    def finish(self, steps, tokens):
        assert len(self.batches) == len(steps) and len(self.values) == 1
        values = self.values[0].flatten()
        assert values.dtype == torch.float32 and values.numel() == self.m.c["vocab_size"]
        assert torch.isfinite(values).all() and values.argmax().item() == tokens[-1]
        chunks, routes = [], []
        for idx, (step, batch) in enumerate(zip(steps, self.batches, strict=True)):
            q = len(step.tokens)
            k = step.start + q
            assert batch.positions.tolist() == list(range(step.start, k))
            assert batch.input_ids.tolist() == step.tokens and batch.seq_lens.tolist() == [k]
            assert batch.sampling.rows == ([0] if step.sample else [])
            spans = [(name, start.elapsed_time(end)) for i, name, start, end in self.spans if i == idx]
            ms = defaultdict(float)
            for name, t in spans:
                ms[name] += t
            counts = Counter(name for name, _ in spans)
            assert counts["mlp"] == 48 and counts["swa"] == 39 and counts["global"] == 9, counts
            assert counts["route"] == 47 and counts["sample"] == int(step.sample), counts
            projections = Counter((u, v, pitch) for i, u, v, pitch in self.qks if i == idx)
            fused = native._online_prefill()
            mode = os.getenv("TRIO_MIMO_ONLINE_PREFILL")
            folded = mode in ("fold4", "fold4-b3") and k - q > 65536
            blocks = (k - q - 1) // 65536 if folded else 0
            calls = blocks // 3 + blocks % 3 if mode == "fold4-b3" and q <= 768 else blocks
            assert counts["history"] == 9 * calls, counts
            assert counts["folded"] == (9 if folded else 0), counts
            assert counts["sliding"] == (39 if fused else 0), counts
            assert counts["gather"] == (9 if q > 512 else 0), counts
            assert counts["online"] == (9 if fused else 0), counts
            assert counts["qk"] == counts["norm"] == counts["pv"] == (0 if fused else 9 if q <= 512 else 18), counts
            assert counts["qk"] + counts["online"] == sum(projections.values()), counts
            assert sum(u * n for (u, v, pitch), n in projections.items()) == 9 * q, projections
            assert all(n == 9 and v <= k and 0 <= k - v < q and v <= pitch for (u, v, pitch), n in projections.items())
            assert any(v == k for u, v, pitch in projections)
            routes.append(torch.stack([ids for i, ids in self.routes if i == idx]).reshape(47, q, 8).cpu().numpy())
            chunks.append(
                {
                    "start": step.start,
                    "q": q,
                    "k": k,
                    "sample": step.sample,
                    "counts": dict(counts),
                    "qk_pitch_hits": [[*key, n] for key, n in projections.items()],
                    "inclusive_ms": {name: round(t, 5) for name, t in ms.items()},
                }
            )
        return chunks, routes, values.cpu().numpy()


def run_case(m, pages, state, tier, j, repeats, trace, mode):
    steps = plan(m, pages, state, tier, j)
    one = steps[1][0]
    slots = ArBatch.build([one], m.tpp, m.ppc, m.device).slots.unbind(1)
    rings = [m.local[divmod(i, m.local.shape[1])] for i in state]
    swa = [r.clone() for r in rings]
    written = [layer[slots] for layer in m.layers]

    def restore():
        for ring, old in zip(rings, swa, strict=True):
            ring.copy_(old)
        for layer, old in zip(m.layers, written, strict=True):
            layer[slots] = old

    def forward(b, monitor):
        restore()
        os.environ["TRIO_MIMO_ONLINE_PREFILL"] = mode if b == 2 else "0"
        work = steps[min(b, 1)]
        with ExitStack() as stack:
            if monitor:
                trace.trace(stack)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = perf_counter()
            tokens = []
            for i, req in enumerate(work):
                if monitor:
                    trace.idx = i
                tokens.append(m.step([req])[0])
            torch.cuda.synchronize()
            elapsed = (perf_counter() - t) * 1000
            assert tokens[:-1] == [None] * (len(work) - 1) and tokens[-1] is not None
            if monitor:
                return trace.finish(work, tokens)
            return round(elapsed, 5), tokens[-1], torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()

    # D is the mode selected at bind. Run it before the control can
    # initialize any shared projection or paged-reader specialization.
    for b in (2, 0, 1):
        elapsed, _, _, _ = forward(b, False)
        emit("warmup", tier=tier, j=j, arm="ABD"[b], step_ms=elapsed)

    def capture():
        return [t[slots].clone() for t in m.layers] + [r.clone() for r in rings]

    a = forward(0, True)
    baseline = capture()
    assert len(baseline) == 48

    def different():
        return [
            i
            for i, (base, test) in enumerate(zip(baseline, capture()))
            if not torch.equal(base.view(torch.int16), test.view(torch.int16))
        ]

    b = forward(1, True)
    kv_b = different()
    d = forward(2, True)
    kv_d = different()
    emit("kv", tier=tier, j=j, kv_b=kv_b, kv_d=kv_d, ab=delta(a[2], b[2]), ad=delta(a[2], d[2]))
    if kv_b or not delta(a[2], b[2])["exact"]:
        raise RuntimeError(f"paired preview drifted at {tier=} {j=}")
    quality = delta(a[2], d[2])
    top1 = [int(item[2].argmax()) for item in (a, b, d)]
    emit(
        "profile",
        tier=tier,
        j=j,
        a=a[0],
        b=b[0],
        d=d[0],
        delta=quality,
        ab=delta(a[2], b[2]),
        bd=delta(b[2], d[2]),
        routes=route_stats(a[1], b[1]),
        routes_d=route_stats(a[1], d[1]),
    )
    times, alloc, reserved = [[], [], []], [0] * 3, [0] * 3
    retries = [0] * 3
    for i in range(repeats):
        for variant in [(i + j + shift) % 3 for shift in (0, 1, 2)]:
            before = torch.cuda.memory_stats()["num_alloc_retries"]
            ms, token, peak, cache = forward(variant, False)
            retries[variant] += torch.cuda.memory_stats()["num_alloc_retries"] - before
            assert token == top1[variant], (variant, token, quality)
            times[variant].append(ms)
            alloc[variant] = max(peak, alloc[variant])
            reserved[variant] = max(cache, reserved[variant])
    restore()
    emit(
        "hot",
        tier=tier,
        j=j,
        samples=times,
        p50_ms=list(map(median, times)),
        peak=alloc,
        reserved=reserved,
        repeats=repeats,
        steps=[2 * repeats, repeats, repeats],
        retries=retries,
        errors=0,
    )
    return quality


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=831)
    plans = p.add_mutually_exclusive_group()
    plans.add_argument("--fold4", action="store_true", help="select folded long-history attention on arm D")
    plans.add_argument("--fold4-b3", action="store_true", help="batch three folded history blocks on arm D")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--tiers", type=int, nargs="+", choices=TIERS, default=TIERS)
    p.add_argument("--frames", type=int, nargs="+", choices=range(5))
    args = p.parse_args()
    from trio_engine.kernels import mimo_grouped as mg

    assert __debug__ and args.repeats > 0 and torch.__version__ == "2.14.0+cu130"
    assert torch.cuda.get_device_capability() == (10, 3) and op.available(torch.device("cuda:0"))
    assert not os.environ.get("TRIO_REFERENCE_KERNELS")
    t0 = perf_counter()
    torch.manual_seed(args.seed)
    m = native.MiMo(".", 1024, dtype=torch.bfloat16, tokens_per_page=4, compact_kv=True)
    assert len(m.specs) == 48 and m.cfg.max_position >= bench.CAPACITY
    mode = "fold4-b3" if args.fold4_b3 else "fold4" if args.fold4 else "1"
    os.environ["TRIO_MIMO_ONLINE_PREFILL"] = mode
    if mode != "1" and not (torch.backends.cudnn.enabled and torch.backends.cudnn.version() == 92400):
        p.error("folded attention needs cuDNN 9.24.0")
    grouped_ms = []
    original = mg.warm_direct

    def timed(*a, **kw):
        torch.cuda.synchronize()
        begin = perf_counter()
        original(*a, **kw)
        torch.cuda.synchronize()
        grouped_ms.append(1000 * (perf_counter() - begin))

    with patch.object(mg, "warm_direct", timed):
        pages, state = bench.allocate(m)
    assert len(grouped_ms) == 1
    assert len(m.prefillers) == len(m.decoders) == len(m.expert_graphs) == 47
    assert all(fn is mg.direct for fn, weights in m.prefillers.values())
    for i in state:
        m.local[divmod(i, m.local.shape[1])].normal_(std=0.6)
    trace = Trace(m)
    emit(
        "ready",
        seed=args.seed,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        bind_s=perf_counter() - t0,
        grouped_warm_ms=grouped_ms[0],
        fold4_requested=mode != "1",
        fold4_b3_requested=args.fold4_b3,
        layers=48,
        routes=47,
        global_layers=9,
        synthetic=True,
        packed=True,
        tpp=m.tpp,
        prefill_ids=sorted(m.prefillers),
        route_cols="left_active left_tiles left_wide right_active right_tiles right_wide merged_active merged_tiles merged_wide shared_active matching_pairs",
    )
    checks = []
    for tier in args.tiers:
        for j in args.frames or (range(5) if tier == 524288 else range(2)):
            checks.append(run_case(m, pages, state, tier, j, args.repeats, trace, mode))
    emit(
        "done",
        elapsed_s=perf_counter() - t0,
        cases=len(checks),
        paired_exact=len(checks),
        online_exact=sum(x["exact"] for x in checks),
        online_same_top1=sum(x["same_top1"] for x in checks),
        errors=0,
    )


if __name__ == "__main__":
    with patch.dict(os.environ):
        main()
