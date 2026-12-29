"""Offline grouped-MoE routing test. No checkpoint, Rust extension or cloud client.

PYTHONPATH=python python scripts/mimo_route_warmup_bench.py --baseline /path/to/old/mimo_grouped.py --graph
Use --dry-run for CPU-only source/oracle validation. JSONL times in ms.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from time import perf_counter as clock
from time import sleep

DEFAULT = (512, 293, 213, 48, 74, 235, 236, 249, 64, 72, 291, 305, 511, 2, 3, 512)


def emit(event, **kw):
    print(json.dumps(dict(event=event, **kw)), flush=True)


def fixture(q):
    # Eight distinct experts per row. Head skew exercises the half-reduction mask.
    rng = random.Random(q)
    return [sorted([i % 4] + rng.sample(range(4, 256), 7)) for i in range(q)]


def verify(rows, packed, block):
    order, experts, half = packed
    m = len(rows) * 8
    assert len(order) == block * len(experts) and len(half) == (256 if block == 64 else 257)
    assert len(experts) == (m + 256 * (block - 1)) // block
    positions = defaultdict(list)
    for i, e in enumerate(v for row in rows for v in row):
        positions[e].append(i)
    j = 0
    for e in range(256):
        xs = positions[e]
        n = len(xs)
        split = n <= 8 or n == 16 or 32 <= n <= 40 or 49 <= n <= 56 or n == 64
        expected = int(bool(n)) * (1 + int(split)) if block == 64 else int(split)
        assert half[e] == expected
        b = (n + block - 1) // block
        assert experts[j : j + b] == [e] * b
        lo = j * block
        assert sorted(order[lo : lo + n]) == xs
        j += b
        assert all(x == m for x in order[lo + n : j * block])
    assert all(x == 256 for x in experts[j:])
    if block == 32:
        assert half[256] == 0
    assert all(x == m for x in order[block * j :])


def run(args, label, src):
    import torch
    import triton

    if not __debug__ or torch.cuda.get_device_capability() != (10, 3) or torch.__version__ != "2.14.0+cu130":
        raise RuntimeError("Requires SM103")
    spec = importlib.util.spec_from_file_location("idle_grouped", src)
    g = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = g
    spec.loader.exec_module(g)
    block = 64 if hasattr(g, "_pack_scales") else 32
    device = torch.cuda.current_device()
    emit(
        "runtime",
        arm=label,
        src=hashlib.sha256(src.read_bytes()).hexdigest(),
        torch=torch.__version__,
        triton=triton.__version__,
        gpu=torch.cuda.get_device_name(),
    )

    def keys():
        return [len(fn.device_caches.get(device, ({},))[0]) for fn in (g._prefix, g._scatter)]

    def timed(fn):
        stream.synchronize()
        a.record()
        t = clock()
        result = fn()
        queued = clock()
        b.record()
        b.synchronize()
        end = clock()
        return result, ((end - t) * 1000, (queued - t) * 1000, a.elapsed_time(b))

    def check(rows, out):
        verify(rows, [v.tolist() for v in out], block)

    stream = torch.cuda.Stream()
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with torch.cuda.stream(stream), torch.inference_mode():
        # Initialize context, allocator, fills and events. Do not prime Triton.
        for _ in range(3):
            timed(lambda: torch.zeros(16384, device="cuda", dtype=torch.int32))
        if label == "B":
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated()
            _, start = timed(lambda: g.warm_routes(torch.device("cuda")))
            assert keys() == [1, 1]
            emit(
                "ready", arm=label, startup_ms=start[0], keys=keys(), peak=torch.cuda.max_memory_allocated() - allocated
            )
        for seq, q in enumerate(args.shapes):
            rows = fixture(q)
            x = torch.tensor(rows, device="cuda", dtype=torch.int64)

            def once():
                return g._align_prefill(x, block)

            if args.gap_ms:
                stream.synchronize()
                sleep(args.gap_ms / 1000)
            before = keys()
            out, first = timed(once)
            after = keys()
            check(rows, out)
            warm = []
            for _ in range(args.repeats):
                out, ts = timed(once)
                warm.append(ts)
            check(rows, out)
            assert keys() == after

            def chain():
                for _ in range(47):
                    y = once()
                return y

            trials = [timed(chain)[1] for _ in range(args.repeats)]
            eager = list(map(statistics.median, zip(*trials)))
            graph = None
            if args.graph:
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg, stream=stream):
                    static = chain()
                timed(cg.replay)
                check(rows, static)
                trials = [timed(cg.replay)[1] for _ in range(args.repeats)]
                graph = list(map(statistics.median, zip(*trials)))
                # Replaying another input must not expose stale alignment state.
                changed = list(reversed(rows))
                x.copy_(torch.tensor(changed, device="cuda", dtype=torch.int64))
                timed(cg.replay)
                check(changed, static)
                del static, cg
            emit(
                "shape",
                arm=label,
                seq=seq,
                q=q,
                prior_keys=before,
                keys=after,
                fields=["wall", "host_submit", "cuda_interval_including_idle"],
                first=first,
                warm_median=list(map(statistics.median, zip(*warm))),
                eager47_median=eager,
                graph47_median=graph,
            )
        before = keys()
        for q in range(2, 513):
            rows = fixture(q)
            x = torch.tensor(rows, device="cuda", dtype=torch.int64)
            check(rows, g._align_prefill(x, block))
        if label == "B":
            assert before == keys() == [1, 1]
        emit("verified", arm=label, before_sweep=before, all_q_keys=keys(), verified=511)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--gap-ms", type=float, default=0)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--shapes", type=int, nargs="+", default=DEFAULT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--child", choices=("A", "B"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not (0 <= args.gap_ms <= 5000 and args.repeats >= 1 and all(2 <= q <= 512 for q in args.shapes)):
        ap.error("invalid sweep")
    candidate = next(
        Path(d).resolve() / "trio_engine/kernels/mimo_grouped.py"
        for d in sys.path
        if (Path(d) / "trio_engine/kernels/mimo_grouped.py").is_file()
    )
    paths = {"A": args.baseline, "B": candidate}
    if args.child:
        return run(args, args.child, paths[args.child].resolve())
    for label, src in paths.items():
        if src is None:
            continue
        code = src.read_bytes()
        compile(code, str(src), "exec")
        emit("source", arm=label, src=hashlib.sha256(code).hexdigest(), shapes=args.shapes)
        if not args.dry_run:
            with tempfile.TemporaryDirectory() as cache:
                env = dict(os.environ, TRITON_CACHE_DIR=cache, PYTHONDONTWRITEBYTECODE="1")
                subprocess.run([sys.executable, __file__, *sys.argv[1:], "--child", label], env=env, check=True)
    if args.dry_run:
        emit("source_only", runtime_executed=False)


if __name__ == "__main__":
    main()
