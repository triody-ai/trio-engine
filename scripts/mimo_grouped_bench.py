"""Alternate two native MiMo grouped operators with the same synthetic weights and route populations."""

import argparse
import importlib.util
import json
import statistics
from pathlib import Path

import torch


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    op = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(op)
    return op


def bank():
    # Physical strides match MiMo's expert-major arena (weight followed by scale).
    size = 4096 * 2048 // 2
    storage = torch.empty(256, 3, size + size // 16, device="cuda", dtype=torch.uint8)
    storage[:, :, :size].random_(0, 256)
    storage[:, :, size:].random_(118, 121)
    return [
        (storage[:, i, :size].view(256, n, -1), storage[:, i, size:].view(256, n, -1))
        for i, n in enumerate((2048, 2048, 4096))
    ]


def routes(rows, counts):
    if counts is None:
        return torch.rand(rows, 256, device="cuda").topk(8).indices
    assert len(counts) == 256 and sum(counts) == rows * 8 and max(counts) <= rows
    # Place each expert on consecutive, distinct rows around a ring.
    perm = torch.randperm(256)
    ids = perm.repeat_interleave(torch.tensor(counts)[perm]).view(8, rows).T
    return ids[torch.randperm(rows)].contiguous().cuda()


def inputs(rows, counts):
    ids = routes(rows, counts)
    x = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16)
    mix = torch.rand(rows, 8, device="cuda")
    return x, ids, mix / mix.sum(1, keepdim=True)


def run(op, cases, weights):
    return [op.direct(*args, weights) for args in cases]


def measure(ops, cases, weights, repeats):
    times = {name: [] for name in ops}
    peaks = {}
    target = None
    for name, op in ops.items():
        outputs = run(op, cases, weights)
        for i, y in enumerate(outputs):
            assert torch.isfinite(y).all()
            if target is not None:
                assert torch.equal(target[i].view(torch.uint8), y.view(torch.uint8)), (name, i)
        if target is None:
            target = outputs
    for _ in range(3):
        for op in ops.values():
            run(op, cases, weights)
    torch.cuda.synchronize()
    for step in range(repeats):
        for name in ops if step % 2 == 0 else reversed(ops):
            torch.cuda.reset_peak_memory_stats()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            outputs = run(ops[name], cases, weights)
            end.record()
            end.synchronize()
            times[name].append(round(1000 * start.elapsed_time(end) / len(cases), 3))
            peaks[name] = torch.cuda.max_memory_allocated()
            for i, y in enumerate(outputs):
                assert torch.equal(target[i].view(torch.uint8), y.view(torch.uint8)), (name, step, i)
    return dict(samples_us=times, peak_bytes=peaks, exact=len(cases) * len(ops) * repeats)


def profile(op, cases, weights):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        run(op, cases, weights)
        torch.cuda.synchronize()
    kernels = [
        e.device_time_total
        for e in sorted(prof.events(), key=lambda e: e.time_range.start)
        if e.name in ("_project", "_project_wide") and e.device_type == torch.autograd.DeviceType.CUDA
    ]
    assert len(kernels) == 3 * len(cases), len(kernels)
    return [round(statistics.mean(kernels[i::3]), 3) for i in range(3)]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--routes", type=Path, help="JSON triples of layer, Q and counts for each of 256 experts")
    parser.add_argument("--repeats", type=int, default=17)
    args = parser.parse_args()
    ops = {"base": module(args.baseline), "candidate": module(args.candidate)}
    assert all(op.supported(torch.device("cuda")) for op in ops.values())
    torch.set_num_threads(1)
    cases = json.loads(args.routes.read_text()) if args.routes else [(0, q, None) for q in (160, 512, 1024)]
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__)), flush=True)
    for seed in (831, 1729):
        torch.manual_seed(seed)
        weights = bank()
        for q in sorted({x[1] for x in cases}):
            rows = [inputs(q, counts) for _, n, counts in cases if n == q]
            stats = measure(ops, rows, weights, args.repeats)
            times = {name: [] for name in ops}
            for step in range(3):
                for name in ops if step % 2 == 0 else reversed(ops):
                    times[name].append(profile(ops[name], rows, weights))
            active = sum(ids.unique().numel() for _, ids, _ in rows)
            print(
                json.dumps(dict(seed=seed, q=q, layers=len(rows), active=active, project_us=times, **stats)), flush=True
            )


if __name__ == "__main__":
    main()
