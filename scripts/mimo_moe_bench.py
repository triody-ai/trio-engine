"""Time one released-shape MiMo expert layer, from selected routes to mixed output."""

import argparse
import importlib.util
import json
import statistics
from pathlib import Path

import torch


def layer():
    # Each projection's scales immediately follow its packed weights. The final
    # experts start beyond a signed 32-bit offset in the same storage.
    size = 4096 * 2048
    arena = torch.randint(256, (256, 3, size // 2 + size // 32), device="cuda", dtype=torch.uint8)
    arena[:, :, size // 2 :].remainder_(4).add_(118)
    views = []
    for i in range(3):
        n, k = (4096, 2048) if i == 2 else (2048, 4096)
        data, scales = arena[:, i].split([size // 2, size // 32], dim=1)
        views.append((data.view(256, n, k // 2), scales.view(256, n, k // 32)))
    return views


def inputs(rows, skew, weights):
    x = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(256, 4096, device="cuda") / 64
    scores = (x.float() @ gate.T).sigmoid()
    corrected = scores.clone()
    if skew:
        corrected[:, -8:] += 0.4
    ids = corrected.topk(8, sorted=False).indices
    mix = scores.gather(1, ids)
    return x, ids, mix / mix.sum(-1, keepdim=True), weights


def load(path):
    spec = importlib.util.spec_from_file_location("trio_engine.kernels.baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.grouped


def profile(fn, args):
    from torch.profiler import ProfilerActivity

    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn(*args)
    scratch = torch.cuda.max_memory_allocated() - start - out.numel() * out.element_size()
    del out
    with torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        fn(*args)
        torch.cuda.synchronize()
    kernels = [
        (e.name[:80], e.device_time_total) for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    if not kernels:
        raise ValueError("missing GPU activities")
    return dict(scratch_bytes=scratch, kernels_us=kernels)


def compare(ops, args, runs):
    x, ids, mix, weights = args
    reference = next(iter(ops.values()))(*args).float()
    times, errors = {}, {}
    for name, fn in ops.items():
        actual = fn(*args)
        if actual.shape != x.shape or actual.dtype != x.dtype:
            raise ValueError(f"invalid output in {name}")
        delta = (actual.float() - reference).norm(dim=1) / reference.norm(dim=1).clamp_min(1e-8)
        errors[name] = delta.max().item()
        if not errors[name] < 0.02:
            raise ValueError(f"invalid result in {name}: {errors[name]}")
        times[name] = []
        fn(*args)
    for i in range(runs):
        for name in ops if i % 2 == 0 else reversed(ops):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = ops[name](*args)
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end))
            del result
    counts = torch.bincount(ids.flatten(), minlength=256)
    return dict(
        rows=len(x),
        pairs=ids.numel(),
        active_experts=counts.count_nonzero().item(),
        max_pairs_per_expert=counts.max().item(),
        max_row_l2=errors,
        failures=0,
        median_ms={k: statistics.median(v) for k, v in times.items()},
        ms=times,
    )


@torch.inference_mode()
def main():
    from trio_engine.kernels.mimo_moe import grouped

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="frozen mimo_moe.py")
    parser.add_argument("--runs", type=int, default=17)
    parser.add_argument("--profile", action="store_true")
    opts = parser.parse_args()
    if opts.runs < 1:
        parser.error("runs must be positive")
    ops = {"baseline": load(opts.baseline), "native": grouped}
    for seed in (831, 1729):
        torch.manual_seed(seed)
        weights = layer()
        for rows, skew in [(928, False), (928, True), (672, False), (1739, False), (2486, False), (4096, False)]:
            args = inputs(rows, skew, weights)
            result = compare(ops, args, opts.runs)
            result.update(seed=seed, skew=skew, gpu=torch.cuda.get_device_name(), torch=torch.__version__)
            if opts.profile and seed == 831 and rows == 928 and not skew:
                result["profiles"] = {k: profile(fn, args) for k, fn in ops.items()}
            print(json.dumps(result), flush=True)
            del args
        del weights


if __name__ == "__main__":
    main()
