"""Measure native MiMo prefill segments on synthetic, interleaved 48-layer pages.

Every layer sees fixed projection and expert inputs. No decoder state is recycled.
"""

import argparse
import json
import math
import statistics
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from mimo_global_bench import PAGE, STRIDE, load_baseline
from mimo_moe_bench import inputs, layer, load

from trio_engine.kernels import paged
from trio_engine.kernels.mimo_attention import attention, prepare_qkv
from trio_engine.kernels.mimo_moe import grouped

GLOBAL = (0, 5, 11, 17, 23, 29, 35, 41, 47)
GROUPS = [4 if i in GLOBAL else 8 for i in range(48)]


def original(qkv, cache, slots, cos, sin):
    # Operations between the local native QKV projection and paged attention.
    groups = cache.size(-1) // 320
    q, k, v = qkv.split((12288, groups * 192, groups * 128), -1)
    q, k = q.view(-1, 64, 192), k.view(-1, groups, 192)
    qr, kr = paged.rope(q[..., :64], k[..., :64], cos, sin)
    q[..., :64], k[..., :64] = qr, kr
    v.mul_(0.707)
    cache[slots.unbind(1)] = qkv[:, -groups * 320 :]
    return q


def sample(rows, length):
    chunks = math.ceil(length / PAGE)
    arena = torch.randn((chunks, 1, PAGE, STRIDE), device="cuda", dtype=torch.bfloat16)
    layers = arena.split([g * 320 for g in GROUPS], -1)
    table = torch.randperm(chunks, device="cuda", dtype=torch.int32)
    batch = SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, rows], device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor([length], device="cuda", dtype=torch.int32),
        block_tables=table[None],
        max_seqlen_q=rows,
    )
    positions = torch.arange(length - rows, length, device="cuda")
    page = table[positions // PAGE].long()
    slots = torch.stack((page, torch.zeros_like(page), positions % PAGE), 1)
    args = {}
    for g in (4, 8):
        spec = SimpleNamespace(heads=64, groups=g, window=128 if g == 8 else 0)
        src = torch.randn(rows, 12288 + g * 320, device="cuda", dtype=arena.dtype)
        theta = 10000 if g == 8 else 10000000
        angle = positions.float()[:, None] * (1.0 / (theta ** (torch.arange(32, device="cuda").float() / 32)))
        sink = torch.linspace(-12, 12, 64, device="cuda", dtype=arena.dtype) if g == 8 else None
        args[g] = src, torch.empty_like(src), (slots, angle.cos(), angle.sin()), (spec, batch, sink)
    return layers, args


def bench(ops, runs, reset=None, divide=1):
    ms = {name: [] for name in ops}
    for i in range(runs + 2):
        for name in ops if i % 2 == 0 else reversed(ops):
            if reset is not None:
                reset()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            ops[name]()
            b.record()
            b.synchronize()
            if i >= 2:
                ms[name].append(a.elapsed_time(b) / divide)
    return dict(median_ms={k: statistics.median(v) for k, v in ms.items()}, ms=ms)


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    return graph.replay


def profile(fn, reset=None):
    from torch.profiler import ProfilerActivity

    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - start
    if reset is not None:
        reset()
        torch.cuda.synchronize()
    with torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        fn()
        torch.cuda.synchronize()
    kernels = [
        (e.name[:80], e.device_time_total) for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    if not kernels:
        raise RuntimeError("No CUDA activities")
    return dict(peak_bytes=peak, kernels_us=kernels)


def check_swa(q, cache, attn, length):
    _, batch, sink = attn
    indices = torch.tensor([0, len(q) // 2, len(q) - 1], device="cuda")
    pos = length - len(q) + indices
    idx = pos[:, None] - torch.arange(128, device="cuda")
    page = batch.block_tables[0, idx.clamp_min(0) // PAGE]
    data = cache[page, 0, idx % PAGE].float()
    k, v = (x.view(3, 128, 8, -1) for x in data.split((1536, 1024), -1))
    logits = torch.einsum("tghd,tngd->tghn", q[indices].view(3, 8, 8, 192).float(), k) / math.sqrt(192)
    logits.masked_fill_(idx[:, None, None, :] < 0, -torch.inf)
    logits = torch.cat((logits, sink.float().view(1, 8, 8, 1).expand(3, -1, -1, -1)), dim=-1)
    ref = torch.einsum("tghn,tngd->tghd", logits.softmax(-1)[..., :128], v).view(3, 64, 128)
    return indices, ref


def individual(groups, length, cache, args, ops, runs, trace):
    src, qkv, params, attn = args
    slots = params[0].unbind(1)
    expected = original(qkv.copy_(src), cache, *params).clone()
    stored = cache[slots]
    q = prepare_qkv(qkv.copy_(src), cache, *params)
    if not torch.equal(q, expected) or not torch.equal(stored, cache[slots]):
        raise ValueError("query or KV cache changed")
    readers = {name: partial(read, q, cache, *attn) for name, (_, read, _) in ops.items()}
    if groups == 8:
        indices, ref = check_swa(q, cache, attn, length)
    else:
        from mimo_global_bench import reference

        indices = [0, len(q) // 2, len(q) - 1]
        ref = reference(q, cache, length, attn[1].block_tables, indices).view(3, 64, 128)
    errors = {}
    for name, read in readers.items():
        out = read()[indices].float().view_as(ref)
        err = ((out - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-8)).max().item()
        if not err < 0.02:
            raise ValueError(f"{name} relative head error {err}")
        errors[name] = err

    # Use separate copies per replayed operation. Reset all inputs outside
    # the timed region so repeated rotations and value scaling cannot accumulate.
    copies = 8
    block = src.expand(copies, -1, -1).clone()

    def stage(write):
        for row in block:
            write(row, cache, *params)

    writers = {name: capture(partial(stage, write)) for name, (write, _, _) in ops.items()}
    prep = bench(writers, runs, lambda: block.copy_(src), copies)
    reads = bench({k: capture(f) for k, f in readers.items()}, runs)
    result = dict(exact_q_and_kv=True, max_head_l2=errors, prepare=prep, attention=reads)
    if trace:
        profiles = {}
        for name, (write, _, _) in ops.items():
            qkv.copy_(src)
            staging = profile(partial(write, qkv, cache, *params), lambda: qkv.copy_(src))
            prepare_qkv(qkv.copy_(src), cache, *params)
            profiles[name] = dict(prepare=staging, attention=profile(readers[name]))
        result["profiles"] = profiles
    return result


def replay(layers, tensors, experts, write, read, moe):
    for i, (cache, g) in enumerate(zip(layers, GROUPS, strict=True)):
        src, qkv, params, attn = tensors[g]
        q = write(qkv.copy_(src), cache, *params)
        read(q, cache, *attn)
        if i:
            moe(*experts)


def measure(rows, length, seed, weights, ops, opt):
    layers, tensors = sample(rows, length)
    experts = inputs(rows, False, weights)
    result = dict(seed=seed, rows=rows, length=length, gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    for idx, g in enumerate([4, 8]):
        trace = opt.profile and seed == 831 and rows in (945, 1686)
        result[f"g{g}"] = individual(g, length, layers[idx], tensors[g], ops, opt.runs, trace)
    if not opt.components_only:
        # Use eager launches for the whole sequence, including identical QKV
        # restores on both paths. Individual graph timings are never summed.
        calls = {name: partial(replay, layers, tensors, experts, *fns) for name, fns in ops.items()}
        result["eager_48"] = bench(calls, opt.runs)
    print(json.dumps(result), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-attention", type=Path, required=True)
    parser.add_argument("--prior-moe", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=17)
    parser.add_argument("--components-only", action="store_true")
    parser.add_argument("--profile", action="store_true")
    opt = parser.parse_args()
    if opt.runs < 1:
        parser.error("runs must be positive")
    ops = dict(
        prior=(original, load_baseline(opt.prior_attention), load(opt.prior_moe)),
        native=(prepare_qkv, attention, grouped),
    )
    for seed in (831, 1729):
        torch.manual_seed(seed)
        weights = layer()
        for rows, length in [
            (945, 32499),
            (928, 163840),
            (1686, 133429),
            (2486, 171168),
            (947, 64760),
            (1061, 40715),
            (672, 4291),
        ]:
            measure(rows, length, seed, weights, ops, opt)
        del weights


if __name__ == "__main__":
    main()
