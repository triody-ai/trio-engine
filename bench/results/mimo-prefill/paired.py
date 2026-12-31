"""Check whole-output equality and time the native global operator or selected chain."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from mimo_global_bench import compare, load_baseline, profile_cuda
from mimo_global_bench import inputs as attention_inputs
from mimo_moe_bench import load
from mimo_prefill_bench import bench, inputs, layer, profile, replay, sample

from trio_engine.kernels.mimo_attention import attention, prepare_qkv
from trio_engine.kernels.mimo_moe import grouped


@torch.inference_mode()
def operator():
    ops = {"prior": load_baseline(Path("original.py")), "candidate": attention}
    for seed in (831, 1729):
        for q, length in [
            (928, 163840),
            (945, 32499),
            (947, 64760),
            (1061, 40715),
            (1686, 133429),
            (2486, 171168),
            (672, 4291),
            (1025, 32768),
            (4096, 65535),
            (256, 16385),
            (255, 65535),
        ]:
            args = attention_inputs(length, q, seed)
            diff = ops["prior"](*args).view(torch.int16) != attention(*args).view(torch.int16)
            res = compare(ops, args, length, 17)
            res.update(seed=seed, different_bits=int(diff.sum()))
            if seed == 831 and q in (928, 945, 2486):
                res["profile"] = {k: profile_cuda(f, args) for k, f in ops.items()}
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        y = attention(*args)
                    graph.replay()
                torch.cuda.current_stream().wait_stream(stream)
                assert torch.equal(y, attention(*args))
                res["captured_equal"] = True
                del y, graph
            print(json.dumps(res), flush=True)
            del args, diff


@torch.inference_mode()
def chain(moe_baseline):
    prior = load(moe_baseline) if moe_baseline else grouped
    ops = {"previous": (load_baseline(Path("original.py")), prior), "candidate": (attention, grouped)}
    for seed in (831, 1729):
        torch.manual_seed(seed)
        weights = layer()
        for q, length in [
            (945, 32499),
            (928, 163840),
            (1686, 133429),
            (2486, 171168),
            (947, 64760),
            (1061, 40715),
            (672, 4291),
        ]:
            layers, tensors = sample(q, length)
            experts = inputs(q, False, weights)
            calls = {
                name: partial(replay, layers, tensors, experts, prepare_qkv, *kernels) for name, kernels in ops.items()
            }
            result = bench(calls, 17)
            if seed == 831 and q in (945, 928, 2486):
                for key in ops:
                    trace = profile(calls[key])
                    total = {}
                    for name, us in trace["kernels_us"]:
                        pair = total.setdefault(name, [0, 0])
                        pair[0] += 1
                        pair[1] += us
                    result[key] = dict(peak=trace["peak_bytes"], kernels_us=total)
            print(json.dumps(dict(seed=seed, rows=q, length=length, **result)), flush=True)
            del layers, tensors, experts, calls
        del weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", action="store_true")
    parser.add_argument("--moe-baseline", type=Path, help="also compare grouped experts in chain mode")
    options = parser.parse_args()
    if options.chain:
        chain(options.moe_baseline)
    else:
        operator()
