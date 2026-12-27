"""Replay three native MiMo revisions on identical synthetic inputs.
The frozen operator files are exported by the commands in direct.md.
"""

import json
from functools import partial
from pathlib import Path

import torch
from mimo_moe_bench import compare, inputs, layer, load, profile
from mimo_prefill_bench import bench, load_baseline, original, replay, sample
from mimo_prefill_bench import profile as sequence_profile

from trio_engine.kernels.mimo_attention import attention, prepare_qkv
from trio_engine.kernels.mimo_moe import grouped


def capture_check(args, fn, prior):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = fn(*args)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(y, prior(*args))


@torch.inference_mode()
def main():
    ops = dict(previous=load(Path("baseline.py")), candidate=grouped, original=load(Path("old_moe.py")))
    frozen = (original, load_baseline(Path("old_att.py")), ops["original"])
    for seed in (831, 1729):
        torch.manual_seed(seed)
        weights = layer()
        for q, skew in [
            (928, False),
            (928, True),
            (672, False),
            (1739, False),
            (2486, False),
            (4096, False),
            (945, False),
            (945, True),
            (1686, False),
            (1888, False),
            (1920, False),
            (1984, False),
            (2048, False),
            (2049, False),
            (2486, True),
            (1061, False),
            (671, False),
            (4097, False),
        ]:
            args = inputs(q, skew, weights)
            result = compare(ops, args, 17)
            assert result["max_row_l2"]["candidate"] == 0
            result.update(seed=seed, skew=skew, gpu=torch.cuda.get_device_name(), torch=torch.__version__)
            if seed == 831 and q in (945, 2486) and not skew:
                result["profiles"] = {name: profile(fn, args) for name, fn in ops.items()}
                capture_check(args, grouped, ops["previous"])
                result["captured_equal"] = True
            print(json.dumps(result), flush=True)
            del args
        del weights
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
            layers, tensors = sample(rows, length)
            experts = inputs(rows, False, weights)
            calls = {
                name: partial(replay, layers, tensors, experts, prepare_qkv, attention, fn)
                for name, fn in ops.items()
                if name != "original"
            }
            calls["original"] = partial(replay, layers, tensors, experts, *frozen)
            result = bench(calls, 17)
            if seed == 831 and rows in (945, 2486):
                trace = sequence_profile(calls["candidate"])
                costs = {}
                for name, us in trace["kernels_us"]:
                    item = costs.setdefault(name, [0, 0])
                    item[0] += 1
                    item[1] += us
                result.update(kernels_us=costs, peak_bytes=trace["peak_bytes"])
            print(json.dumps(dict(seed=seed, rows=rows, length=length, **result)), flush=True)
            del layers, tensors, experts, calls
        del weights


if __name__ == "__main__":
    main()
