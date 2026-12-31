"""Single-stream MiMo-V2.6 Flash routed-layer gate, one token across 47 layers."""

import json
import statistics

import torch
from torch.nn import functional as F


def reference(x, gate, bias):
    scores = F.linear(x.float(), gate).sigmoid()
    ids = (scores + bias).topk(8, sorted=False).indices
    mix = scores.gather(1, ids)
    return ids, mix / (mix.sum(-1, keepdim=True) + 1e-20)


def capture(fn, layers):
    def run():
        return [fn(*args) for args in layers]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    return graph, outputs


def measure(graph):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(20):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 20


@torch.inference_mode()
def main():
    torch.manual_seed(831)
    layers = [
        (
            torch.randn(1, 4096, device="cuda", dtype=torch.bfloat16),
            torch.randn(256, 4096, device="cuda") / 64,
            torch.randn(256, device="cuda") / 32,
        )
        for _ in range(47)
    ]
    graphs = {"torch": capture(reference, layers)}
    for graph, outputs in graphs.values():
        graph.replay()
        for layer, (ids, mix) in zip(layers, outputs, strict=True):
            expected_ids, expected_mix = reference(*layer)
            torch.testing.assert_close(ids, expected_ids, atol=0, rtol=0)
            torch.testing.assert_close(mix, expected_mix, atol=0, rtol=0)
    samples = {key: [] for key in graphs}
    for i in range(10):
        for key in reversed(graphs) if i % 2 else graphs:
            samples[key].append(measure(graphs[key][0]))
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "ms": samples,
                "median_ms": {key: statistics.median(values) for key, values in samples.items()},
            }
        )
    )


if __name__ == "__main__":
    main()
