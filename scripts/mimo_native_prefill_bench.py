"""Replay a native MiMo preview and the next decode step on synthetic weights and shuffled KV pages."""

import argparse
import json
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from trio_engine.arena import Run, weight_bytes
from trio_engine.models import mimo_native as tr

ENDS = (32499, 163840)


def create(path, seed):
    torch.manual_seed(seed)
    m = tr.MiMo(path, dtype=torch.bfloat16, tokens_per_page=32)
    m.device = dev = torch.device("cuda")
    m.ppc = 1
    m.table = tr._table(dev)
    m.norm, m.rope = tr.select("rms_norm", dev), tr.select("rope", dev)
    shapes = {name: (shape, dtype) for name, shape, dtype in tr._weights(m.c, m.specs, m.dtype)}
    size = weight_bytes(list(shapes.values()))
    buf = torch.empty(size, dtype=torch.uint8, device=dev)
    run = Run(SimpleNamespace(base=0, chunk_bytes=size, buf=buf), 0, 1)
    m.weights = {key: run.tensor(*spec) for key, spec in shapes.items()}
    m.prefillers = tr._prefill_layers(m.c, dev, m.dtype, m.weights)
    assert len(m.prefillers) == 47 and len(m.specs) == 48
    for name, t in m.weights.items():
        if "experts." in name:
            continue
        if "norm.weight" in name or name.endswith("_scale_inv"):
            t.fill_(1)
        else:
            t.normal_(std=1.0 if "embed_tokens" in name else 0.01)
    for _, projections in m.prefillers.values():
        for w, scale in projections:
            w.random_(0, 256)
            scale.random_(118, 121)
    pages = max(ENDS) // 32 + 2
    kv = torch.empty((pages, 1, 32, m.width), device=dev, dtype=m.dtype).normal_(std=0.6)
    m.layers = kv.split([s.kv for s in m.specs], dim=-1)
    m.pages = torch.randperm(pages).tolist()
    torch.cuda.synchronize()
    assert not {"sglang", "vllm"}.intersection(sys.modules)
    print(
        json.dumps(
            dict(
                device=torch.cuda.get_device_name(),
                torch=torch.__version__,
                bytes=torch.cuda.memory_allocated(),
                model=type(m).__module__,
            )
        ),
        flush=True,
    )
    return m


def request(m, pos, token):
    return SimpleNamespace(
        tokens=[token],
        start=pos,
        pages=m.pages[: (pos + 32) // 32],
        base=0,
        session=1,
        sampling=dict(temperature=0.0, top_k=0, top_p=1.0, repetition_penalty=1.0),
        sample=True,
        forgot=(0, 0),
        embeds=[],
        context=[],
    )


def replay(m, end, layers):
    m.prefillers = layers
    logits = []
    original = tr.sample

    def capture(scores, sampling):
        logits.append(scores)
        return original(scores, sampling)

    times = []
    peak = []
    start = end - 672
    with patch.object(tr, "sample", capture):
        for n in (512, 160, 1):
            req = request(m, start, 3397)
            if n > 1:
                req.tokens = list(range(2048, 2048 + n))
                req.pages = m.pages[: (start + n + 31) // 32]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            m.step([req])
            torch.cuda.synchronize()
            times.append(round((time.perf_counter() - t) * 1000, 3))
            peak.append(torch.cuda.max_memory_allocated())
            start += n
    assert len(logits) == 3
    result = torch.stack(logits).flatten(1)
    assert torch.isfinite(result).all()
    return result, {"ms": times, "peak": peak, "greedy": result.argmax(1).tolist()}


def bench(m, seed, repeats, direct):
    from trio_engine.kernels.mimo_prefill import prefill

    packed = {i: (prefill, weights) for i, (_, weights) in m.prefillers.items()}
    variants = {"reference": {}, "packed": packed}
    if direct:
        from trio_engine.kernels.mimo_grouped import direct as grouped

        assert all(op is grouped for op, _ in m.prefillers.values()), "grouped prefill is unavailable"
        variants = {"packed": packed, "direct": m.prefillers}
    replay(m, 6546, m.prefillers if direct else packed)
    for end in ENDS:
        for i in range(repeats):
            results = {}
            for name in variants if i % 2 == 0 else reversed(variants):
                result, metrics = replay(m, end, variants[name])
                results[name] = result
                print(json.dumps(dict(seed=seed, end=end, repeat=i, variant=name, **metrics)), flush=True)
            a, b = results.values()
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            print(json.dumps(dict(exact_logits=a.numel())), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="directory containing the MiMo-V2.6-Flash-RL config.json")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--direct", action="store_true", help="compare grouped experts with the packed fallback")
    args = parser.parse_args()
    for seed in (831, 1729):
        model = create(args.path, seed)
        bench(model, seed, args.repeats, args.direct)
        del model
        torch.cuda.empty_cache()
    assert not {"sglang", "vllm"}.intersection(sys.modules)


if __name__ == "__main__":
    main()
