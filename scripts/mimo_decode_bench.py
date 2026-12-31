"""B300 single-stream native decode with seeded weights and shuffled synthetic KV.

Pass the directory with MiMo-V2.6-Flash-RL config.json. No checkpoint or media
are loaded. Inputs are teacher-forced visible DSL IDs, not model predictions.
"""

import argparse
import json
import random
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from trio_engine.arena import Run, weight_bytes
from trio_engine.batch import ArBatch
from trio_engine.models import mimo_native as tr

# C1 click and SF1 progress note followed by a click. No audio, images or prompts.
CLICK = [3397, 17, 15, 15, 11, 19, 17, 20, 198, 3678]
# fmt: off
NOTE = [
    5090, 3383, 16, 14, 14366, 21324, 38903, 253, 99469, 106237,
    36993, 103941, 81167, 5122, 115035, 220, 16, 20, 25, 18, 15,
    3837, 99718, 103268, 112818, 3837, 99278, 81705, 100370, 198,
    3397, 17, 15, 15, 11, 19, 18, 22, 198, 3678,
]
# fmt: on
CASES = [(6546, CLICK), (6659, NOTE), (32499, CLICK), (163840, CLICK)]


def create(path):
    torch.manual_seed(831)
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
    m.decoders = tr._decode_layers(m.c, dev, m.dtype, m.weights)
    assert len(m.decoders) == 47 and len(m.specs) == 48
    for name, t in m.weights.items():
        if "experts." in name:
            continue
        if "norm.weight" in name or name.endswith("_scale_inv"):
            t.fill_(1)
        else:
            t.normal_(std=1.0 if "embed_tokens" in name else 0.01)
    for _, projections in m.decoders.values():
        for w, scale in projections:
            w.random_(0, 256)
            scale.random_(118, 121)
    pages = max((n + len(tokens) + 31) // 32 for n, tokens in CASES) + 1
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


def assert_equal(x, y):
    assert torch.isfinite(x).all() and torch.equal(x.view(torch.uint8), y.view(torch.uint8))


def measure_pv(length, seed):
    from trio_engine.kernels import mimo_decode

    torch.manual_seed(seed)
    kv = torch.randn((length, 1280), device="cuda", dtype=torch.bfloat16)
    values = kv[:, 768:].view(length, 4, 128)
    weights = torch.randn((64, 1, length), device="cuda", dtype=torch.bfloat16)
    if seed == 831:
        weights = weights.softmax(-1, dtype=torch.float32).bfloat16()
    if seed == 1729 and length % 2:
        weights[..., ::17] = 0
        values[::71] = 256
        values[1::71] = -256
    elif seed == 1729:
        weights.abs_().mul_(2.0 / length)
        for i in (0, 16, 31, 64):
            values[i], values[127 + i] = 256, -256
            weights[..., i] = weights[..., 127 + i] = 1
    elif seed == 4321:
        values[::69], values[1::69] = 256, -256
        weights[..., ::69] = weights[..., 1::69] = 1

    def reference():
        return torch.einsum("hrtk,khd->thrd", weights.unflatten(0, (4, 16)), values).reshape(1, -1)

    # project() now delivers the final V layout, so its construction is outside PV timing.
    packed = values
    if length % 2 == 0:
        gap = length % 64
        packed = torch.cat((values[:gap], values.new_zeros(-length % 16, 4, 128), values[gap:]))

    def candidate():
        return (mimo_decode.odd_pv if length % 2 else mimo_decode.even_pv)(weights, packed)

    ref = reference()
    assert_equal(ref, candidate())
    times = [[], []]
    if seed == 831 and length in (
        32490,
        65534,
        65535,
        163834,
        163838,
        163841,
        471850,
        471854,
        471859,
        524282,
        524286,
        524287,
    ):
        for i in range(5):
            for arm in (1, 0) if i % 2 != length % 2 else (0, 1):
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                out = (reference, candidate)[arm]()
                end.record()
                end.synchronize()
                times[arm].append(round(start.elapsed_time(end), 4))
                assert_equal(ref, out)
    print(json.dumps(dict(n=length, seed=seed, errors=0, ms=times)), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument(
        "--pv-only", action="store_true", help="compare the one-token weighted values without a checkpoint"
    )
    args = parser.parse_args()
    from trio_engine.kernels import mimo_decode

    if args.pv_only:
        # Include a length outside each dispatch boundary to stress the kernel directly.
        # fmt: off
        lengths = (
            16385, 16387, 17505, 18967, 25231, 28933, *range(32489, 32500, 2), 32765, 32767,
            65533, 65535, 65537, 67001, 98303, 120009, 131071, 131073,
            *range(163841, 163848, 2), 205001, 262143, 262145, 368649, 413773,
            *range(471851, 471860, 2), *range(524279, 524290, 2),
        )
        # fmt: on
        for seed in (831, 1729, 4365):
            for length in lengths:
                measure_pv(length, seed)
        for seed in (831, 1729, 4321, 9703):
            for length in (
                *range(32490, 32500, 2),
                65534,
                65538,
                *range(163830, 163848, 2),
                *range(471850, 471860, 2),
                *range(524278, 524288, 2),
                *random.Random(seed).sample(range(65536, 524288, 2), 35),
            ):
                if length % 8:
                    measure_pv(length, seed)
        return
    m = create(args.path)
    decoders = m.decoders
    for i, decoder in decoders.items():
        x = torch.randn((1, 4096), device=m.device, dtype=m.dtype)
        params = (x, m.weights, f"model.layers.{i}.mlp.", m.c, m.table)
        assert_equal(tr._mlp(*params), tr._mlp(*params, decoder))
    print(json.dumps(dict(exact_layers=len(decoders))), flush=True)
    start = time.perf_counter()
    reserved = torch.cuda.memory_reserved()
    graphs = tr._capture_experts(decoders, m.weights, m.c, m.table)
    torch.cuda.synchronize()
    print(
        json.dumps(
            dict(
                graphs=len(graphs),
                setup_ms=(time.perf_counter() - start) * 1000,
                extra_reserved=torch.cuda.memory_reserved() - reserved,
            )
        ),
        flush=True,
    )
    gather, odd_pv, even_pv = mimo_decode.gather, mimo_decode.odd_pv, mimo_decode.even_pv
    for length, tokens in CASES:
        reqs = [request(m, length + i, tok) for i, tok in enumerate(tokens)]
        expected = []
        for req in reqs:
            batch = ArBatch.build([req], m.tpp, m.ppc, m.device)
            m.expert_graphs = {}
            m.decoders = {}
            ref = m.forward(batch)
            m.decoders = decoders
            m.expert_graphs = graphs
            assert_equal(ref, m.forward(batch))
            expected.append(ref.argmax().item())
        print(json.dumps(dict(length=length, exact_logits=len(reqs), vocab=ref.numel())), flush=True)
        # The middle arm isolates the KV gather on the identical expert path.
        variants = ["reference", "experts", "both", "graph"]
        if length >= 16385:
            variants.extend(("odd_pv", "both_pv"))
        for i in range(args.repeats):
            for name in variants if i % 2 == 0 else reversed(variants):
                m.expert_graphs = graphs if name in ("graph", "odd_pv", "both_pv") else {}
                m.decoders = {} if name == "reference" else decoders
                read = (lambda layer, address: layer[address]) if name == "experts" else gather
                with patch.multiple(
                    mimo_decode,
                    gather=read,
                    odd_pv=odd_pv if name in ("odd_pv", "both_pv") else None,
                    even_pv=even_pv if name == "both_pv" else None,
                ):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    times = []
                    for req, target in zip(reqs, expected, strict=True):
                        output = m.step([req])
                        assert output == [target]
                        now = time.perf_counter()
                        times.append(round(1000 * (now - start), 4))
                        start = now
                    print(json.dumps(dict(length=length, variant=name, repeat=i, ms=times)), flush=True)
    assert not {"sglang", "vllm"}.intersection(sys.modules)


if __name__ == "__main__":
    main()
