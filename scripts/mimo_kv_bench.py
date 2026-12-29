"""Native 48-layer MiMo 512K allocation, append and decode with synthetic weights and history."""

import argparse
import json
import math
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from trio_engine.arena import Arena, Run, weight_bytes
from trio_engine.batch import ArBatch
from trio_engine.models import mimo_native as tr
from trio_engine.stepper import Binding

CAPACITY = 524288
CHUNK = 2 << 20
CLICK = [3397, 17, 15, 15, 11, 19, 17, 20, 198, 3678]


def emit(**metrics):
    print(json.dumps(metrics), flush=True)


def allocate(model):
    """Assign disjoint chunk ranges for a single stream without the scheduler."""
    dev = torch.device("cuda")
    shapes = {name: (shape, dtype) for name, shape, dtype in tr._weights(model.c, model.specs, model.dtype)}
    nweights = math.ceil(weight_bytes(list(shapes.values())) / CHUNK)
    state, count = model.manifest.state_pages
    page = model.manifest.kv_page_bytes
    nstates = math.ceil(count / (CHUNK // state))
    first = (nweights + nstates) * (CHUNK // page)
    n = CAPACITY // model.tpp
    chunks = nweights + nstates + math.ceil(n / (CHUNK // page))
    arena = Arena(SimpleNamespace(base=lambda _: 0), dev, chunks * CHUNK, CHUNK)
    arena.classes = {0: (arena, page), 1: (arena, state)}
    weights = Run(arena, 0, nweights)
    tensors = {key: weights.tensor(*spec) for key, spec in shapes.items()}
    for key, t in tensors.items():
        if "norm.weight" in key or key.endswith("_scale_inv"):
            t.fill_(1)
        elif t.dtype == torch.uint8:
            lower, upper = (118, 121) if key.endswith("weight_scale") else (0, 256)
            t.random_(lower, upper)
        else:
            t.normal_(std=1.0 if "embed_tokens" in key else 0.01)
    arena.buf[weights.end :].view(model.dtype).normal_(std=0.6)
    with patch.object(tr, "_load", return_value=tensors):
        model.bind(Binding(dev, arena, 0, page, 1, state))
    pages = (torch.randperm(n) + first).tolist()
    state_start = nweights * (CHUNK // state)
    emit(arena=arena.nbytes, weight_run=nweights * CHUNK, state_run=nstates * CHUNK, positions=len(pages) * model.tpp)
    return pages, list(range(state_start, state_start + count))


def request(m, pages, state, start, tokens):
    return SimpleNamespace(
        tokens=tokens,
        start=start,
        pages=pages[: math.ceil((start + len(tokens)) / m.tpp)],
        base=0,
        session=1,
        sampling=dict(temperature=0.0, top_k=0, top_p=1.0, repetition_penalty=1.0),
        sample=True,
        forgot=(0, 0),
        embeds=[],
        context=[],
        state=state,
        restore=[],
    )


def logits(model, req):
    batch = ArBatch.build([req], model.tpp, model.ppc, model.device)
    return model.forward(batch, steps=[req])


def check_dense(m, pages, state):
    """Build a separate dense cache at the same (short) prefix for a full-logit comparison."""
    n = 6546
    d = tr.MiMo(m.path, dtype=m.dtype, tokens_per_page=m.tpp)
    d.device, d.ppc = m.device, 1
    d.weights, d.table, d.norm, d.rope = m.weights, m.table, m.norm, m.rope
    storage = torch.empty((math.ceil((n + 132) / m.tpp), 1, m.tpp, d.width), device=m.device, dtype=m.dtype)
    d.layers = storage.split([s.kv for s in d.specs], dim=-1)
    source = m._session_layers([request(m, pages, state, n, [0])])
    pos = torch.arange(n, device=m.device)
    ids = torch.tensor(pages, device=m.device)[pos // m.tpp]
    for s, src, dest in zip(m.specs, source, d.layers, strict=True):
        if s.window:
            p = pos[-s.window :]
            dest[p // d.tpp, 0, p % d.tpp] = src[0][p % s.window]
        else:
            dest[pos // d.tpp, 0, pos % d.tpp] = src[ids // m.ppc, ids % m.ppc, pos % m.tpp]
    for size in (129, 1, 1):
        tokens = list(range(500, 500 + size))
        x = logits(d, request(d, list(range(len(storage))), [], n, tokens))
        y = logits(m, request(m, pages, state, n, tokens))
        assert torch.isfinite(y).all() and torch.equal(x.view(torch.uint8), y.view(torch.uint8))
        emit(prefix=n, append=size, exact_logits=x.numel())
        n += size


def probe(m, pages, state, end):
    # Reserve the final positions for the teacher-forced DSL. Each probe
    # starts with synthetic history, including an independent random SWA tail.
    for page in state:
        m.local[divmod(page, m.local.shape[1])].normal_(std=0.6)
    start = end - len(CLICK) - 672
    for size in (512, 160):
        req = request(m, pages, state, start, list(range(1024, 1024 + size)))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        y = logits(m, req)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t) * 1000
        assert torch.isfinite(y).all()
        emit(
            prefix=start,
            append=size,
            ms=elapsed,
            peak=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
        )
        start += size
    times = []
    for tok in CLICK:
        req = request(m, pages, state, start, [tok])
        t = time.perf_counter()
        result = m.step([req])
        times.append((time.perf_counter() - t) * 1000)
        assert 0 <= result[0] < m.c["vocab_size"]
        start += 1
    emit(end=start, decode_ms=times)


def check_attention(spec):
    """Run before allocating model weights. Dense attention alone can take 173 GB."""
    cases = [
        (6546, 37),
        (32499, 160),
        (163840, 512),
        (471859, 512),
        (471859, 129),
        (524278, 160),
        (524278, 512),
        (524287, 129),
        (524288, 512),
    ]
    for n, rows in cases:
        q = torch.randn((rows, 64, 192), device="cuda", dtype=torch.bfloat16)
        kv = torch.randn((n, 1280), device="cuda", dtype=torch.bfloat16)
        mask = torch.arange(n, device="cuda")[None, :] > torch.arange(n - rows, n, device="cuda")[:, None]
        runs = []
        for bounded in (False, True):
            torch.cuda.reset_peak_memory_stats()
            warm = tr._attend(q, kv, spec, mask, None, bounded=bounded)
            if not bounded:
                ref = warm
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(2):
                value = tr._attend(q, kv, spec, mask, None, bounded=bounded)
            torch.cuda.synchronize()
            runs.append(
                [
                    bounded,
                    (time.perf_counter() - start) * 500,
                    torch.cuda.max_memory_allocated(),
                    (ref != value).sum().item(),
                ]
            )
            assert torch.equal(ref, value)
        emit(n=n, q=rows, runs=runs)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--attention-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(831)
    emit(device=torch.cuda.get_device_name(), torch=torch.__version__, free_total=torch.cuda.mem_get_info())
    m = tr.MiMo(args.path, dtype=torch.bfloat16, tokens_per_page=4, compact_kv=True)
    assert len(m.specs) == 48 and m.cfg.max_position >= CAPACITY
    if args.attention_only:
        return check_attention(m.specs[0])
    pages, state = allocate(m)
    check_dense(m, pages, state)
    for n in (471859, CAPACITY):
        probe(m, pages, state, n)


if __name__ == "__main__":
    main()
