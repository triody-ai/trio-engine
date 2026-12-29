"""Compare live MiMo attention with the bounded FP32 softmax baseline on B300."""

import json
import os
import statistics
from types import SimpleNamespace

import torch

from trio_engine.models.mimo_native import _attend, _use_global_prefill

SPEC = SimpleNamespace(dim=192, groups=4, heads=64, value_dim=128, window=0)


def reference(q, kv, mask):
    # Follow the compact-KV baseline (#88) even in a checkout without that PR.
    k, v = kv.split((768, 512), dim=-1)
    scores = torch.einsum("thrd,khd->hrtk", q.view(len(q), 4, 16, 192), k.view(-1, 4, 192)).flatten(0, 1)
    scores.mul_(192**-0.5)
    scores.masked_fill_(mask, -torch.inf)
    if scores.numel() > 1 << 31:
        for block in scores.split(4):
            block.copy_(block.softmax(-1, dtype=torch.float32))
        weights = scores
    else:
        weights = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
    return torch.einsum("hrtk,khd->thrd", weights.unflatten(0, (4, -1)), v.view(-1, 4, 128)).reshape(len(q), -1)


def compare(width, rows, seed):
    torch.manual_seed(seed)
    q = torch.randn((rows, 13568), device="cuda", dtype=torch.bfloat16)[:, :12288].view(rows, 64, 192)
    kv = torch.randn((width, 1280), device="cuda", dtype=q.dtype)
    mask = torch.arange(width, device="cuda")[None, :] > torch.arange(width - rows, width, device="cuda")[:, None]
    probe = torch.empty((64, rows, width), device=q.device, dtype=q.dtype)
    assert _use_global_prefill(SPEC, probe, None), "live prefill is unavailable"
    from trio_engine.kernels import mimo_global

    with torch.cuda.device(q.device):
        assert mimo_global._compile(q.device) is not None, "NVRTC is unavailable"
    del probe
    variant = {"reference": lambda: reference(q, kv, mask), "candidate": lambda: _attend(q, kv, SPEC, mask, None)}
    ref = variant["reference"]()
    actual = variant["candidate"]()
    assert torch.isfinite(ref).all() and torch.equal(ref.view(torch.uint8), actual.view(torch.uint8))
    samples = {name: [] for name in variant}
    for i in range(7):
        for name in variant if i % 2 else reversed(variant):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            result = variant[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
            del result
    print(
        json.dumps(
            dict(
                k=width,
                q=rows,
                seed=seed,
                checked=ref.numel(),
                errors=0,
                ms=samples,
                median_ms={k: statistics.median(v) for k, v in samples.items()},
            )
        ),
        flush=True,
    )


@torch.inference_mode()
def main():
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, load=os.getloadavg())), flush=True)
    for seed in (831, 1729):
        for end in (32499, 163840, 471859, 524288):
            compare(end - 170, 512, seed)
            compare(end - 10, 160, seed)
        compare(524287, 129, seed)
        compare(524288, 512, seed)


if __name__ == "__main__":
    main()
