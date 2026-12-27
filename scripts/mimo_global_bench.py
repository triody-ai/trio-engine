"""Profile native MiMo global prefill on shuffled KV pages without model weights."""

import argparse
import importlib.util
import json
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

PAGE = 32
STRIDE = 111360
SPEC = SimpleNamespace(heads=64, groups=4, window=0)


def inputs(length, rows, seed, interleaved=True):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    # Each 32-position page occupies one chunk. Only one layer needs random data.
    stride = STRIDE if interleaved else 1280
    start = 10880 if interleaved else 0
    chunks = math.ceil(length / PAGE)
    arena = torch.empty((chunks, 1, PAGE, stride), device="cuda", dtype=torch.bfloat16)
    layer = arena[..., start : start + 1280].normal_(generator=generator)
    # Q is the first slice of a fused projection.
    qkv = torch.randn((rows, 64 * 192 + 1280), device="cuda", dtype=layer.dtype, generator=generator)
    q = qkv[:, : 64 * 192].view(rows, 64, 192)
    table = torch.randperm(chunks, device="cuda", dtype=torch.int32, generator=generator)
    batch = SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, rows], device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor([length], device="cuda", dtype=torch.int32),
        block_tables=table[None],
        max_seqlen_q=rows,
    )
    return q, layer, SPEC, batch, None


def reference(q, layer, length, table, indices):
    # Evaluate each chosen row independently in FP32 with a causal prefix.
    kv = layer[table.flatten().long(), 0].flatten(0, 1)[:length].float()
    k, v = (x.reshape(length, 4, -1).transpose(0, 1) for x in kv.split((768, 512), -1))
    result = []
    for row in indices:
        visible = length - len(q) + row + 1
        logits = q[row].float().view(4, 16, 192) @ k[:, :visible].transpose(-1, -2)
        result.append(((logits / math.sqrt(192)).softmax(-1) @ v[:, :visible]).flatten())
    return torch.stack(result)


def compare(variants, args, length, runs):
    q, layer, _, batch, _ = args
    indices = sorted({0, len(q) // 2, len(q) - 1})
    ref = reference(q, layer, length, batch.block_tables, indices)
    times = {key: [] for key in variants}
    errors = {}
    for key, fn in variants.items():
        out = fn(*args)
        if out.shape != (len(q), 8192) or out.dtype != q.dtype or not torch.isfinite(out).all():
            raise ValueError(f"invalid output in {key}")
        error = (out[indices].float() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-8)
        errors[key] = error.max().item()
        if not errors[key] < 0.02:
            raise ValueError(f"wrong result in {key}: {errors[key]}")
        fn(*args)
    for i in range(runs):
        for name in variants if i % 2 else reversed(variants):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            out = variants[name](*args)
            b.record()
            b.synchronize()
            times[name].append(a.elapsed_time(b))
    pairs = len(q) * (2 * length - len(q) + 1) // 2
    return dict(
        length=length,
        rows=len(q),
        stride=layer.stride(2),
        pairs_per_head=pairs,
        checked_rows=indices,
        failures=0,
        max_relative_l2=errors,
        median_ms={k: statistics.median(v) for k, v in times.items()},
        ms=times,
    )


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("trio_engine.kernels.baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.attention


@torch.inference_mode()
def main():
    from trio_engine.kernels.mimo_attention import attention

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, help="previous mimo_attention.py from the same repository")
    p.add_argument("--compact", action="store_true", help="test one layer without the 48-layer stride")
    p.add_argument("--runs", type=int, default=11)
    p.add_argument("--seed", type=int, default=91)
    opt = p.parse_args()
    if opt.runs < 1:
        p.error("runs must be positive")
    variants = {"baseline": load_baseline(opt.baseline)} if opt.baseline else {}
    variants["native"] = attention
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, seed=opt.seed, page=PAGE)))
    for length, rows in [(4291, 672), (49152, 928), (163840, 928), (180177, 957)]:
        args = inputs(length, rows, opt.seed, not opt.compact)
        print(json.dumps(compare(variants, args, length, opt.runs)), flush=True)
        del args


if __name__ == "__main__":
    main()
