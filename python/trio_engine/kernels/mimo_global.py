"""MiMo global prefill normalization for long BF16 contexts on B300."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare(scores, dest, queries, width, N: tl.constexpr):
    r = tl.program_id(1)
    k = tl.program_id(0) * N + tl.arange(0, N)
    idx = r.to(tl.int64) * width + k
    s = tl.load(scores + idx, k < width, other=0.0).to(tl.float32)
    # Mimic pre-softmax BF16 score scaling, including rounding after multiplication.
    s = (s * 0.07216878364870322).to(tl.bfloat16).to(tl.float32)
    tl.store(dest + idx, tl.where(k <= width - queries + r % queries, s, -float("inf")), k < width)


def normalize(scores):
    """Replace 64 contiguous BF16 score heads with causal probabilities."""
    _, queries, width = scores.shape
    # Four heads preserve PyTorch's FP32 softmax row alignment for odd widths.
    heads = 4
    block = 1024
    buf = torch.empty((heads, queries, width), device=scores.device, dtype=torch.float32)
    for group in scores.split(heads):
        _prepare[(triton.cdiv(width, block), heads * queries)](group, buf, queries, width, block, num_warps=4)
        group.copy_(buf.softmax(-1))
    return scores
