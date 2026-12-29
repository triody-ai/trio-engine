"""Multi-token MiMo MXFP4 experts on SM103. Keep the native linear shapes."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _unpack(W, S, IDS, OUT, WS: tl.constexpr, SS: tl.constexpr, SIZE: tl.constexpr, B: tl.constexpr):
    slot = tl.program_id(1)
    # A 256-expert layer spans more than 2 GiB.
    expert = tl.load(IDS + slot).to(tl.int64)
    i = tl.program_id(0) * B + tl.arange(0, B)
    byte = tl.load(W + expert * WS + i).to(tl.int32)
    power = tl.load(S + expert * SS + i // 16).to(tl.int32)
    # E8M0 code 0 means 2**-127, which exp2 can flush to zero.
    scale = tl.where(power == 0, 1 << 22, power << 23).to(tl.float32, bitcast=True)
    # E2M1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6. For normal values the
    # exponent and mantissa already occupy adjacent bits in the nibble.
    code = tl.join(byte & 15, byte >> 4)
    mag = code & 7
    bits = tl.where(mag > 1, (126 << 23) + (mag << 22), mag * (126 << 23))
    pair = (bits | ((code & 8) << 28)).to(tl.float32, bitcast=True)
    values = tl.reshape(pair * scale[:, None], (2 * B,))
    pos = slot * SIZE + tl.program_id(0) * (2 * B) + tl.arange(0, 2 * B)
    tl.store(OUT + pos, values.to(tl.bfloat16))


def prefill(x, ids, mix, weights):
    """Batch the unpack, preserving the reference GEMM shapes and FP32 addition order."""
    counts = torch.bincount(ids.flatten(), minlength=256).tolist()
    selected, lengths = zip(*[(i, n) for i, n in enumerate(counts) if n])
    active = torch.tensor(selected, device=x.device)

    # Sort the routes within each token before grouping by expert. After
    # ungrouping, the eight columns are in ascending expert order.
    ids, perm = ids.sort()
    mix = mix.gather(1, perm)
    order = ids.flatten().argsort()
    hidden = x.index_select(0, order // 8).split(lengths)
    scratch = x.new_empty((8, 2048 * 4096))

    def project(inputs, matrices):
        w, scale = matrices
        outputs = []
        for start in range(0, len(lengths), len(scratch)):
            n = min(len(scratch), len(lengths) - start)
            _unpack[(4096, n)](
                w, scale, active[start:], scratch, w.stride(0), scale.stride(0), scratch.shape[1], 1024, num_warps=2
            )
            # Padding to a common M or using bmm changes some SM103 reductions.
            matrices = scratch[:n].view(n, w.shape[1], -1).unbind()
            for i, matrix in enumerate(matrices):
                outputs.append(F.linear(inputs[start + i], matrix))
        return torch.cat(outputs)

    gate, up, down = weights
    h = F.silu(project(hidden, gate)) * project(hidden, up)
    y = project(h.split(lengths), down)
    by_token = torch.empty_like(y)
    by_token.index_copy_(0, order, y)
    routes = by_token.view(len(x), 8, -1)
    out = torch.zeros_like(x, dtype=torch.float32)
    for i in range(8):
        out += routes[:, i] * mix[:, i, None]
    return out.to(x.dtype)
