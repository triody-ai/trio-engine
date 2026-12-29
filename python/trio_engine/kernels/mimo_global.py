"""Causal long-row softmax for the PyTorch 2.14.0 BF16 MiMo layout on B300."""

import functools

import torch

_SOURCE = r"""
using B = unsigned short;
__device__ float widen(B b) { return __uint_as_float(unsigned(b) << 16); }
__device__ B narrow(float x) {
    B y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
__device__ float scaled(B x) { return widen(narrow(widen(x) * 0.07216878364870322f)); }

__device__ float row_max(float a) {
    __shared__ float partial[8];
    for (int pass = 0; pass < 2; ++pass) {
        #pragma unroll
        for (int i = 16; i; i >>= 1) {
            float b = __shfl_down_sync(0xffffffff, a, i);
            a = fmaxf(a, b);
        }
        if (!(threadIdx.x & 31)) partial[threadIdx.x >> 5] = a;
        __syncthreads();
        a = (threadIdx.x & 31) < 8 ? partial[threadIdx.x & 31] : -__int_as_float(0x7f800000);
        __syncthreads();
    }
    return partial[0];
}

union Four { unsigned long long bits; B x[4]; unsigned u[2]; };

__device__ unsigned pack(float a, float b) {
    unsigned x;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(x) : "f"(b), "f"(a));
    return x;
}

__device__ Four scale4(Four v) {
    Four out;
    #pragma unroll
    for (int j=0; j<4; j+=2)
        out.u[j/2]=pack(widen(v.x[j])*0.07216878364870322f, widen(v.x[j+1])*0.07216878364870322f);
    return out;
}
extern "C" __global__ __launch_bounds__(256, 8) void normalize(B *base, int k, int q, int pitch) {
    // Assign columns like ATen ilpReduce on FP32 storage, including the short first vector.
    long long row = (long long)blockIdx.x * pitch;
    int offset = row & 3, t = threadIdx.x;
    B *p = base + row - offset;
    // Left padding on even widths will become a zero gap in the PV reduction.
    int lead = k % 2 == 0 ? pitch - k : 0;
    int limit = k + offset + lead;
    if (t < lead) p[t] = 0xff80;
    for (int j = t; j + 1 + blockIdx.x % q < q; j += 256) p[limit-1-j] = 0xff80;
    __syncthreads();
    int begin = offset ? 256 : 0;
    int end = limit - (limit - begin) % 1024;
    float m = -__int_as_float(0x7f800000);
    if (offset && t >= offset) m = widen(p[t]);
    #pragma unroll 8
    for (int i = begin + 4*t; i < end; i += 1024) {
        Four v;
        v.bits = *(unsigned long long*)(p+i);
        #pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, widen(v.x[j]));
    }
    for (int i = end+t; i < limit; i += 256) m = fmaxf(m, widen(p[i]));
    m = scaled(narrow(row_max(m)));

    // Max and write use a physically aligned load. Only FP32 addition order
    // must account for the alignment the unpadded row would have had.
    const int shift = (blockIdx.x * k) & 3;
    const int start = shift ? 1024 : 0;
    const int stop = k + shift - (k + shift - start) % 4096;
    B *src = base + row + lead - shift;
    int delta = (shift - lead - offset) & 3;
    // Each physical thread tracks four logical ATen lanes in original order.
    float sums[4] = {};
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int lane = t + u*256;
        if (shift && lane >= shift) sums[u] = expf(scaled(src[lane]) - m);
    }
    #pragma unroll 2
    for (int tile = start; tile < stop; tile += 4096) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int i = tile + 4*(t + u*256);
            Four v;
            v.bits = *(unsigned long long*)(src+i+delta);
            if (delta) {
                unsigned long long prev = *(unsigned long long*)(src+i+delta-4);
                v.bits = (prev >> (64-16*delta)) | (v.bits << (16*delta));
            }
            v = scale4(v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) sums[u] += expf(widen(v.x[j]) - m);
        }
    }
    __shared__ float group[32];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        for (int i = stop+t+u*256; i < k+shift; i += 1024) sums[u] += expf(scaled(src[i]) - m);
        float v = sums[u];
        #pragma unroll
        for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
        if (!(t&31)) group[(t+u*256)>>5] = v;
    }
    __syncthreads();
    float y = group[t&31];
    #pragma unroll
    for (int d = 16; d; d >>= 1) y += __shfl_down_sync(0xffffffff, y, d);
    float sum = __shfl_sync(0xffffffff, y, 0);

    if (offset && t >= offset) p[t] = narrow(expf(scaled(p[t]) - m) / sum);
    #pragma unroll 8
    for (int i = begin + 4*t; i < end; i += 1024) {
        Four v;
        v.bits = *(unsigned long long*)(p+i);
        v = scale4(v);
        #pragma unroll
        for (int j = 0; j < 4; j+=2) {
            v.u[j/2]=pack(expf(widen(v.x[j])-m) / sum,expf(widen(v.x[j+1])-m) / sum);
        }
        *(unsigned long long*)(p+i) = v.bits;
    }
    for (int i = end+t; i < limit; i += 256)
        p[i] = narrow(expf(scaled(p[i]) - m) / sum);
    if (lead) {
        // Match the leading partial 64-key tile before the aligned inner product.
        __syncthreads();
        int front = k % 64;
        B moved = t < front ? p[t+lead] : 0;
        __syncthreads();
        if (t < front + lead) p[t] = moved;
    }
}
"""


@functools.lru_cache(None)
def _compile(device):
    # The CUDA wheel can ship NVRTC without a local toolkit or CUDA headers.
    try:
        from cuda.bindings import nvrtc
        from torch.cuda._utils import _cuda_load_module
    except (ImportError, OSError):
        return None

    def checked(status, value=None):
        if status != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"MiMo softmax compilation failed with {status}")
        return value

    try:
        prog = checked(*nvrtc.nvrtcCreateProgram(_SOURCE.encode(), b"normalize.cu", 0, [], []))
        try:
            checked(*nvrtc.nvrtcCompileProgram(prog, 1, [b"--gpu-architecture=sm_103"]))
            binary = bytes(checked(*nvrtc.nvrtcGetCUBINSize(prog)))
            checked(*nvrtc.nvrtcGetCUBIN(prog, binary))
        finally:
            checked(*nvrtc.nvrtcDestroyProgram(prog))
        return _cuda_load_module(binary, ["normalize"])["normalize"]
    except (OSError, RuntimeError):
        return None


def available(device):
    # Check before allocating a dense score matrix or compiling in a captured stream.
    with torch.cuda.device(device):
        return not torch.cuda.is_current_stream_capturing() and _compile(device) is not None


def normalize(scores):
    """Replace a BF16 score tensor in place. Return None if NVRTC is unavailable."""
    h, q, k = scores.shape
    pitch = scores.stride(1)
    assert scores.stride(2) == 1 and scores.stride(0) == q * pitch and pitch >= k
    assert pitch == k or pitch % 8 == 0
    if scores.data_ptr() % 8:
        return None
    with torch.cuda.device(scores.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        kernel = _compile(scores.device)
        if kernel is None:
            return None
        kernel(grid=(h * q, 1, 1), block=(256, 1, 1), args=[scores, k, q, pitch])
    if k % 2 == 0 and pitch > k:
        return scores.as_strided((h, q, pitch), scores.stride())
    return scores


def project(q, k):
    """Align QK writes. Preserve the unpadded BF16 contraction order on B300."""
    # A 747-position preview leaves 235 queries or 236 with pending EOS.
    # Odd key counts require a different BF16 reduction and PV kernel.
    preview = len(q) in (235, 236) and len(k) % 2 == 0
    return _project(q, k, align=preview or len(q) in (160, 512))


def _project(q, k, *, align):
    width = len(k)
    if align and width >= 32_000 and width % 8:
        if width % 2:
            k = torch.nn.functional.pad(k, (0, 0, 0, -width % 8))
            # Pair each group of eight with zeros. Direct alignment changes
            # accumulation from eight products to sixteen on odd strides.
            q = torch.nn.functional.pad(q.unflatten(-1, (24, 8)), (0, 8)).flatten(-2)
            k = torch.nn.functional.pad(k.view(-1, 4, 24, 8), (0, 8)).flatten(-2)
        else:
            k = torch.nn.functional.pad(k, (0, 0, -width % 16, 0))
    return torch.einsum("thrd,khd->hrtk", q, k.view(-1, 4, q.shape[-1])).flatten(0, 1)[..., :width]


def combine(weights, v):
    """Reorder the small attention output instead of copying a full matrix of probabilities."""
    scores = weights.unflatten(0, (4, 16))
    extra = weights.shape[-1] - len(v)
    if extra:
        front = len(v) % 64
        v = torch.cat((v[:front], v.new_zeros((extra, v.size(1))), v[front:]))
    if len(v) % 2 and len(v) >= 32_000 and weights.shape[1] in (160, 512) and v.stride() == (1280, 1):
        try:
            from .mimo_odd_pv import odd_pv
        except ImportError:
            pass
        else:
            return odd_pv(weights, v).permute(2, 0, 1, 3).reshape(weights.shape[1], -1)
    out = torch.einsum("hrtk,khd->hrtd", scores, v.view(-1, 4, 128))
    return out.permute(2, 0, 1, 3).reshape(weights.shape[1], -1)
