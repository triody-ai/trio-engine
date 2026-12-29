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

template<bool add> __device__ float reduce(float a) {
    __shared__ float partial[32];
    for (int pass = 0; pass < 2; ++pass) {
        #pragma unroll
        for (int i = 16; i; i >>= 1) {
            float b = __shfl_down_sync(0xffffffff, a, i);
            a = add ? a + b : fmaxf(a, b);
        }
        if (!(threadIdx.x & 31)) partial[threadIdx.x >> 5] = a;
        __syncthreads();
        a = partial[threadIdx.x & 31];
        __syncthreads();
    }
    return partial[0];
}

union Four { unsigned long long bits; B x[4]; };
extern "C" __global__ __launch_bounds__(1024) void normalize(B *base, int k, int q) {
    // Assign columns like ATen ilpReduce on FP32 storage, including the short first vector.
    long long row = (long long)blockIdx.x * k;
    int offset = row & 3, t = threadIdx.x;
    B *p = base + row - offset;
    int limit = k + offset, visible = limit - q + 1 + blockIdx.x % q;
    int begin = offset ? 1024 : 0;
    int end = limit - (limit - begin) % 4096;
    float m = -__int_as_float(0x7f800000);
    if (offset && t >= offset) m = widen(p[t]);
    for (int i = begin + 4*t; i < end; i += 4096) {
        Four v;
        v.bits = *(unsigned long long*)(p+i);
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (i+j < visible) m = fmaxf(m, widen(v.x[j]));
    }
    for (int i = end+t; i < visible; i += 1024) m = fmaxf(m, widen(p[i]));
    m = scaled(narrow(reduce<false>(m)));

    float sum = 0;
    if (offset && t >= offset) sum = expf(scaled(p[t]) - m);
    for (int i = begin + 4*t; i < end; i += 4096) {
        Four v;
        v.bits = *(unsigned long long*)(p+i);
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (i+j < visible) sum += expf(scaled(v.x[j]) - m);
    }
    for (int i = end+t; i < visible; i += 1024) sum += expf(scaled(p[i]) - m);
    sum = reduce<true>(sum);

    if (offset && t >= offset) p[t] = narrow(expf(scaled(p[t]) - m) / sum);
    for (int i = begin + 4*t; i < end; i += 4096) {
        Four v;
        v.bits = *(unsigned long long*)(p+i);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v.x[j] = i+j < visible ? narrow(expf(scaled(v.x[j]) - m) / sum) : 0;
        }
        *(unsigned long long*)(p+i) = v.bits;
    }
    for (int i = end+t; i < limit; i += 1024)
        p[i] = i < visible ? narrow(expf(scaled(p[i]) - m) / sum) : 0;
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


def normalize(scores):
    """Replace a BF16 score tensor in place. Return None if NVRTC is unavailable."""
    h, q, k = scores.shape
    if scores.data_ptr() % 8:
        return None
    with torch.cuda.device(scores.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        kernel = _compile(scores.device)
        if kernel is None:
            return None
        kernel(grid=(h * q, 1, 1), block=(1024, 1, 1), args=[scores, k, q])
    return scores
