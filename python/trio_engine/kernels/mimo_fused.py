"""B300 single-row MXFP4 projections with the native BF16 reduction order.

An expert occupies three packed 4096 x 2048 projections with one scale
byte per 32 weights. Each CTA emits 16 rows of one selected expert. The
wide GEMV uses two warps, each accumulating a contiguous 2048 columns
before the serial sum. Down uses a single warp. Validate the actual BLAS
dispatch before capturing any layer with this specialization.
"""

import ctypes as C
import os
import re
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F

_SOURCE = r"""using U=unsigned;
using B=unsigned char;
using BF=unsigned short;
using Index=long long;
#define D __device__ __forceinline__
#define G extern "C" __global__
#define SH __shared__

struct alignas(16) Four {U a,b,c,d;};
D Four decode(U word,U scale) {
  U s=scale ? scale*0x00800080u : 0x00400040u;
  Four out;
  asm("{.reg .b8 a,b,c,d; .reg .b32 x,y,z,t;\n"
      "mov.b32 {a,b,c,d},%4;\n"
      "cvt.rn.bf16x2.e2m1x2 x,a;\n"
      "cvt.rn.bf16x2.e2m1x2 y,b;\n"
      "cvt.rn.bf16x2.e2m1x2 z,c;\n"
      "cvt.rn.bf16x2.e2m1x2 t,d;\n"
      "mul.rn.bf16x2 %0,x,%5;\n"
      "mul.rn.bf16x2 %1,y,%5;\n"
      "mul.rn.bf16x2 %2,z,%5;\n"
      "mul.rn.bf16x2 %3,t,%5;}"
      :"=&r"(out.a),"=&r"(out.b),"=&r"(out.c),"=&r"(out.d):"r"(word),"r"(s));
  return out;
}
struct Acc {float a,b,c,d;};
D void step(Acc& t,U w0,U w1,U w2,U w3,U x0,U x1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(t.a),"+f"(t.b),"+f"(t.c),"+f"(t.d) : "r"(w0),"r"(w1),"r"(w2),"r"(w3),"r"(x0),"r"(x1));
}
D U butterfly(U x,U l){
  U a,b,c,d;
  U s=(l&1)?0x3715:0x6240;
  U t=(l&2)?0x3276:0x5410;
  asm("shfl.sync.bfly.b32 %0, %1, 1, 31, 0xffffffff;" : "=r"(a) : "r"(x));
  asm("prmt.b32 %0, %1,%2,%3;" : "=r"(b) : "r"(x),"r"(a),"r"(s));
  asm("shfl.sync.bfly.b32 %0, %1, 2, 31, 0xffffffff;" : "=r"(c) : "r"(b));
  asm("prmt.b32 %0, %1,%2,%3;" : "=r"(d) : "r"(b),"r"(c),"r"(t));
  return d;
}
D Four swap(Four x,U l){
  if(l&1)x={x.b,x.a,x.d,x.c};
  if(l&2)x={x.c,x.d,x.a,x.b};
  return x;
}
D Four transposed(Four x,U l){
  x=swap(x,l);
  asm("shfl.sync.bfly.b32 %0,%0,1,31,0xffffffff;":"+r"(x.b));
  asm("shfl.sync.bfly.b32 %0,%0,2,31,0xffffffff;":"+r"(x.c));
  asm("shfl.sync.bfly.b32 %0,%0,3,31,0xffffffff;":"+r"(x.d));
  return swap(x,l);
}
template<int K,int P>
D void gemv(const U* W,const B* S,const U* X,const Index* ids,BF* out,float* tmp){
  static_assert(K==4096 || K==2048);
  constexpr U R=8388608/K;
  U t,b;
  asm("mov.u32 %0, %%tid.x;":"=r"(t));
  asm("mov.u32 %0, %%ctaid.x;":"=r"(b));
  U p=t>>5,g=(t>>2)&7,l=t&3;
  U slot=b/(R/16), row=b%(R/16)*16+g;
  Index offset=ids[slot]*13369344LL;
  W+=offset/4+row*(K/8);S+=offset+row*(K/32);
  X+=K==2048?slot*(K/2):0;
  Acc acc={};
  #pragma unroll 1
  for(int it=0;it<K/(128*P);++it){
    U j=p*16+it;
    Four a0=reinterpret_cast<const Four*>(W)[j*4+l];
    Four a1=reinterpret_cast<const Four*>(W+K)[j*4+l];
    U s0=reinterpret_cast<const U*>(S)[j];
    U s1=reinterpret_cast<const U*>(S+K/4)[j];
    a0=transposed(a0,l);a1=transposed(a1,l);
    #pragma unroll
    for(int t=0;t<4;t++){
      U k=j*4+t;
      U u=t==0?a0.a:t==1?a0.b:t==2?a0.c:a0.d;
      U v=t==0?a1.a:t==1?a1.b:t==2?a1.c:a1.d;
      u=butterfly(u,l);v=butterfly(v,l);
      Four w0=decode(u,(s0>>(8*t))&255),w1=decode(v,(s1>>(8*t))&255);
      step(acc,w0.a,w1.a,w0.b,w1.b,X[k*16+l],X[k*16+l+4]);
      step(acc,w0.c,w1.c,w0.d,w1.d,X[k*16+l+8],X[k*16+l+12]);
    }
  }
  if(l==0){tmp[p*16+g]=acc.a;tmp[p*16+g+8]=acc.c;}
  asm volatile("bar.sync 0;":::"memory");
  if(t<16){
    float s[P],z=0;
    #pragma unroll
    for(int i=0;i<P;i++)s[i]=tmp[i*16+t];
    #pragma unroll
    for(int i=0;i<P;i++)z+=s[i];
    BF v;asm("cvt.rn.bf16.f32 %0,%1;":"=h"(v):"f"(z));
    out[b*16+t]=v;
  }
}
G void calibrated4096(const U* w,const B* s,const U* x,const Index* ids,BF* y){
  SH float tmp[32];
  gemv<4096,2>(w,s,x,ids,y,tmp);
}
G void calibrated2048(const U* w,const B* s,const U* x,const Index* ids,BF* y){
  SH float tmp[16];
  gemv<2048,1>(w,s,x,ids,y,tmp);
}
"""


def _compile(compiler):
    nv = C.CDLL("libnvrtc.so.13")
    prog = C.c_void_p()

    def check(rc):
        if rc:
            raise RuntimeError(f"NVRTC returned {rc}")

    check(nv.nvrtcCreateProgram(C.byref(prog), _SOURCE.encode(), b"fuse.cu", 0, None, None))
    try:
        flags = (C.c_char_p * 2)(b"--gpu-architecture=compute_103a", b"--std=c++17")
        check(nv.nvrtcCompileProgram(prog, 2, flags))
        length = C.c_size_t()
        check(nv.nvrtcGetPTXSize(prog, C.byref(length)))
        buf = C.create_string_buffer(length.value)
        check(nv.nvrtcGetPTX(prog, buf))
    finally:
        nv.nvrtcDestroyProgram(C.byref(prog))
    if b".target sm_103a" not in buf.value:
        raise RuntimeError("unexpected PTX target")
    # The BF16x2 inline conversion requires PTX 9.2 and Triton's Blackwell assembler.
    ptx = re.sub(rb"\.version 9\.[01]", b".version 9.2", buf.value)
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "project.ptx"
        src.write_bytes(ptx)
        dest = src.with_suffix(".cubin")
        result = subprocess.run(
            [str(compiler), "-arch=sm_103a", "-O3", "-v", str(src), "-o", str(dest)],
            check=True,
            capture_output=True,
            timeout=15,
        )
        if re.findall(rb"(\d+) bytes spill", result.stderr) != [b"0"] * 4:
            raise RuntimeError("unexpected assembler resources")
        return dest.read_bytes()


def _layout(matrices, device):
    if len(matrices) != 3:
        return False
    for (w, s), k in zip(matrices, (4096, 4096, 2048)):
        for t, pack in ((w, 2), (s, 32)):
            cols = k // pack
            if (
                t.dtype != torch.uint8
                or t.device != device
                or t.shape != (256, 8388608 // k, cols)
                or t.stride() != (13369344, cols, 1)
                or t.data_ptr() % 16
            ):
                return False
    return True


@cache
def _load(device, compiler):
    # Loading the same cubin for each new model would leak driver modules.
    from torch.cuda._utils import _cuda_load_module

    modules = _cuda_load_module(_compile(compiler), ["calibrated4096", "calibrated2048"])
    return modules["calibrated4096"], modules["calibrated2048"]


def _projections(wide, narrow, x, ids, matrices):
    gate, up, down = matrices
    g = x.new_empty(8, 2048)
    u = torch.empty_like(g)
    y = x.new_empty(8, 4096)
    wide(grid=(1024, 1, 1), block=(64, 1, 1), args=[*gate, x, ids, g])
    wide(grid=(1024, 1, 1), block=(64, 1, 1), args=[*up, x, ids, u])
    h = F.silu(g) * u
    narrow(grid=(2048, 1, 1), block=(32, 1, 1), args=[*down, h, ids, y])
    return g, u, h, y


@torch.inference_mode()
def _calibrated(device, matrices, wide, narrow):
    """Compare before mixing. Use the resident weights without touching the user's RNG."""
    from .mimo_decode import _expert_projection

    rng = torch.Generator(device=device).manual_seed(1093)
    x = torch.randn((1, 4096), generator=rng, device=device, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 17, 63, 107, 127, 193, 226, 255]], device=device)
    scratch = x.new_empty(4, 4096 * 2048)
    gate, up, down = matrices
    g, u, h, y = _projections(wide, narrow, x, ids, matrices)
    for args, hidden, actual in ((gate, x, g), (up, x, u), (down, h, y)):
        expected = _expert_projection(hidden, args, ids, scratch, args is down)
        if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
            return False
    return True


@torch.inference_mode()
def _route_matches(device, route):
    """Check FP32 reduction order independently of the expert projections."""
    rng = torch.Generator(device=device).manual_seed(1523)
    scores = torch.randn(16, 256, device=device, generator=rng, dtype=torch.float32).sigmoid()
    scores[0].zero_()
    scores[1].fill_(0.5)
    scores[2].mul_(1e-21)
    bias = torch.randn(scores.shape, device=device, generator=rng, dtype=torch.float32)
    expected, actual = [], []
    for row, correction in zip(scores.split(1), bias.split(1), strict=True):
        ids = (row + correction).topk(8, sorted=False).indices
        mix = row.gather(1, ids)
        mix = mix / (mix.sum(-1, keepdim=True) + 1e-20)
        ordered, order = ids.sort()
        got, weights = route(ids, row)
        expected.extend((ordered.view(torch.uint8), mix.gather(1, order).view(torch.uint8)))
        actual.extend((got.view(torch.uint8), weights.view(torch.uint8)))
    return torch.equal(torch.cat(expected, dim=1), torch.cat(actual, dim=1))


def bind(device, views, decode, combine):
    """Call at construction, before graph capture. Other layouts keep the native decoder."""
    if (
        device.type != "cuda"
        or len(views) != 47
        or torch.__version__ != "2.14.0+cu130"
        or any(
            os.getenv(k) for k in ("TRIO_REFERENCE_KERNELS", "CUBLAS_WORKSPACE_CONFIG", "TORCH_BLAS_PREFER_CUBLASLT")
        )
        or torch.are_deterministic_algorithms_enabled()
        or not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        or torch.cuda.get_device_capability(device) != (10, 3)
        or "B300" not in torch.cuda.get_device_name(device)
    ):
        return decode
    device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
    if not all(_layout(matrices, device) for matrices in views.values()):
        return decode
    try:
        import triton

        if triton.__version__ != "3.8.0" or torch.backends.cuda.preferred_blas_library().name not in (
            "Cublas",
            "Default",
        ):
            return decode
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return decode
            compiler = Path(triton.__file__).parent / "backends/nvidia/bin/ptxas-blackwell"
            wide, narrow = _load(device, compiler)
            if not _calibrated(device, next(iter(views.values())), wide, narrow):
                return decode
    except (AttributeError, ImportError, OSError, RuntimeError, subprocess.SubprocessError):
        return decode

    ready = {id(m): m for m in views.values()}

    def fused(x, ids, mix, matrices, *, ordered=False):
        if (
            id(matrices) not in ready
            or x.shape != (1, 4096)
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.data_ptr() % 16
            or ids.shape != (1, 8)
            or ids.dtype != torch.int64
            or mix.shape != (1, 8)
            or mix.dtype != torch.float32
            or x.device != device
            or ids.device != device
            or mix.device != device
            or torch.cuda.current_device() != device.index
        ):
            return decode(x, ids, mix, matrices)
        if not ordered:
            ids, order = ids.sort()
            mix = mix.gather(1, order)
        y = _projections(wide, narrow, x, ids, matrices)[-1]
        out = torch.empty_like(x)
        combine[(16,)](y, mix, out, 4096, enable_fp_fusion=False)
        return out

    # A route check failure leaves the calibrated projections usable.
    try:
        from .mimo_decode import route

        with torch.cuda.device(device):
            if _route_matches(device, route):
                fused.route = route
    except (ImportError, OSError, RuntimeError, triton.TritonError):
        pass
    fused.fused110 = True
    return fused
