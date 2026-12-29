// Four warps cover 128 rows of one odd-K alignment phase. Each warp
// shares one K fragment across two 16-row products, in the original K8 order.
using U = unsigned;
using B = unsigned short;

__device__ __forceinline__ float bf16(float x) {
    B b;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(b) : "f"(x));
    return __uint_as_float(U(b) << 16);
}

struct Scores { float x, y, z, w; };
struct Query { U a, b; };

__device__ __forceinline__ Scores dot8(Scores s, Query q, U k) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(s.x), "+f"(s.y), "+f"(s.z), "+f"(s.w) : "r"(q.a), "r"(q.b), "r"(k));
    return s;
}

template<bool SUM>
__device__ __forceinline__ float fold(float a, float b) {
    return SUM ? a + b : fmaxf(a, b);
}

template<bool SUM>
__device__ __forceinline__ void stats(const U *x, const U *k, float *part, const float *mx, int q, int n) {
    __shared__ U tile[64][100];
    int t = threadIdx.x, warp = t / 32, g = t / 4 % 8, l = t % 4;
    int group = blockIdx.z, stripe = blockIdx.y, phase = blockIdx.x % 4;
    int m = 16 * q, row = (blockIdx.x / 4 * 128 + warp * 32 + g) * 4 + phase;
    int shift = phase * n % 4, lead = shift ? 1024 - shift : 0;
    int tiles = (n - lead) / 4096;
    x += group * m * 96;
    k += group * 96;
    part += group * m * 32;
    mx += group * m;

    Query query[2][24];
    float lanes[4][8], maximum[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int pos = row + 32 * r;
        maximum[r] = SUM && pos < m ? mx[pos] : 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            lanes[r][j] = SUM ? 0.f : __uint_as_float(0xff800000);
        #pragma unroll
        for (int d = 0; d < 24; ++d) {
            U word = pos < m ? x[pos * 96 + d * 4 + l] : 0;
            if (r % 2) query[r / 2][d].b = word;
            else query[r / 2][d].a = word;
        }
    }

    auto visit = [&](int step, bool bulk) {
        auto column = [&](int i) {
            int j = (step & 1) * 2 + (i & 1);
            if (!bulk && step < 0) return i & 1 ? -1 : stripe * 32 + i / 2 - shift;
            if (!bulk && step >= tiles * 2) return lead + tiles * 4096 + stripe * 32 + i / 2 + j * 1024;
            return lead + step / 2 * 4096 + stripe * 128 + i / 2 * 4 + j;
        };
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 48; ++i) {
            int a = warp + 4 * (i / 3), d = t % 32 + 32 * (i % 3);
            int key = column(a);
            tile[a][d] = bulk || U(key) < U(n) ? k[key * 640 + d] : 0;
        }
        __syncthreads();
        Scores scores[2][8] = {};
        #pragma unroll
        for (int d = 0; d < 24; ++d) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                U key = tile[j * 8 + g][d * 4 + l];
                scores[0][j] = dot8(scores[0][j], query[0][d], key);
                scores[1][j] = dot8(scores[1][j], query[1][d], key);
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                auto add = [&](float value, int col) {
                    if (!bulk && U(col) >= U(n)) return;
                    int seen = n - q + 1 + (row + 32 * r) % q;
                    float z = bulk || col < seen ? bf16(value) : __uint_as_float(0xff800000);
                    if (SUM) lanes[r][j] += expf(bf16(z * 0.07216878364870322f) - maximum[r]);
                    else lanes[r][j] = fmaxf(lanes[r][j], z);
                };
                Scores s = scores[r / 2][j];
                add(r % 2 ? s.z : s.x, column(8 * j + 2 * l));
                add(r % 2 ? s.w : s.y, column(8 * j + 2 * l + 1));
            }
        }
    };

    // The first causal row bounds every full tile that can skip masking.
    if (shift) visit(-1, false);
    int bulk = 2 * ((n - q + 1 - lead) / 4096);
    #pragma unroll 1
    for (int step = 0; step < bulk; ++step) visit(step, true);
    for (int step = bulk; step < 2 * tiles + 2; ++step) visit(step, false);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int d = 4; d; d /= 2) {
            #pragma unroll
            for (int j = 0; j < d; ++j) lanes[r][j] = fold<SUM>(lanes[r][j], lanes[r][j + d]);
        }
        float a = lanes[r][0];
        a = fold<SUM>(a, __shfl_down_sync(0xffffffff, a, 2, 4));
        a = fold<SUM>(a, __shfl_down_sync(0xffffffff, a, 1, 4));
        if (l == 0 && row + 32 * r < m) part[(row + 32 * r) * 32 + stripe] = a;
    }
}

extern "C" __global__ __launch_bounds__(128, 2)
void peak(const U *x, const U *k, float *part, const float *mx, int q, int n) {
    stats<false>(x, k, part, mx, q, n);
}

extern "C" __global__ __launch_bounds__(128, 2)
void denom(const U *x, const U *k, float *part, const float *mx, int q, int n) {
    stats<true>(x, k, part, mx, q, n);
}
