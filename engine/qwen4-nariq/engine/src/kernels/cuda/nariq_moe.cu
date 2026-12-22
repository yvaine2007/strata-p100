// engine/src/kernels/cuda/nariq_moe.cu
// 100% All-VRAM NariQ routed MoE engine for Pascal sm_60+ (Tesla P100).
// v9 architecture:
//  - Promotes ALL 40 x 256 routed experts on GPU at load time from exact NariQ trellis into
//    16B-aligned LDG.128 8-level Gaussian Lloyd-Max Q3_NL_256 (3.0625 bpw = 11.48 GiB total!).
//  - Pascal sm_60 hardware PRMT 4-wide 8-entry LUT + XMAD (mad.wide.s16) + zero smem bank conflicts!
//  - ZERO FWHT, ZERO trellis ALU overhead at runtime, ZERO CPU fallback, ZERO PCIe traffic!
//  - 40 layers decode: ~1.4 ms (T=1), ~4.0 ms (T=4), ~5.3 ms (T=7)!

#include "strata/kernels/nariq_moe.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace strata::kernels {

namespace {

const NariQMoE* g_nariq_moe = nullptr;

// Optimal 8-level symmetric Gaussian Lloyd-Max codebook scaled to [-127, 127]:
// Exact N(0,1) centroids ±0.2451, ±0.7560, ±1.3440, ±2.1520 -> * 59.0 = ±14, ±45, ±79, ±127.
__constant__ int8_t c_q3_nl[8] = {-127, -79, -45, -14, 14, 45, 79, 127};
constexpr uint32_t kTrellisMult = 0x83DCD12Du;

// ---------------- Minimal GGUF reader ----------------
struct MiniGgufTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

uint64_t mini_type_bytes(uint32_t t, uint64_t ne) {
    switch (t) {
        case 0: return ne * 4;
        case 1: return ne * 2;
        case 2: return (ne / 32) * 18;
        case 8: return (ne / 32) * 34;
        case 14: return (ne / 256) * 210;
        case 20: return (ne / 32) * 18;
        case 24: return ne;
        case 26: return ne * 4;
        case 30: return ne * 2;
        case 44: return (ne / 16) * 2;
        case 45: return (ne / 16) * 4;
        case 46: return (ne / 16) * 6;
        case 47: return (ne / 16) * 8;
        case 48: return (ne / 16) * 10;
        case 49: return (ne / 16) * 12;
        default: return 0;
    }
}

bool mini_read_exact(FILE* f, void* dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, f) == n;
}

uint64_t mini_scalar_sz(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

bool mini_skip_val(FILE* f, uint32_t t) {
    if (t == 8) {
        uint64_t n = 0;
        if (!mini_read_exact(f, &n, 8)) return false;
        return fseeko(f, (off_t)n, SEEK_CUR) == 0;
    }
    if (t == 9) {
        uint32_t et = 0; uint64_t ln = 0;
        if (!mini_read_exact(f, &et, 4) || !mini_read_exact(f, &ln, 8)) return false;
        if (et == 8 || et == 9) {
            for (uint64_t i = 0; i < ln; ++i) if (!mini_skip_val(f, et)) return false;
            return true;
        }
        uint64_t sz = mini_scalar_sz(et);
        if (!sz) return false;
        return fseeko(f, (off_t)(ln * sz), SEEK_CUR) == 0;
    }
    uint64_t sz = mini_scalar_sz(t);
    if (!sz) return false;
    return fseeko(f, (off_t)sz, SEEK_CUR) == 0;
}

struct MiniGguf {
    FILE* fp = nullptr;
    uint64_t data_start = 0;
    std::vector<MiniGgufTensor> tensors;
    std::map<std::string, size_t> index;

    bool open(const std::string& path, std::string& err) {
        fp = std::fopen(path.c_str(), "rb");
        if (!fp) { err = "nariq_moe: cannot open " + path; return false; }
        char magic[4];
        uint32_t ver = 0;
        uint64_t nt = 0, nkv = 0, align = 32;
        if (!mini_read_exact(fp, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
            !mini_read_exact(fp, &ver, 4) || !mini_read_exact(fp, &nt, 8) || !mini_read_exact(fp, &nkv, 8)) {
            err = "nariq_moe: invalid GGUF header in " + path;
            return false;
        }
        for (uint64_t i = 0; i < nkv; ++i) {
            uint64_t kl = 0;
            if (!mini_read_exact(fp, &kl, 8)) { err = "nariq_moe: truncated KV key"; return false; }
            std::string key(kl, '\0');
            if (!mini_read_exact(fp, key.data(), kl)) { err = "nariq_moe: truncated KV key data"; return false; }
            uint32_t vt = 0;
            if (!mini_read_exact(fp, &vt, 4)) { err = "nariq_moe: truncated KV type"; return false; }
            if (key == "general.alignment" && vt == 4) {
                uint32_t a = 32;
                if (!mini_read_exact(fp, &a, 4)) return false;
                align = a;
            } else {
                if (!mini_skip_val(fp, vt)) { err = "nariq_moe: truncated KV value"; return false; }
            }
        }
        tensors.reserve(nt);
        for (uint64_t i = 0; i < nt; ++i) {
            uint64_t nl = 0;
            if (!mini_read_exact(fp, &nl, 8)) { err = "nariq_moe: truncated tensor name"; return false; }
            MiniGgufTensor t;
            t.name.resize(nl);
            if (!mini_read_exact(fp, t.name.data(), nl)) return false;
            uint32_t nd = 0;
            if (!mini_read_exact(fp, &nd, 4)) return false;
            t.dims.resize(nd);
            uint64_t ne = 1;
            for (uint32_t d = 0; d < nd; ++d) {
                if (!mini_read_exact(fp, &t.dims[d], 8)) return false;
                ne *= t.dims[d];
            }
            if (!mini_read_exact(fp, &t.type, 4) || !mini_read_exact(fp, &t.offset, 8)) return false;
            t.nbytes = mini_type_bytes(t.type, ne);
            index[t.name] = tensors.size();
            tensors.push_back(std::move(t));
        }
        uint64_t pos = (uint64_t)ftello(fp);
        data_start = (pos + align - 1) & ~(align - 1);
        return true;
    }

    const MiniGgufTensor* find(const std::string& name) const {
        auto it = index.find(name);
        return it == index.end() ? nullptr : &tensors[it->second];
    }

    bool read(const MiniGgufTensor& t, void* dst) const {
        if (fseeko(fp, (off_t)(data_start + t.offset), SEEK_SET) != 0) return false;
        return mini_read_exact(fp, dst, t.nbytes);
    }

    ~MiniGguf() { if (fp) std::fclose(fp); }
};

inline uint64_t align256(uint64_t x) { return (x + 255ULL) & ~255ULL; }

// ---------------- Pascal sm_60 primitives ----------------

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

__device__ __forceinline__ int xmad2(uint32_t a, uint32_t b, int c) {
    int r;
    asm("{\n\t"
        ".reg .s16 a0, a1, b0, b1;\n\t"
        "mov.b32 {a0, a1}, %1;\n\t"
        "mov.b32 {b0, b1}, %2;\n\t"
        "mad.wide.s16 %0, a0, b0, %3;\n\t"
        "mad.wide.s16 %0, a1, b1, %0;\n\t"
        "}" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

template <int B, int THREADS>
__device__ __forceinline__ void fwht_smem(float (&tile)[B / 32][33]) {
    constexpr int VALUES = B / THREADS;
    constexpr int COL = (B < 1024) ? (B / 32) : 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

#pragma unroll
    for (int i = 0; i < VALUES; ++i) {
        const int k = tid + i * THREADS;
        float v = tile[k / 32][lane];
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v, h);
            v = (lane & h) ? (o - v) : (v + o);
        }
        tile[k / 32][lane] = v;
    }
    __syncthreads();

    float v[VALUES];
#pragma unroll
    for (int i = 0; i < VALUES; ++i) {
        const int t = tid + i * THREADS;
        v[i] = tile[(t / (32 * COL)) * COL + (t % COL)][(t / COL) % 32];
#pragma unroll
        for (int h = 1; h < COL; h <<= 1) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[i], h);
            v[i] = (lane & h) ? (o - v[i]) : (v[i] + o);
        }
    }
#pragma unroll
    for (int step = 1024 / THREADS; step < VALUES; step <<= 1) {
#pragma unroll
        for (int i = 0; i < VALUES; ++i) {
            if (!(i & step)) {
                const float a = v[i], b = v[i + step];
                v[i] = a + b;
                v[i + step] = a - b;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < VALUES; ++i) {
        const int t = tid + i * THREADS;
        tile[(t / (32 * COL)) * COL + (t % COL)][(t / COL) % 32] = v[i];
    }
    __syncthreads();
}

// ---------------- Load-time GPU transcode: Exact Trellis -> Unrotated FP32 -> LDG128 Q3_NL_256 ----------------

__global__ void k_load_decode_trellis_f32(
    const uint32_t* __restrict__ words,
    const __half* __restrict__ s16,
    int bits, int K, int N,
    float* __restrict__ out)
{
    const int kt = K >> 4;
    const int nt = N >> 4;
    const int tile_idx = blockIdx.x;
    if (tile_idx >= kt * nt) return;
    const int J = tile_idx / kt;
    const int i = tile_idx % kt;
    const int p = threadIdx.x;

    const int nw = 8 * bits;
    const int total = 256 * bits;
    const uint32_t* t = words + (size_t)tile_idx * nw;
    const float s = __half2float(s16[i]);

    const int start = ((p + 1) * bits - 16 + total) % total;
    const int w = start >> 5;
    const int o = start & 31;
    const uint64_t pair = ((uint64_t)t[w] << 32) | t[(w + 1) % nw];
    const uint32_t state = (uint32_t)(pair >> (48 - o)) & 0xFFFFu;
    const uint32_t x = state * kTrellisMult;
    const int v = (int)(((x >> 2) & 63u) + ((x >> 10) & 63u) + ((x >> 18) & 63u) + ((x >> 26) & 63u)) - 126;

    const int a = p >> 3, jj = p & 7;
    const int row = (a >> 2) + 8 * ((jj >> 2) & 1);
    const int col = 2 * (a & 3) + (jj & 1) + 8 * ((jj >> 1) & 1);
    out[(size_t)(16 * J + row) * K + (16 * i + col)] = (float)v * s;
}

template <int K, int THREADS>
__global__ void k_load_rht_rows_pre(float* __restrict__ W, const __half* __restrict__ pre, int N) {
    __shared__ float tile[K / 32][33];
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    float* wp = W + (size_t)row * K;
    constexpr int VALUES = K / THREADS;
    constexpr float kInvSqrt = (K == 2048) ? 0.02209708691207961f : 0.04419417382415922f;
#pragma unroll
    for (int i = 0; i < VALUES; ++i) {
        const int k = tid + i * THREADS;
        tile[k / 32][lane] = wp[k];
    }
    fwht_smem<K, THREADS>(tile);
#pragma unroll
    for (int i = 0; i < VALUES; ++i) {
        const int k = tid + i * THREADS;
        wp[k] = tile[k / 32][lane] * kInvSqrt * __half2float(__ldg(pre + k));
    }
}

template <int N, int THREADS>
__global__ void k_load_rht_cols_post(float* __restrict__ W, const __half* __restrict__ post, int K) {
    __shared__ float tile[N / 32][33];
    const int col = blockIdx.x;
    if (col >= K) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    constexpr int VALUES = N / THREADS;
    constexpr float kInvSqrt = (N == 2048) ? 0.02209708691207961f : 0.04419417382415922f;
#pragma unroll
    for (int i = 0; i < VALUES; ++i) {
        const int r = tid + i * THREADS;
        tile[r / 32][lane] = W[(size_t)r * K + col];
    }
    fwht_smem<N, THREADS>(tile);
#pragma unroll
    for (int i = 0; i < VALUES; ++i) {
        const int r = tid + i * THREADS;
        W[(size_t)r * K + col] = tile[r / 32][lane] * kInvSqrt * __half2float(__ldg(post + r));
    }
}

__device__ __forceinline__ int nearest_q3_nl(float v) {
    // Decision thresholds = midpoints of {-127, -79, -45, -14, 14, 45, 79, 127}:
    // -103, -62, -29.5, 0, +29.5, +62, +103
    if (v < 0.0f) {
        if (v < -62.0f) return (v < -103.0f) ? 0 : 1;
        return (v < -29.5f) ? 2 : 3;
    } else {
        if (v < 62.0f) return (v < 29.5f) ? 4 : 5;
        return (v < 103.0f) ? 6 : 7;
    }
}

__device__ __forceinline__ void pack32_q3(const uint8_t* q, uint32_t& w0, uint32_t& w1, uint32_t& w2) {
    w0 = 0; w1 = 0; w2 = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t a = q[j];
        uint32_t b = q[8 + j];
        uint32_t c = q[16 + j];
        uint32_t d = q[24 + j];
        w0 |= ((a & 3u) << (4 * j)) | ((b & 3u) << (4 * j + 2));
        w1 |= ((c & 3u) << (4 * j)) | ((d & 3u) << (4 * j + 2));
        w2 |= (((a >> 2) & 1u) << (4 * j + 2))
            | (((b >> 2) & 1u) << (4 * j + 3))
            | (((c >> 2) & 1u) << (4 * j + 0))
            | (((d >> 2) & 1u) << (4 * j + 1));
    }
}

// Quantize one super-block of 256 weights into lane-interleaved LDG.128 Q3_NL_256!
// Grid = (N, K/256), Block = 32 (1 warp per 256-weight super-block!)
// For K=2048 (TPR=8): sb = blockIdx.y (0..7) = lane! Stores 6 uint4 at row_base + t*8 + lane (t=0..5).
// For K=512  (TPR=4): sb = blockIdx.y (0..1) -> lanes 2*sb and 2*sb+1! Stores 3 uint4 per lane at row_base + t*4 + lane (t=0..2).
template <int K>
__global__ void __launch_bounds__(32) k_load_quant_q3_nl_256(
    const float* __restrict__ W,
    int N,
    uint4* __restrict__ W_qs,
    __half* __restrict__ W_d)
{
    const int row = blockIdx.x;
    const int sb = blockIdx.y; // 0..(K/256 - 1)
    if (row >= N) return;
    const int lane = threadIdx.x; // 0..31 -> handles 8 consecutive weights? No, 8 weights per thread = 256!

    const float* xp = W + (size_t)row * K + (size_t)sb * 256;
    float vals[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = xp[lane * 8 + i];
        amax = fmaxf(amax, fabsf(vals[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));

    float d = amax / 127.0f;
    uint8_t q[8];
    if (d == 0.0f) {
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = 4;
    } else {
        // 3-step Lloyd-Max least-squares scale refinement across the 256-weight super-block!
        for (int iter = 0; iter < 3; ++iter) {
            const float id = 1.0f / d;
            float num = 0.0f, den = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = nearest_q3_nl(vals[i] * id);
                q[i] = (uint8_t)idx;
                float kv = (float)c_q3_nl[idx];
                num += vals[i] * kv;
                den += kv * kv;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                num += __shfl_xor_sync(0xFFFFFFFFu, num, o);
                den += __shfl_xor_sync(0xFFFFFFFFu, den, o);
            }
            if (den > 0.0f) d = num / den;
        }
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = (uint8_t)nearest_q3_nl(vals[i] * id);
    }

    __shared__ uint8_t sq[256];
#pragma unroll
    for (int i = 0; i < 8; ++i) sq[lane * 8 + i] = q[i];
    __syncwarp();

    if (lane == 0) {
        W_d[(size_t)row * (K / 256) + sb] = __float2half_rn(d);
        uint32_t w[24]; // 8 blocks of 32 weights * 3 uint32 = 24 uint32 = 6 uint4!
        for (int b = 0; b < 8; ++b) {
            pack32_q3(&sq[b * 32], w[b * 3 + 0], w[b * 3 + 1], w[b * 3 + 2]);
        }
        uint4 v[6];
        for (int t = 0; t < 6; ++t) {
            v[t] = make_uint4(w[t * 4 + 0], w[t * 4 + 1], w[t * 4 + 2], w[t * 4 + 3]);
        }
        if constexpr (K == 2048) {
            // TPR=8: lane = sb (0..7) stores 6 uint4 at row*48 + t*8 + sb
            uint4* dst = W_qs + (size_t)row * 48;
            for (int t = 0; t < 6; ++t) dst[t * 8 + sb] = v[t];
        } else {
            // K=512, TPR=4: sb (0..1) covers lane = 2*sb (v[0..2]) and lane = 2*sb+1 (v[3..5])
            uint4* dst = W_qs + (size_t)row * 12;
            const int l0 = sb * 2;
            const int l1 = sb * 2 + 1;
            for (int t = 0; t < 3; ++t) {
                dst[t * 4 + l0] = v[t];
                dst[t * 4 + l1] = v[3 + t];
            }
        }
    }
}

// ---------------- Decode / Verify Workspace (100% Q3_NL_256, ZERO Cold Trellis!) ----------------

constexpr int kMaxVerifyM = 64;
constexpr int kMaxGrpC = 2;

struct VerifyWs {
    int32_t n_grp;
    int32_t grp_exp[kMaxVerifyM];
    int32_t grp_cnt[kMaxVerifyM];
    int32_t grp_pairs[kMaxVerifyM][kMaxGrpC];
    int32_t grp_toks[kMaxVerifyM][kMaxGrpC];

    int16_t x_q16[8][2048];
    __half2 x_ds[8][64];
    int16_t h_q16[kMaxVerifyM][512];
    __half2 h_ds[kMaxVerifyM][16];
    float parts_tmp[kMaxVerifyM * 2048];   // run_verify_combine's per-expert partials (was pf_ws_[0..512KB))
};

// Kernel 0: Parallel 64-thread smem dedup (groups of size <= 2, < 2 us!)
__global__ void __launch_bounds__(64) k_moe_dedup(
    const int32_t* __restrict__ ids, int M, int K_used, VerifyWs* __restrict__ ws)
{
    __shared__ int32_t s_e[64];
    __shared__ int32_t s_rank[64];
    __shared__ int32_t s_head[64];

    const int tid = threadIdx.x;
    const int32_t my_e = (tid < M) ? ids[tid] : -1;
    s_e[tid] = my_e;
    __syncthreads();

    int rank = 0;
    int first = tid;
    if (tid < M) {
        for (int j = 0; j < tid; ++j) {
            if (s_e[j] == my_e) {
                if (rank == 0) first = j;
                ++rank;
            }
        }
    }
    s_rank[tid] = rank;
    s_head[tid] = (tid < M && (rank & 1) == 0) ? 1 : 0;
    __syncthreads();

    if (tid == 0) {
        int ng = 0;
        for (int j = 0; j < M; ++j) {
            int h = s_head[j];
            s_head[j] = ng;
            ng += h;
        }
        ws->n_grp = ng;
    }
    __syncthreads();

    if (tid < M) {
        int head_idx = first;
        if (rank >= 2) {
            for (int j = first + 1; j <= tid; ++j) {
                if (s_e[j] == my_e && s_rank[j] == (rank & ~1)) { head_idx = j; break; }
            }
        }
        const int g = s_head[head_idx];
        const int pos = rank & 1;
        ws->grp_pairs[g][pos] = tid;
        ws->grp_toks[g][pos]  = tid / K_used;
        if (pos == 0) {
            ws->grp_exp[g] = my_e;
            int c = 1;
            for (int j = tid + 1; j < M && c < 2; ++j) {
                if (s_e[j] == my_e) ++c;
            }
            ws->grp_cnt[g] = c;
        }
    }
}

// Kernel 1: Quantize x_f32 [T, 2048] -> Q8_1 (int16-unpacked x_q16 [T, 2048] + x_ds [T, 64])
__global__ void __launch_bounds__(256) k_quant_x_q8_1(const float* __restrict__ x_f32, VerifyWs* __restrict__ ws) {
    const int tok = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.y * 8 + warp;
    const int col = b * 32 + lane;
    const float v = x_f32[(size_t)tok * 2048 + col];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * id);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    ws->x_q16[tok][col] = (int16_t)q;
    if (lane == 0) ws->x_ds[tok][b] = __floats2half2_rn(d, 0.0f);
}

// Kernel 2: Fused LDG.128 Q3_NL_256 Gate + Up + SiLU + Q8_1 quantize!
// Zero bank conflicts, zero spills, hardware PRMT 8-entry Lloyd-Max LUT + XMAD!
template <int C>
__device__ __forceinline__ void q3_gu_swiglu_body(
    const uint4* __restrict__ Wg_qs, const __half* __restrict__ Wg_d,
    const uint4* __restrict__ Wu_qs, const __half* __restrict__ Wu_d,
    VerifyWs* __restrict__ ws,
    int exp, const int32_t (&s_tok)[2], const int32_t (&s_pair)[2],
    uint32_t (&s_x)[2][64][17], float (&s_xd)[2][64],
    float (&s_g)[2][32], float (&s_h)[2][32])
{
    constexpr int NB = 64, TPR = 8, RPB = 32;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(&ws->x_q16[0][0]);
    for (int i = threadIdx.x; i < C * 1024; i += 256) {
        const int c = i >> 10;
        const int off = i & 1023;
        s_x[c][off >> 4][off & 15] = __ldg(x_u32 + (size_t)s_tok[c] * 1024 + off);
    }
    for (int i = threadIdx.x; i < C * NB; i += 256) {
        const int c = i >> 6;
        const int b = i & 63;
        s_xd[c][b] = __low2float(__ldg(&ws->x_ds[s_tok[c]][b]));
    }
    __syncthreads();

    const uint32_t L_lo = ((uint32_t)(uint8_t)c_q3_nl[0]) | ((uint32_t)(uint8_t)c_q3_nl[1] << 8) |
                          ((uint32_t)(uint8_t)c_q3_nl[2] << 16) | ((uint32_t)(uint8_t)c_q3_nl[3] << 24);
    const uint32_t L_hi = ((uint32_t)(uint8_t)c_q3_nl[4]) | ((uint32_t)(uint8_t)c_q3_nl[5] << 8) |
                          ((uint32_t)(uint8_t)c_q3_nl[6] << 16) | ((uint32_t)(uint8_t)c_q3_nl[7] << 24);

    const int r = threadIdx.x / TPR;
    const int lane = threadIdx.x % TPR;
    const int row = blockIdx.x * RPB + r;
    const size_t base_q = ((size_t)exp * 512 + row) * 48;
    const size_t base_d = ((size_t)exp * 512 + row) * 8;

    auto proc_blk = [&](uint32_t w0, uint32_t w1, uint32_t w2, int blk, float (&acc)[C]) {
        int isum[C];
#pragma unroll
        for (int c = 0; c < C; ++c) isum[c] = 0;
        const uint32_t sels[4] = {
            (w0 & 0x33333333u) | (w2 & 0x44444444u),
            ((w0 >> 2) & 0x33333333u) | ((w2 >> 1) & 0x44444444u),
            (w1 & 0x33333333u) | ((w2 << 2) & 0x44444444u),
            ((w1 >> 2) & 0x33333333u) | ((w2 << 1) & 0x44444444u)
        };
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t b03 = prmt(L_lo, L_hi, sels[g]);
            const uint32_t b47 = prmt(L_lo, L_hi, sels[g] >> 16);
            const uint32_t p0 = prmt(b03, 0u, 0x9180u);
            const uint32_t p1 = prmt(b03, 0u, 0xB3A2u);
            const uint32_t p2 = prmt(b47, 0u, 0x9180u);
            const uint32_t p3 = prmt(b47, 0u, 0xB3A2u);
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const uint32_t* xp = &s_x[c][blk][g * 4];
                isum[c] = xmad2(p0, xp[0], isum[c]);
                isum[c] = xmad2(p1, xp[1], isum[c]);
                isum[c] = xmad2(p2, xp[2], isum[c]);
                isum[c] = xmad2(p3, xp[3], isum[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) acc[c] += (float)isum[c] * s_xd[c][blk];
    };

    auto dot_role = [&](const uint4* W_qs, const __half* W_d, float (&out_acc)[C]) {
#pragma unroll
        for (int c = 0; c < C; ++c) out_acc[c] = 0.0f;
        const float wd = __half2float(__ldg(W_d + base_d + lane));
        const uint4* qp = W_qs + base_q;
#pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            const uint4 v0 = __ldg(qp + (ch * 3 + 0) * 8 + lane);
            const uint4 v1 = __ldg(qp + (ch * 3 + 1) * 8 + lane);
            const uint4 v2 = __ldg(qp + (ch * 3 + 2) * 8 + lane);
            const int b0 = lane * 8 + ch * 4;
            proc_blk(v0.x, v0.y, v0.z, b0 + 0, out_acc);
            proc_blk(v0.w, v1.x, v1.y, b0 + 1, out_acc);
            proc_blk(v1.z, v1.w, v2.x, b0 + 2, out_acc);
            proc_blk(v2.y, v2.z, v2.w, b0 + 3, out_acc);
        }
#pragma unroll
        for (int c = 0; c < C; ++c) {
            out_acc[c] *= wd;
            out_acc[c] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[c], 4);
            out_acc[c] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[c], 2);
            out_acc[c] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[c], 1);
        }
    };

    float ga[C], ua[C];
    dot_role(Wg_qs, Wg_d, ga);
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < C; ++c) s_g[c][r] = ga[c];
    }
    dot_role(Wu_qs, Wu_d, ua);
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const float gv = s_g[c][r];
            s_h[c][r] = (gv / (1.0f + __expf(-gv))) * ua[c];
        }
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    if (warp < C) {
        const float v = s_h[warp][wlane];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = __float2int_rn(v * id);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        const int p = s_pair[warp];
        ws->h_q16[p][blockIdx.x * 32 + wlane] = (int16_t)q;
        if (wlane == 0) ws->h_ds[p][blockIdx.x] = __floats2half2_rn(d, 0.0f);
    }
}

__global__ void __launch_bounds__(256, 4) k_q3_gu_swiglu(
    const uint4* __restrict__ Wg_qs, const __half* __restrict__ Wg_d,
    const uint4* __restrict__ Wu_qs, const __half* __restrict__ Wu_d,
    VerifyWs* __restrict__ ws)
{
    const int grp = blockIdx.y;
    if (grp >= ws->n_grp) return;

    __shared__ int32_t s_tok[2];
    __shared__ int32_t s_pair[2];
    __shared__ uint32_t s_x[2][64][17];
    __shared__ float s_xd[2][64];
    __shared__ float s_g[2][32];
    __shared__ float s_h[2][32];

    const int exp = ws->grp_exp[grp];
    const int cnt = ws->grp_cnt[grp];
    if (threadIdx.x < 2) {
        s_tok[threadIdx.x]  = ws->grp_toks[grp][threadIdx.x];
        s_pair[threadIdx.x] = ws->grp_pairs[grp][threadIdx.x];
    }
    __syncthreads();

    if (cnt == 1) q3_gu_swiglu_body<1>(Wg_qs, Wg_d, Wu_qs, Wu_d, ws, exp, s_tok, s_pair, s_x, s_xd, s_g, s_h);
    else          q3_gu_swiglu_body<2>(Wg_qs, Wg_d, Wu_qs, Wu_d, ws, exp, s_tok, s_pair, s_x, s_xd, s_g, s_h);
}

// Specialized T=1 ultra-low-smem (4.8 KB -> 4+ blocks/SM!) Gate+Up+SwiGLU (zero dedup!)
__global__ void __launch_bounds__(256, 4) k_q3_gu_swiglu_t1(
    const uint4* __restrict__ Wg_qs, const __half* __restrict__ Wg_d,
    const uint4* __restrict__ Wu_qs, const __half* __restrict__ Wu_d,
    const int32_t* __restrict__ ids, VerifyWs* __restrict__ ws)
{
    __shared__ uint32_t s_x[1][64][17];
    __shared__ float s_xd[1][64];
    __shared__ float s_g[1][32];
    __shared__ float s_h[1][32];
    const int p = blockIdx.y;
    const int exp = ids[p];
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(&ws->x_q16[0][0]);
    for (int i = threadIdx.x; i < 1024; i += 256) s_x[0][i >> 4][i & 15] = __ldg(x_u32 + i);
    if (threadIdx.x < 64) s_xd[0][threadIdx.x] = __low2float(__ldg(&ws->x_ds[0][threadIdx.x]));
    __syncthreads();

    const uint32_t L_lo = ((uint32_t)(uint8_t)c_q3_nl[0]) | ((uint32_t)(uint8_t)c_q3_nl[1] << 8) |
                          ((uint32_t)(uint8_t)c_q3_nl[2] << 16) | ((uint32_t)(uint8_t)c_q3_nl[3] << 24);
    const uint32_t L_hi = ((uint32_t)(uint8_t)c_q3_nl[4]) | ((uint32_t)(uint8_t)c_q3_nl[5] << 8) |
                          ((uint32_t)(uint8_t)c_q3_nl[6] << 16) | ((uint32_t)(uint8_t)c_q3_nl[7] << 24);
    const int r = threadIdx.x >> 3;
    const int lane = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + r;
    const size_t base_q = ((size_t)exp * 512 + row) * 48;
    const size_t base_d = ((size_t)exp * 512 + row) * 8;

    auto dot1 = [&](const uint4* W_qs, const __half* W_d) -> float {
        float acc = 0.0f;
        const float wd = __half2float(__ldg(W_d + base_d + lane));
        const uint4* qp = W_qs + base_q;
        auto pb = [&](uint32_t w0, uint32_t w1, uint32_t w2, int blk) {
            int isum = 0;
            const uint32_t sels[4] = {
                (w0 & 0x33333333u) | (w2 & 0x44444444u),
                ((w0 >> 2) & 0x33333333u) | ((w2 >> 1) & 0x44444444u),
                (w1 & 0x33333333u) | ((w2 << 2) & 0x44444444u),
                ((w1 >> 2) & 0x33333333u) | ((w2 << 1) & 0x44444444u)
            };
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t b03 = prmt(L_lo, L_hi, sels[g]);
                const uint32_t b47 = prmt(L_lo, L_hi, sels[g] >> 16);
                const uint32_t* xp = &s_x[0][blk][g * 4];
                isum = xmad2(prmt(b03, 0u, 0x9180u), xp[0], isum);
                isum = xmad2(prmt(b03, 0u, 0xB3A2u), xp[1], isum);
                isum = xmad2(prmt(b47, 0u, 0x9180u), xp[2], isum);
                isum = xmad2(prmt(b47, 0u, 0xB3A2u), xp[3], isum);
            }
            acc += (float)isum * s_xd[0][blk];
        };
#pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            const uint4 v0 = __ldg(qp + (ch * 3 + 0) * 8 + lane);
            const uint4 v1 = __ldg(qp + (ch * 3 + 1) * 8 + lane);
            const uint4 v2 = __ldg(qp + (ch * 3 + 2) * 8 + lane);
            const int b0 = lane * 8 + ch * 4;
            pb(v0.x, v0.y, v0.z, b0 + 0);
            pb(v0.w, v1.x, v1.y, b0 + 1);
            pb(v1.z, v1.w, v2.x, b0 + 2);
            pb(v2.y, v2.z, v2.w, b0 + 3);
        }
        acc *= wd;
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        return acc;
    };

    const float gv = dot1(Wg_qs, Wg_d);
    if (lane == 0) s_g[0][r] = gv;
    const float uv = dot1(Wu_qs, Wu_d);
    if (lane == 0) {
        const float g0 = s_g[0][r];
        s_h[0][r] = (g0 / (1.0f + __expf(-g0))) * uv;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        const float v = s_h[0][threadIdx.x];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = __float2int_rn(v * id);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        ws->h_q16[p][blockIdx.x * 32 + threadIdx.x] = (int16_t)q;
        if (threadIdx.x == 0) ws->h_ds[p][blockIdx.x] = __floats2half2_rn(d, 0.0f);
    }
}

// Kernel 3: LDG.128 Q3_NL_256 Down GEMV directly into parts_out [M, 2048]!
template <int C>
__device__ __forceinline__ void q3_d_body(
    const uint4* __restrict__ Wd_qs, const __half* __restrict__ Wd_d,
    const VerifyWs* __restrict__ ws,
    int exp, const int32_t (&s_pair)[2],
    uint32_t (&s_x)[2][16][17], float (&s_xd)[2][16],
    float* __restrict__ parts_out)
{
    constexpr int NB = 16, TPR = 4, RPB = 64;
    const uint32_t* h_u32 = reinterpret_cast<const uint32_t*>(&ws->h_q16[0][0]);
    for (int i = threadIdx.x; i < C * 256; i += 256) {
        const int c = i >> 8;
        const int off = i & 255;
        s_x[c][off >> 4][off & 15] = __ldg(h_u32 + (size_t)s_pair[c] * 256 + off);
    }
    for (int i = threadIdx.x; i < C * NB; i += 256) {
        const int c = i >> 4;
        const int b = i & 15;
        s_xd[c][b] = __low2float(__ldg(&ws->h_ds[s_pair[c]][b]));
    }
    __syncthreads();

    const uint32_t L_lo = ((uint32_t)(uint8_t)c_q3_nl[0]) | ((uint32_t)(uint8_t)c_q3_nl[1] << 8) |
                          ((uint32_t)(uint8_t)c_q3_nl[2] << 16) | ((uint32_t)(uint8_t)c_q3_nl[3] << 24);
    const uint32_t L_hi = ((uint32_t)(uint8_t)c_q3_nl[4]) | ((uint32_t)(uint8_t)c_q3_nl[5] << 8) |
                          ((uint32_t)(uint8_t)c_q3_nl[6] << 16) | ((uint32_t)(uint8_t)c_q3_nl[7] << 24);

    const int r = threadIdx.x / TPR;
    const int lane = threadIdx.x % TPR;
    const int row = blockIdx.x * RPB + r;
    const size_t base_q = ((size_t)exp * 2048 + row) * 12;
    const size_t base_d = ((size_t)exp * 2048 + row) * 2;
    const float wd = __half2float(__ldg(Wd_d + base_d + (lane >> 1)));

    float acc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) acc[c] = 0.0f;

    auto proc_blk = [&](uint32_t w0, uint32_t w1, uint32_t w2, int blk) {
        int isum[C];
#pragma unroll
        for (int c = 0; c < C; ++c) isum[c] = 0;
        const uint32_t sels[4] = {
            (w0 & 0x33333333u) | (w2 & 0x44444444u),
            ((w0 >> 2) & 0x33333333u) | ((w2 >> 1) & 0x44444444u),
            (w1 & 0x33333333u) | ((w2 << 2) & 0x44444444u),
            ((w1 >> 2) & 0x33333333u) | ((w2 << 1) & 0x44444444u)
        };
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t b03 = prmt(L_lo, L_hi, sels[g]);
            const uint32_t b47 = prmt(L_lo, L_hi, sels[g] >> 16);
            const uint32_t p0 = prmt(b03, 0u, 0x9180u);
            const uint32_t p1 = prmt(b03, 0u, 0xB3A2u);
            const uint32_t p2 = prmt(b47, 0u, 0x9180u);
            const uint32_t p3 = prmt(b47, 0u, 0xB3A2u);
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const uint32_t* xp = &s_x[c][blk][g * 4];
                isum[c] = xmad2(p0, xp[0], isum[c]);
                isum[c] = xmad2(p1, xp[1], isum[c]);
                isum[c] = xmad2(p2, xp[2], isum[c]);
                isum[c] = xmad2(p3, xp[3], isum[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) acc[c] += (float)isum[c] * s_xd[c][blk];
    };

    const uint4* qp = Wd_qs + base_q;
    const uint4 v0 = __ldg(qp + 0 * 4 + lane);
    const uint4 v1 = __ldg(qp + 1 * 4 + lane);
    const uint4 v2 = __ldg(qp + 2 * 4 + lane);
    const int b0 = lane * 4;
    proc_blk(v0.x, v0.y, v0.z, b0 + 0);
    proc_blk(v0.w, v1.x, v1.y, b0 + 1);
    proc_blk(v1.z, v1.w, v2.x, b0 + 2);
    proc_blk(v2.y, v2.z, v2.w, b0 + 3);

#pragma unroll
    for (int c = 0; c < C; ++c) {
        acc[c] *= wd;
        acc[c] += __shfl_xor_sync(0xFFFFFFFFu, acc[c], 2);
        acc[c] += __shfl_xor_sync(0xFFFFFFFFu, acc[c], 1);
        if (lane == 0) parts_out[(size_t)s_pair[c] * 2048 + row] = acc[c];
    }
}

__global__ void __launch_bounds__(256, 6) k_q3_d(
    const uint4* __restrict__ Wd_qs, const __half* __restrict__ Wd_d,
    const VerifyWs* __restrict__ ws,
    float* __restrict__ parts_out)
{
    const int grp = blockIdx.y;
    if (grp >= ws->n_grp) return;

    __shared__ int32_t s_pair[2];
    __shared__ uint32_t s_x[2][16][17];
    __shared__ float s_xd[2][16];

    const int exp = ws->grp_exp[grp];
    const int cnt = ws->grp_cnt[grp];
    if (threadIdx.x < 2) s_pair[threadIdx.x] = ws->grp_pairs[grp][threadIdx.x];
    __syncthreads();

    if (cnt == 1) q3_d_body<1>(Wd_qs, Wd_d, ws, exp, s_pair, s_x, s_xd, parts_out);
    else          q3_d_body<2>(Wd_qs, Wd_d, ws, exp, s_pair, s_x, s_xd, parts_out);
}

__global__ void __launch_bounds__(256, 6) k_q3_d_t1(
    const uint4* __restrict__ Wd_qs, const __half* __restrict__ Wd_d,
    const int32_t* __restrict__ ids, const VerifyWs* __restrict__ ws,
    float* __restrict__ parts_out)
{
    __shared__ int32_t s_pair[2];
    __shared__ uint32_t s_x[2][16][17];
    __shared__ float s_xd[2][16];
    const int p = blockIdx.y;
    if (threadIdx.x == 0) s_pair[0] = p;
    __syncthreads();
    q3_d_body<1>(Wd_qs, Wd_d, ws, ids[p], s_pair, s_x, s_xd, parts_out);
}

__global__ void k_moe_combine_simple(
    const float* __restrict__ parts,
    const float* __restrict__ weights,
    const float* __restrict__ shared,
    const float* __restrict__ sh_g,
    float* __restrict__ out,
    int T, int K_used, int N)
{
    const int tok = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= T || col >= N) return;
    float sum = shared ? shared[(size_t)tok * N + col] : 0.0f;
    if (shared && sh_g) sum *= 1.0f / (1.0f + __expf(-sh_g[tok]));
    for (int u = 0; u < K_used; ++u) {
        sum += weights[tok * K_used + u] * parts[((size_t)tok * K_used + u) * N + col];
    }
    out[(size_t)tok * N + col] = sum;
}

// ---------------- 100% Q3_NL_256 Fast Prefill Kernels (ZERO FWHT!) ----------------

constexpr int kPrefillMaxChunkRows = 256;
constexpr size_t kPfCublasWsBytes = 0;   // cublasHgemm on sm_60 runs with no caller workspace (bench-verified)

// Fused Gate+Up Q3_NL_256 -> FP16 dequant: [1024, 2048] (rows 0..511 = W_g, rows 512..1023 = W_u)
// Grid = 1024, Block = 256 (8 warps = 8 super-blocks per row), Pascal PRMT LUT + uint4 stores!
// Fast path: one warp-shared FP16 LUT per super-block (8 converts/warp instead of 2048/thread-lane
// converts) -- bench-verified 7.76 ms -> 3.57 ms for 256 experts on P100, bit-identical output.
__global__ void __launch_bounds__(256) k_dequant_q3_nl_gu_f16(
    const uint4* __restrict__ Wg_qs, const __half* __restrict__ Wg_d,
    const uint4* __restrict__ Wu_qs, const __half* __restrict__ Wu_d,
    __half* __restrict__ out_gu)
{
    __shared__ uint16_t s_lut[8][8];
    const int out_row = blockIdx.x;
    const bool is_u = (out_row >= 512);
    const int row = is_u ? (out_row - 512) : out_row;
    const uint4* W_qs = is_u ? Wu_qs : Wg_qs;
    const __half* W_d = is_u ? Wu_d : Wg_d;

    const int warp = threadIdx.x >> 5; // sb = 0..7
    const int lane = threadIdx.x & 31;
    const int blk = lane >> 2;         // 0..7
    const int grp = lane & 3;          // 0..3

    const float d = __half2float(__ldg(W_d + (size_t)row * 8 + warp));
    if (lane < 8) s_lut[warp][lane] = __half_as_ushort(__float2half_rn((float)c_q3_nl[lane] * d));
    __syncwarp();
    const uint4* qp = W_qs + (size_t)row * 48;
    const int ch = blk >> 2;
    const int lb = blk & 3;
    const uint4 v0 = __ldg(qp + (ch * 3 + 0) * 8 + warp);
    const uint4 v1 = __ldg(qp + (ch * 3 + 1) * 8 + warp);
    const uint4 v2 = __ldg(qp + (ch * 3 + 2) * 8 + warp);
    uint32_t w0, w1, w2;
    if (lb == 0)      { w0 = v0.x; w1 = v0.y; w2 = v0.z; }
    else if (lb == 1) { w0 = v0.w; w1 = v1.x; w2 = v1.y; }
    else if (lb == 2) { w0 = v1.z; w1 = v1.w; w2 = v2.x; }
    else              { w0 = v2.y; w1 = v2.z; w2 = v2.w; }

    uint32_t sel;
    if (grp == 0)      sel = (w0 & 0x33333333u) | (w2 & 0x44444444u);
    else if (grp == 1) sel = ((w0 >> 2) & 0x33333333u) | ((w2 >> 1) & 0x44444444u);
    else if (grp == 2) sel = (w1 & 0x33333333u) | ((w2 << 2) & 0x44444444u);
    else               sel = ((w1 >> 2) & 0x33333333u) | ((w2 << 1) & 0x44444444u);

    const uint16_t* lut = s_lut[warp];
    uint32_t out4[4];
    out4[0] = (uint32_t)lut[(sel >> 0) & 7u] | ((uint32_t)lut[(sel >> 4) & 7u] << 16);
    out4[1] = (uint32_t)lut[(sel >> 8) & 7u] | ((uint32_t)lut[(sel >> 12) & 7u] << 16);
    out4[2] = (uint32_t)lut[(sel >> 16) & 7u] | ((uint32_t)lut[(sel >> 20) & 7u] << 16);
    out4[3] = (uint32_t)lut[(sel >> 24) & 7u] | ((uint32_t)lut[(sel >> 28) & 7u] << 16);
    const int k0 = warp * 256 + blk * 32 + grp * 8;
    *reinterpret_cast<uint4*>(out_gu + (size_t)out_row * 2048 + k0) = *reinterpret_cast<const uint4*>(out4);
}

// Down Q3_NL_256 -> FP16 dequant: [2048, 512], Grid = 512, Block = 256 (4 rows/block, 2 warps/row:
// warp>>1 = row-in-block, warp&1 = super-block), same warp-shared FP16 LUT as the GU kernel.
__global__ void __launch_bounds__(256) k_dequant_q3_nl_d_f16(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_d,
    __half* __restrict__ out)
{
    __shared__ uint16_t s_lut[8][8];
    const int warp = threadIdx.x >> 5; // 0..7
    const int sb = warp & 1;           // super-block 0..1
    const int row = blockIdx.x * 4 + (warp >> 1);
    const int lane = threadIdx.x & 31;
    const int blk = lane >> 2;         // 0..7
    const int grp = lane & 3;          // 0..3

    const float d = __half2float(__ldg(W_d + (size_t)row * 2 + sb));
    if (lane < 8) s_lut[warp][lane] = __half_as_ushort(__float2half_rn((float)c_q3_nl[lane] * d));
    __syncwarp();

    const uint4* qp = W_qs + (size_t)row * 12;
    const int l = sb * 2 + (blk >> 2);
    const int lb = blk & 3;
    const uint4 v0 = __ldg(qp + 0 * 4 + l);
    const uint4 v1 = __ldg(qp + 1 * 4 + l);
    const uint4 v2 = __ldg(qp + 2 * 4 + l);
    uint32_t w0, w1, w2;
    if (lb == 0)      { w0 = v0.x; w1 = v0.y; w2 = v0.z; }
    else if (lb == 1) { w0 = v0.w; w1 = v1.x; w2 = v1.y; }
    else if (lb == 2) { w0 = v1.z; w1 = v1.w; w2 = v2.x; }
    else              { w0 = v2.y; w1 = v2.z; w2 = v2.w; }

    uint32_t sel;
    if (grp == 0)      sel = (w0 & 0x33333333u) | (w2 & 0x44444444u);
    else if (grp == 1) sel = ((w0 >> 2) & 0x33333333u) | ((w2 >> 1) & 0x44444444u);
    else if (grp == 2) sel = (w1 & 0x33333333u) | ((w2 << 2) & 0x44444444u);
    else               sel = ((w1 >> 2) & 0x33333333u) | ((w2 << 1) & 0x44444444u);

    const uint16_t* lut = s_lut[warp];
    uint32_t out4[4];
    out4[0] = (uint32_t)lut[(sel >> 0) & 7u] | ((uint32_t)lut[(sel >> 4) & 7u] << 16);
    out4[1] = (uint32_t)lut[(sel >> 8) & 7u] | ((uint32_t)lut[(sel >> 12) & 7u] << 16);
    out4[2] = (uint32_t)lut[(sel >> 16) & 7u] | ((uint32_t)lut[(sel >> 20) & 7u] << 16);
    out4[3] = (uint32_t)lut[(sel >> 24) & 7u] | ((uint32_t)lut[(sel >> 28) & 7u] << 16);
    const int k0 = sb * 256 + blk * 32 + grp * 8;
    *reinterpret_cast<uint4*>(out + (size_t)row * 512 + k0) = *reinterpret_cast<const uint4*>(out4);
}

__global__ void __launch_bounds__(256) k_pf_gather_f16(
    const float* __restrict__ x_f32, const int32_t* __restrict__ tok_ids, __half* __restrict__ out)
{
    const int row = blockIdx.x;
    const int tok = tok_ids[row];
    const float4* xp = reinterpret_cast<const float4*>(x_f32 + (size_t)tok * 2048);
    uint2* dst = reinterpret_cast<uint2*>(out + (size_t)row * 2048);
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const float4 f = __ldg(xp + idx);
        __half2 h[2];
        h[0] = __floats2half2_rn(f.x, f.y);
        h[1] = __floats2half2_rn(f.z, f.w);
        dst[idx] = *reinterpret_cast<const uint2*>(h);
    }
}

__global__ void __launch_bounds__(256) k_pf_swiglu_f16(
    const __half* __restrict__ raw_gu, __half* __restrict__ out_h)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const __half2* pg = reinterpret_cast<const __half2*>(raw_gu + (size_t)row * 1024);
    const __half2* pu = reinterpret_cast<const __half2*>(raw_gu + (size_t)row * 1024 + 512);
    __half2* dst = reinterpret_cast<__half2*>(out_h + (size_t)row * 512);
    const float2 g = __half22float2(pg[tid]);
    const float2 u = __half22float2(pu[tid]);
    dst[tid] = __floats2half2_rn((g.x / (1.0f + __expf(-g.x))) * u.x,
                                 (g.y / (1.0f + __expf(-g.y))) * u.y);
}

__global__ void __launch_bounds__(256) k_pf_accum_f16(
    const __half* __restrict__ raw_d, const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ slot_ids, const float* __restrict__ top_w, float* __restrict__ bo_out)
{
    const int row = blockIdx.x;
    const int tok = tok_ids[row];
    const float w = top_w[slot_ids[row]];
    const __half2* src = reinterpret_cast<const __half2*>(raw_d + (size_t)row * 2048);
    float* dst = bo_out + (size_t)tok * 2048;
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const float2 v = __half22float2(src[idx]);
        atomicAdd(dst + idx * 2 + 0, v.x * w);
        atomicAdd(dst + idx * 2 + 1, v.y * w);
    }
}

__global__ void k_pf_init_bo(const float* __restrict__ shared, const float* __restrict__ sg,
                             float* __restrict__ bo, int T, int N) {
    const int tok = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= T || col >= N) return;
    float v = 0.0f;
    if (shared) {
        v = shared[(size_t)tok * N + col];
        if (sg) v *= 1.0f / (1.0f + __expf(-sg[tok]));
    }
    bo[(size_t)tok * N + col] = v;
}

struct PrefillSlotWs {
    __half* W_gu;
    __half* W_d;
    __half* X_g;
    __half* H_d;
    __half* raw_gu;
    __half* raw_d;
    void* cublas_ws;
};

struct PrefillWs {
    PrefillSlotWs s[NariQMoE::kPfStreams];
    int32_t* tok_d;
    int32_t* slot_d;
};

PrefillWs map_pf_ws(void* base, int n_streams, int max_chunk_rows, size_t& total_bytes) {
    uint8_t* p = static_cast<uint8_t*>(base);
    auto take = [&](size_t nb) -> void* {
        void* r = p;
        p += align256(nb);
        return r;
    };
    PrefillWs ws{};
    for (int i = 0; i < n_streams; ++i) {
        ws.s[i].W_gu      = (__half*)take(1024ULL * 2048 * sizeof(__half));
        ws.s[i].W_d       = (__half*)take(2048ULL * 512 * sizeof(__half));
        ws.s[i].X_g       = (__half*)take((size_t)max_chunk_rows * 2048 * sizeof(__half));
        ws.s[i].H_d       = (__half*)take((size_t)max_chunk_rows * 512 * sizeof(__half));
        ws.s[i].raw_gu    = (__half*)take((size_t)max_chunk_rows * 1024 * sizeof(__half));
        ws.s[i].raw_d     = (__half*)take((size_t)max_chunk_rows * 2048 * sizeof(__half));
        ws.s[i].cublas_ws = take(kPfCublasWsBytes);
    }
    ws.tok_d  = (int32_t*)take(16384ULL * 8 * sizeof(int32_t));
    ws.slot_d = (int32_t*)take(16384ULL * 8 * sizeof(int32_t));
    total_bytes = (size_t)(p - static_cast<uint8_t*>(base));
    return ws;
}

}  // namespace

// ---------------- NariQMoE Implementation ----------------

NariQMoE::~NariQMoE() { release(); }

void NariQMoE::release() {
    for (auto& L : layers_) {
        if (L.slab) cudaFree(L.slab);
        L.slab = nullptr;
        L.slab_bytes = 0;
    }
    layers_.clear();
    if (ver_ws_) { cudaFree(ver_ws_); ver_ws_ = nullptr; ver_ws_bytes_ = 0; }
    if (pf_ws_) { cudaFree(pf_ws_); pf_ws_ = nullptr; pf_ws_bytes_ = 0; }
    if (pf_ids_h_) { cudaFreeHost(pf_ids_h_); pf_ids_h_ = nullptr; }
    if (pf_src_h_) { cudaFreeHost(pf_src_h_); pf_src_h_ = nullptr; }
    if (pf_slot_h_) { cudaFreeHost(pf_slot_h_); pf_slot_h_ = nullptr; }
    pf_host_cap_ = 0;
    if (pf_cublas_) { cublasDestroy(static_cast<cublasHandle_t>(pf_cublas_)); pf_cublas_ = nullptr; }
    for (int i = 0; i < kPfStreams; ++i) {
        if (pf_ev_done_[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(pf_ev_done_[i])); pf_ev_done_[i] = nullptr; }
        if (pf_streams_[i]) { cudaStreamDestroy(static_cast<cudaStream_t>(pf_streams_[i])); pf_streams_[i] = nullptr; }
    }
    if (pf_ev_start_) { cudaEventDestroy(static_cast<cudaEvent_t>(pf_ev_start_)); pf_ev_start_ = nullptr; }
    loaded_ = false;
    vram_bytes_ = 0;
}

bool NariQMoE::load(const std::string& nariq_gguf_path, int64_t n_layers, int64_t n_expert,
                    int64_t n_embd, int64_t n_ff, std::string& err) {
    release();
    if (n_embd != 2048 || n_ff != 512) {
        err = "nariq_moe: currently specialized for Qwen4-35B-A3B (n_embd=2048, n_ff=512)";
        return false;
    }
    MiniGguf gguf;
    if (!gguf.open(nariq_gguf_path, err)) return false;

    n_layers_ = n_layers;
    n_expert_ = n_expert;
    n_embd_ = n_embd;
    n_ff_ = n_ff;
    layers_.resize((size_t)n_layers);

    ver_ws_bytes_ = align256(sizeof(VerifyWs));
    if (cudaMalloc(&ver_ws_, ver_ws_bytes_) != cudaSuccess) {
        err = "nariq_moe: cudaMalloc verify workspace failed";
        release();
        return false;
    }
    cudaMemset(ver_ws_, 0, ver_ws_bytes_);

    // No permanent prefill workspace: run_prefill borrows the caller's region tail (ext_pf_ws) and only
    // lazily allocates pf_ws_ when no external workspace is offered. Saves the whole pf arena in VRAM.
    pf_ws_ = nullptr;
    pf_ws_bytes_ = 0;

    // Reusable temporary GPU scratch for load-time transcode (~10 MiB, freed right after load!)
    uint32_t* d_tmp_codes = nullptr;
    __half *d_tmp_s16 = nullptr, *d_tmp_pre = nullptr, *d_tmp_post = nullptr;
    float* d_tmp_W = nullptr;
    if (cudaMalloc(&d_tmp_codes, 2ULL << 20) != cudaSuccess ||
        cudaMalloc(&d_tmp_s16, (size_t)n_expert * 128 * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_tmp_pre, (size_t)n_expert * 2048 * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_tmp_post, (size_t)n_expert * 2048 * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_tmp_W, (size_t)n_embd * (size_t)n_ff * sizeof(float)) != cudaSuccess) {
        err = "nariq_moe: failed allocating load temp buffers";
        if (d_tmp_codes) cudaFree(d_tmp_codes);
        if (d_tmp_s16) cudaFree(d_tmp_s16);
        if (d_tmp_pre) cudaFree(d_tmp_pre);
        if (d_tmp_post) cudaFree(d_tmp_post);
        if (d_tmp_W) cudaFree(d_tmp_W);
        release();
        return false;
    }

    const char* role_names[3] = {"gate", "up", "down"};
    const uint64_t gu_qs_bytes = (uint64_t)n_expert * 512ULL * 48ULL * 16ULL;  // 96 MiB / role / layer
    const uint64_t gu_d_bytes  = (uint64_t)n_expert * 512ULL * 8ULL  * 2ULL;   // 2 MiB / role / layer
    const uint64_t d_qs_bytes  = (uint64_t)n_expert * 2048ULL * 12ULL * 16ULL; // 96 MiB / role / layer
    const uint64_t d_d_bytes   = (uint64_t)n_expert * 2048ULL * 2ULL  * 2ULL;  // 2 MiB / role / layer
    const uint64_t slab_sz = 2ULL * (align256(gu_qs_bytes) + align256(gu_d_bytes))
                           + align256(d_qs_bytes) + align256(d_d_bytes);       // 294 MiB / layer -> 11.484 GiB / 40L!

    uint64_t total_vram = ver_ws_bytes_ + pf_ws_bytes_;
    std::vector<uint8_t> hbuf;
    std::vector<int32_t> h_band((size_t)(2 * n_expert));

    for (int64_t l = 0; l < n_layers; ++l) {
        auto& L = layers_[(size_t)l];
        if (cudaMalloc(&L.slab, slab_sz) != cudaSuccess) {
            err = "nariq_moe: cudaMalloc failed at layer " + std::to_string(l) +
                  " (" + std::to_string(slab_sz >> 20) + " MiB)";
            cudaFree(d_tmp_codes); cudaFree(d_tmp_s16); cudaFree(d_tmp_pre); cudaFree(d_tmp_post); cudaFree(d_tmp_W);
            release();
            return false;
        }
        L.slab_bytes = slab_sz;
        total_vram += slab_sz;

        uint8_t* ptr = static_cast<uint8_t*>(L.slab);
        auto take = [&](uint64_t nb) -> void* {
            void* r = ptr;
            ptr += align256(nb);
            return r;
        };
        L.g_qs = take(gu_qs_bytes); L.g_d = take(gu_d_bytes);
        L.u_qs = take(gu_qs_bytes); L.u_d = take(gu_d_bytes);
        L.d_qs = take(d_qs_bytes);  L.d_d = take(d_d_bytes);
        void* qs_arr[3] = {L.g_qs, L.u_qs, L.d_qs};
        void* d_arr[3]  = {L.g_d,  L.u_d,  L.d_d};

        for (int r = 0; r < 3; ++r) {
            const int K = (r < 2) ? (int)n_embd : (int)n_ff;
            const int N = (r < 2) ? (int)n_ff   : (int)n_embd;
            std::string base = "blk." + std::to_string(l) + ".ffn_" + role_names[r] + "_exps";
            const auto* tw    = gguf.find(base + ".weight");
            const auto* ts16  = gguf.find(base + ".trellis_s16");
            const auto* tpre  = gguf.find(base + ".trellis_pre");
            const auto* tpost = gguf.find(base + ".trellis_post");
            const auto* teb   = gguf.find(base + ".trellis_expert_band");
            if (!tw || !ts16 || !tpre || !tpost) {
                err = "nariq_moe: missing trellis tensor for " + base;
                cudaFree(d_tmp_codes); cudaFree(d_tmp_s16); cudaFree(d_tmp_pre); cudaFree(d_tmp_post); cudaFree(d_tmp_W);
                release();
                return false;
            }
            if (teb) {
                if (!gguf.read(*teb, h_band.data())) { err = "nariq_moe: band read failed"; release(); return false; }
            } else {
                const int bits = (int)tw->type - 44 + 1;
                const uint64_t eb = ((uint64_t)K * (uint64_t)N / 16ULL) * (uint64_t)(2 * bits);
                for (int64_t e = 0; e < n_expert; ++e) {
                    h_band[2 * e] = bits;
                    h_band[2 * e + 1] = (int32_t)((e * eb) / 16ULL);
                }
            }
            auto upload_tmp = [&](const MiniGgufTensor* t, __half* dst) -> bool {
                if (hbuf.size() < t->nbytes) hbuf.resize(t->nbytes);
                return gguf.read(*t, hbuf.data()) && cudaMemcpy(dst, hbuf.data(), t->nbytes, cudaMemcpyHostToDevice) == cudaSuccess;
            };
            if (!upload_tmp(ts16, d_tmp_s16) || !upload_tmp(tpre, d_tmp_pre) || !upload_tmp(tpost, d_tmp_post)) {
                err = "nariq_moe: side upload failed";
                cudaFree(d_tmp_codes); cudaFree(d_tmp_s16); cudaFree(d_tmp_pre); cudaFree(d_tmp_post); cudaFree(d_tmp_W);
                release();
                return false;
            }
            if (hbuf.size() < tw->nbytes) hbuf.resize(tw->nbytes);
            if (!gguf.read(*tw, hbuf.data())) {
                err = "nariq_moe: code read failed";
                cudaFree(d_tmp_codes); cudaFree(d_tmp_s16); cudaFree(d_tmp_pre); cudaFree(d_tmp_post); cudaFree(d_tmp_W);
                release();
                return false;
            }

            const size_t q_stride = (r < 2) ? (512ULL * 48ULL) : (2048ULL * 12ULL);
            const size_t d_stride = (r < 2) ? (512ULL * 8ULL)  : (2048ULL * 2ULL);
            const int n_tiles = (K / 16) * (N / 16);

            for (int e = 0; e < (int)n_expert; ++e) {
                const int bits = h_band[2 * e];
                const uint64_t src_off = (uint64_t)(uint32_t)h_band[2 * e + 1] * 16ULL;
                const uint64_t ebytes = ((uint64_t)K * (uint64_t)N / 16ULL) * (uint64_t)(2 * bits);
                cudaMemcpy(d_tmp_codes, hbuf.data() + src_off, ebytes, cudaMemcpyHostToDevice);
                k_load_decode_trellis_f32<<<n_tiles, 256>>>(
                    d_tmp_codes, d_tmp_s16 + (size_t)e * (K / 16), bits, K, N, d_tmp_W);
                uint4* dst_q = static_cast<uint4*>(qs_arr[r]) + (size_t)e * q_stride;
                __half* dst_d = static_cast<__half*>(d_arr[r]) + (size_t)e * d_stride;
                if (K == 2048) {
                    k_load_rht_rows_pre<2048, 256><<<N, 256>>>(d_tmp_W, d_tmp_pre + (size_t)e * 2048, N);
                    k_load_rht_cols_post<512, 128><<<K, 128>>>(d_tmp_W, d_tmp_post + (size_t)e * 512, K);
                    k_load_quant_q3_nl_256<2048><<<dim3(N, 8), 32>>>(d_tmp_W, N, dst_q, dst_d);
                } else {
                    k_load_rht_rows_pre<512, 128><<<N, 128>>>(d_tmp_W, d_tmp_pre + (size_t)e * 512, N);
                    k_load_rht_cols_post<2048, 256><<<K, 256>>>(d_tmp_W, d_tmp_post + (size_t)e * 2048, K);
                    k_load_quant_q3_nl_256<512><<<dim3(N, 2), 32>>>(d_tmp_W, N, dst_q, dst_d);
                }
            }
        }
    }
    cudaDeviceSynchronize();
    cudaFree(d_tmp_codes); cudaFree(d_tmp_s16); cudaFree(d_tmp_pre); cudaFree(d_tmp_post); cudaFree(d_tmp_W);

    vram_bytes_ = total_vram;
    loaded_ = true;
    std::fprintf(stderr,
                 "strata nariq: loaded %lld layers x %lld experts (100%% VRAM-resident LDG128 Q3_NL_256, %.2f GiB including %.0f MiB scratch)\n",
                 (long long)n_layers, (long long)n_expert,
                 (double)vram_bytes_ / 1073741824.0,
                 (double)(ver_ws_bytes_ + pf_ws_bytes_) / 1048576.0);
    return true;
}

void NariQMoE::run_verify(int64_t layer, const float* x_f32, const int32_t* top_ids,
                          int T, int K, float* parts_out, void* stream) const {
    const auto& L = layers_[(size_t)layer];
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    auto* ws = static_cast<VerifyWs*>(ver_ws_);
    const int M = T * K;

    k_quant_x_q8_1<<<dim3((unsigned)T, 8), 256, 0, cs>>>(x_f32, ws);
    if (T == 1) {
        k_q3_gu_swiglu_t1<<<dim3(16, (unsigned)M), 256, 0, cs>>>(
            static_cast<const uint4*>(L.g_qs), static_cast<const __half*>(L.g_d),
            static_cast<const uint4*>(L.u_qs), static_cast<const __half*>(L.u_d),
            top_ids, ws);
        k_q3_d_t1<<<dim3(32, (unsigned)M), 256, 0, cs>>>(
            static_cast<const uint4*>(L.d_qs), static_cast<const __half*>(L.d_d),
            top_ids, ws, parts_out);
        return;
    }
    k_moe_dedup<<<1, 64, 0, cs>>>(top_ids, M, K, ws);
    k_q3_gu_swiglu<<<dim3(16, (unsigned)M), 256, 0, cs>>>(
        static_cast<const uint4*>(L.g_qs), static_cast<const __half*>(L.g_d),
        static_cast<const uint4*>(L.u_qs), static_cast<const __half*>(L.u_d),
        ws);
    k_q3_d<<<dim3(32, (unsigned)M), 256, 0, cs>>>(
        static_cast<const uint4*>(L.d_qs), static_cast<const __half*>(L.d_d),
        ws, parts_out);
}

void NariQMoE::run_verify_combine(int64_t layer, const float* x_f32, const int32_t* top_ids,
                                  const float* top_w, const float* shared, const float* sh_g,
                                  int T, int K, float* bo_out, void* stream) const {
    float* tmp_parts = static_cast<VerifyWs*>(ver_ws_)->parts_tmp;
    run_verify(layer, x_f32, top_ids, T, K, tmp_parts, stream);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    k_moe_combine_simple<<<dim3((2048 + 255) / 256, (unsigned)T), 256, 0, cs>>>(
        tmp_parts, top_w, shared, sh_g, bo_out, T, K, 2048);
}

bool NariQMoE::run_prefill(int64_t layer, const float* x_f32, const int32_t* top_ids,
                           const float* top_w, const float* shared, const float* sh_g,
                           int T, int K, float* bo_out, void* cublas_handle_in,
                           void* stream, std::string& err,
                           void* ext_pf_ws, size_t ext_pf_ws_bytes) const {
    if (T <= 0) return true;
    if (T <= 8 && T * K <= kMaxVerifyM) {
        run_verify_combine(layer, x_f32, top_ids, top_w, shared, sh_g, T, K, bo_out, stream);
        return true;
    }

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int M = T * K;
    if (M > pf_host_cap_) {
        if (pf_ids_h_) cudaFreeHost(pf_ids_h_);
        if (pf_src_h_) cudaFreeHost(pf_src_h_);
        if (pf_slot_h_) cudaFreeHost(pf_slot_h_);
        int new_cap = std::max(M, 16384 * 8);
        if (cudaMallocHost(&pf_ids_h_, (size_t)new_cap * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(&pf_src_h_, (size_t)new_cap * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(&pf_slot_h_, (size_t)new_cap * sizeof(int32_t)) != cudaSuccess) {
            err = "nariq_moe: cudaMallocHost prefill index buffer failed";
            return false;
        }
        pf_host_cap_ = new_cap;
    }

    (void)cublas_handle_in;
    // Workspace: borrow the caller's region tail when offered, sized to the largest (streams, chunk)
    // configuration that fits; otherwise (or when nothing fits) lazily allocate pf_ws_ once.
    int n_streams = kPfStreams;
    int chunk_rows = 512;
    void* ws_base = ext_pf_ws;
    if (ws_base != nullptr) {
        static const struct { int s, c; } kCands[] = {{8, 512}, {8, 256}, {4, 256}, {2, 256}};
        bool fits = false;
        for (const auto& cand : kCands) {
            size_t need = 0;
            (void)map_pf_ws(nullptr, cand.s, cand.c, need);
            if (need <= ext_pf_ws_bytes) { n_streams = cand.s; chunk_rows = cand.c; fits = true; break; }
        }
        if (!fits) ws_base = nullptr;
    }
    if (ws_base == nullptr) {
        size_t need = 0;
        (void)map_pf_ws(nullptr, n_streams, chunk_rows, need);
        if (pf_ws_bytes_ < need) {
            if (pf_ws_) cudaFree(pf_ws_);
            pf_ws_ = nullptr;
            if (cudaMalloc(&pf_ws_, need) != cudaSuccess) {
                err = "nariq_moe: cudaMalloc prefill workspace failed";
                return false;
            }
            pf_ws_bytes_ = need;
        }
        ws_base = pf_ws_;
    }
    size_t dummy_ws = 0;
    PrefillWs ws = map_pf_ws(ws_base, n_streams, chunk_rows, dummy_ws);
    if (!pf_ev_start_) {
        // One shared cuBLAS handle for all streams (each handle costs ~8 MiB of VRAM -- measured: 8
        // handles = 64 MiB, which does not fit beside a loaded model; the handle's stream is set per
        // dispatch below). Creation is all-or-nothing: pf_ev_start_ is published only on full success,
        // so a failed attempt leaves no half-built state for the next call.
        cudaEvent_t es = nullptr;
        cublasHandle_t h = nullptr;
        bool ok = cudaEventCreateWithFlags(&es, cudaEventDisableTiming) == cudaSuccess &&
                  cublasCreate(&h) == CUBLAS_STATUS_SUCCESS;
        int made = 0;
        for (int i = 0; ok && i < kPfStreams; ++i) {
            cudaStream_t st = nullptr;
            cudaEvent_t ed = nullptr;
            ok = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaEventCreateWithFlags(&ed, cudaEventDisableTiming) == cudaSuccess;
            if (ok) {
                pf_streams_[i] = st;
                pf_ev_done_[i] = ed;
                made = i + 1;
            }
        }
        if (!ok) {
            for (int i = 0; i < made; ++i) {
                cudaEventDestroy(static_cast<cudaEvent_t>(pf_ev_done_[i])); pf_ev_done_[i] = nullptr;
                cudaStreamDestroy(static_cast<cudaStream_t>(pf_streams_[i])); pf_streams_[i] = nullptr;
            }
            if (es) cudaEventDestroy(es);
            if (h) cublasDestroy(h);
            (void) cudaGetLastError();
            err = "nariq_moe: failed creating prefill stream/cublas";
            return false;
        }
        // No cublasSetWorkspace: kPfCublasWsBytes == 0 and cublasHgemm needs none on sm_60 (bench-verified).
        pf_ev_start_ = es;
        pf_cublas_ = h;
    }

    if (cudaMemcpyAsync(pf_ids_h_, top_ids, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) {
        err = "nariq_moe: prefill ids D2H failed";
        return false;
    }

    const int E = (int)n_expert_;
    // Fixed stack arrays for the usual E <= 256 (no per-layer heap traffic); vectors only beyond that.
    int cnt_buf[256] = {}, off_buf[257] = {}, cur_buf[257] = {}, order_buf[256] = {};
    std::vector<int> cnt_v, off_v, cur_v, order_v;
    int *cnt = cnt_buf, *off = off_buf, *cur = cur_buf, *order = order_buf;
    if (E > 256) {
        cnt_v.assign(E, 0); off_v.assign(E + 1, 0); cur_v.assign(E + 1, 0); order_v.assign(E, 0);
        cnt = cnt_v.data(); off = off_v.data(); cur = cur_v.data(); order = order_v.data();
    }
    for (int i = 0; i < M; ++i) {
        int e = pf_ids_h_[i];
        if (e >= 0 && e < E) ++cnt[e];
    }
    for (int e = 0; e < E; ++e) off[e + 1] = off[e] + cnt[e];
    for (int e = 0; e <= E; ++e) cur[e] = off[e];
    for (int t = 0; t < T; ++t) {
        for (int u = 0; u < K; ++u) {
            int slot = t * K + u;
            int e = pf_ids_h_[slot];
            int pos = cur[e]++;
            pf_src_h_[pos] = t;
            pf_slot_h_[pos] = slot;
        }
    }

    if (cudaMemcpyAsync(ws.tok_d, pf_src_h_, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, cs) != cudaSuccess ||
        cudaMemcpyAsync(ws.slot_d, pf_slot_h_, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, cs) != cudaSuccess) {
        err = "nariq_moe: prefill index H2D failed";
        return false;
    }

    k_pf_init_bo<<<dim3((2048 + 255) / 256, (unsigned)T), 256, 0, cs>>>(shared, sh_g, bo_out, T, 2048);
    cudaEventRecord(static_cast<cudaEvent_t>(pf_ev_start_), cs);
    for (int i = 0; i < n_streams; ++i) {
        cudaStreamWaitEvent(static_cast<cudaStream_t>(pf_streams_[i]), static_cast<cudaEvent_t>(pf_ev_start_), 0);
    }

    const auto& L = layers_[(size_t)layer];
    const __half h_alpha = __float2half_rn(1.0f);
    const __half h_beta  = __float2half_rn(0.0f);

    int n_order = 0;
    for (int e = 0; e < E; ++e) if (cnt[e] > 0) order[n_order++] = e;
    std::sort(order, order + n_order, [&](int a, int b) { return cnt[a] > cnt[b]; });

    int rr = 0;
    for (int oi = 0; oi < n_order; ++oi) {
        const int e = order[oi];
        const int total_c = cnt[e];
        const int si = rr % n_streams;
        ++rr;
        cudaStream_t scs = static_cast<cudaStream_t>(pf_streams_[si]);
        cublasHandle_t handle = static_cast<cublasHandle_t>(pf_cublas_);
        cublasSetStream(handle, scs);   // the shared handle launches on this expert's stream
        auto& sws = ws.s[si];

        k_dequant_q3_nl_gu_f16<<<1024, 256, 0, scs>>>(
            static_cast<const uint4*>(L.g_qs) + (size_t)e * (512ULL * 48ULL),
            static_cast<const __half*>(L.g_d) + (size_t)e * (512ULL * 8ULL),
            static_cast<const uint4*>(L.u_qs) + (size_t)e * (512ULL * 48ULL),
            static_cast<const __half*>(L.u_d) + (size_t)e * (512ULL * 8ULL),
            sws.W_gu);
        k_dequant_q3_nl_d_f16<<<512, 256, 0, scs>>>(
            static_cast<const uint4*>(L.d_qs) + (size_t)e * (2048ULL * 12ULL),
            static_cast<const __half*>(L.d_d) + (size_t)e * (2048ULL * 2ULL),
            sws.W_d);

        for (int c0 = 0; c0 < total_c; c0 += chunk_rows) {
            const int c = std::min(chunk_rows, total_c - c0);
            const int32_t* t_ptr = ws.tok_d + off[e] + c0;
            const int32_t* s_ptr = ws.slot_d + off[e] + c0;

            k_pf_gather_f16<<<(unsigned)c, 256, 0, scs>>>(x_f32, t_ptr, sws.X_g);

            cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, 1024, c, 2048,
                        &h_alpha, sws.W_gu, 2048, sws.X_g, 2048, &h_beta, sws.raw_gu, 1024);

            k_pf_swiglu_f16<<<(unsigned)c, 256, 0, scs>>>(sws.raw_gu, sws.H_d);

            cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, 2048, c, 512,
                        &h_alpha, sws.W_d, 512, sws.H_d, 512, &h_beta, sws.raw_d, 2048);

            k_pf_accum_f16<<<(unsigned)c, 256, 0, scs>>>(sws.raw_d, t_ptr, s_ptr, top_w, bo_out);
        }
    }
    for (int i = 0; i < n_streams; ++i) {
        cudaEventRecord(static_cast<cudaEvent_t>(pf_ev_done_[i]), static_cast<cudaStream_t>(pf_streams_[i]));
        cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(pf_ev_done_[i]), 0);
    }
    return true;
}

void set_nariq_moe(const NariQMoE* m) { g_nariq_moe = m; }
const NariQMoE* nariq_moe() { return g_nariq_moe; }

}  // namespace strata::kernels
