// nariq_extract_dense.cu
// Decodes NariQ dense trellis tensors & banded output head on GPU (sm_60+),
// verifies cosine similarity against reference Q6_K GGUF, and writes a clean
// dense-only GGUF for Strata-qwen4 while leaving routed experts untouched in
// the original NariQ GGUF.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

// ---------------- GGUF minimal reader / writer ----------------
struct GgufTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0; // relative to data_start
    uint64_t nbytes = 0;
};

static uint64_t gguf_type_nbytes(uint32_t t, uint64_t nelem) {
    switch (t) {
        case 0: return nelem * 4;           // F32
        case 1: return nelem * 2;           // F16
        case 2: return (nelem / 32) * 18;   // Q4_0
        case 8: return (nelem / 32) * 34;   // Q8_0
        case 20: return (nelem / 32) * 18;  // IQ4_NL
        case 14: return (nelem / 256) * 210;// Q6_K
        case 24: return nelem;              // I8
        case 26: return nelem * 4;          // I32
        case 30: return nelem * 2;          // BF16
        case 44: return (nelem / 16) * 2;   // TRL1
        case 45: return (nelem / 16) * 4;   // TRL2
        case 46: return (nelem / 16) * 6;   // TRL3
        case 47: return (nelem / 16) * 8;   // TRL4
        case 48: return (nelem / 16) * 10;  // TRL5
        case 49: return (nelem / 16) * 12;  // TRL6
        default: fprintf(stderr, "Unknown ggml type %u\n", t); exit(1);
    }
}

struct GgufKV {
    std::string key;
    uint32_t vtype;
    std::vector<uint8_t> raw; // exact raw value bytes
};

struct GgufReader {
    FILE* fp = nullptr;
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    uint64_t data_start = 0;
    uint64_t alignment = 32;
    std::vector<GgufKV> kvs;
    std::map<std::string, std::vector<int32_t>> i32_arrays;
    std::vector<GgufTensor> tensors;
    std::map<std::string, size_t> tensor_map;

    static void read_exact(FILE* f, void* dst, size_t n) {
        if (n && fread(dst, 1, n, f) != n) { fprintf(stderr, "EOF reading GGUF\n"); exit(1); }
    }
    static uint64_t scalar_size(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: fprintf(stderr, "Bad scalar type %u\n", t); exit(1);
        }
    }
    static void read_val_raw(FILE* f, uint32_t t, std::vector<uint8_t>& out) {
        if (t == 8) {
            uint64_t n = 0; read_exact(f, &n, 8);
            size_t pos = out.size(); out.resize(pos + 8 + n);
            memcpy(out.data() + pos, &n, 8);
            read_exact(f, out.data() + pos + 8, n);
        } else if (t == 9) {
            uint32_t et = 0; uint64_t ln = 0;
            read_exact(f, &et, 4); read_exact(f, &ln, 8);
            size_t pos = out.size(); out.resize(pos + 12);
            memcpy(out.data() + pos, &et, 4);
            memcpy(out.data() + pos + 4, &ln, 8);
            if (et == 8 || et == 9) {
                for (uint64_t i = 0; i < ln; ++i) read_val_raw(f, et, out);
            } else {
                uint64_t nb = ln * scalar_size(et);
                size_t p2 = out.size(); out.resize(p2 + nb);
                read_exact(f, out.data() + p2, nb);
            }
        } else {
            uint64_t nb = scalar_size(t);
            size_t pos = out.size(); out.resize(pos + nb);
            read_exact(f, out.data() + pos, nb);
        }
    }

    bool open(const std::string& path) {
        fp = fopen(path.c_str(), "rb");
        if (!fp) return false;
        char magic[4]; read_exact(fp, magic, 4);
        if (memcmp(magic, "GGUF", 4) != 0) return false;
        read_exact(fp, &version, 4);
        read_exact(fp, &n_tensors, 8);
        read_exact(fp, &n_kv, 8);
        for (uint64_t i = 0; i < n_kv; ++i) {
            uint64_t kl = 0; read_exact(fp, &kl, 8);
            std::string key(kl, '\0'); read_exact(fp, key.data(), kl);
            uint32_t vt = 0; read_exact(fp, &vt, 4);
            GgufKV kv{key, vt, {}};
            read_val_raw(fp, vt, kv.raw);
            if (key == "general.alignment" && vt == 4) {
                uint32_t a = 32; memcpy(&a, kv.raw.data(), 4); alignment = a;
            }
            if (vt == 9 && kv.raw.size() >= 12) {
                uint32_t et = 0; uint64_t ln = 0;
                memcpy(&et, kv.raw.data(), 4);
                memcpy(&ln, kv.raw.data() + 4, 8);
                if (et == 5) { // I32 array
                    std::vector<int32_t> arr(ln);
                    memcpy(arr.data(), kv.raw.data() + 12, ln * 4);
                    i32_arrays[key] = std::move(arr);
                }
            }
            kvs.push_back(std::move(kv));
        }
        for (uint64_t i = 0; i < n_tensors; ++i) {
            uint64_t nl = 0; read_exact(fp, &nl, 8);
            GgufTensor t;
            t.name.resize(nl); read_exact(fp, t.name.data(), nl);
            uint32_t nd = 0; read_exact(fp, &nd, 4);
            t.dims.resize(nd);
            uint64_t ne = 1;
            for (uint32_t d = 0; d < nd; ++d) { read_exact(fp, &t.dims[d], 8); ne *= t.dims[d]; }
            read_exact(fp, &t.type, 4);
            read_exact(fp, &t.offset, 8);
            t.nbytes = gguf_type_nbytes(t.type, ne);
            tensor_map[t.name] = tensors.size();
            tensors.push_back(std::move(t));
        }
        uint64_t pos = (uint64_t)ftello(fp);
        data_start = (pos + alignment - 1) & ~(alignment - 1);
        return true;
    }

    const GgufTensor* find(const std::string& name) const {
        auto it = tensor_map.find(name);
        return it == tensor_map.end() ? nullptr : &tensors[it->second];
    }

    void read_tensor(const GgufTensor& t, void* dst) const {
        fseeko(fp, (off_t)(data_start + t.offset), SEEK_SET);
        read_exact(fp, dst, t.nbytes);
    }

    void close() { if (fp) { fclose(fp); fp = nullptr; } }
    ~GgufReader() { close(); }
};

// ---------------- GPU Trellis Decode + RHT + Q8_0 / BF16 ----------------

// Decode tile (i, J) into W[16*J + row, 16*i + col] (row-major [N, K])
// Exact match to ggml_trellis_decode_rows in ggml-trellis.cpp!
__global__ void k_decode_trellis(
    const uint32_t* __restrict__ words,
    const __half* __restrict__ s16,
    int bits, int K, int N,
    float* __restrict__ out)
{
    const int kt = K / 16;
    const int nt = N / 16;
    const int tile_idx = blockIdx.x;
    if (tile_idx >= kt * nt) return;
    const int J = tile_idx / kt;
    const int i = tile_idx % kt;
    const int p = threadIdx.x; // 0..255

    const int nw = 8 * bits;
    const int total = 256 * bits;
    const uint32_t* t = words + (size_t)tile_idx * nw;
    const float s = s16 ? __half2float(s16[i]) : 1.0f;

    const int start = ((p + 1) * bits - 16 + total) % total;
    const int w = start >> 5;
    const int o = start & 31;
    const uint64_t pair = ((uint64_t)t[w] << 32) | (uint64_t)t[(w + 1) % nw];
    const uint32_t state = (uint32_t)(pair >> (48 - o)) & 0xFFFFu;
    const uint32_t x = state * 0x83DCD12Du;
    const int v = (int)(((x >> 2) & 63u) + ((x >> 10) & 63u) + ((x >> 18) & 63u) + ((x >> 26) & 63u)) - 126;

    const int a = p >> 3, jj = p & 7;
    const int row = (a >> 2) + 8 * ((jj >> 2) & 1);
    const int col = 2 * (a & 3) + (jj & 1) + 8 * ((jj >> 1) & 1);
    out[(size_t)(16 * J + row) * K + (16 * i + col)] = (float)v * s;
}

// Blockwise FWHT along rows of [N, K], then multiply by pre[j], then scatter pin if present.
// One block per (row, blk_idx). Max block = 4096.
__global__ void k_rht_rows_pre(
    float* __restrict__ W,
    const float* __restrict__ pre,
    int K, int N, int block_sz, float inv_sqrt_b)
{
    extern __shared__ float sm[];
    const int n_blks = K / block_sz;
    const int row = blockIdx.y;
    const int b = blockIdx.x;
    if (row >= N || b >= n_blks) return;
    float* rowp = W + (size_t)row * K + (size_t)b * block_sz;
    const float* prep = pre + (size_t)b * block_sz;

    for (int i = threadIdx.x; i < block_sz; i += blockDim.x) sm[i] = rowp[i];
    __syncthreads();

    for (int h = 1; h < block_sz; h <<= 1) {
        for (int idx = threadIdx.x; idx < block_sz / 2; idx += blockDim.x) {
            const int blk = idx / h;
            const int off = idx % h;
            const int j = blk * (2 * h) + off;
            const float a = sm[j];
            const float bval = sm[j + h];
            sm[j] = a + bval;
            sm[j + h] = a - bval;
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < block_sz; i += blockDim.x) {
        rowp[i] = sm[i] * inv_sqrt_b * prep[i];
    }
}

__global__ void k_apply_pin(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ pin,
    int K, int N)
{
    const int row = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || j >= K) return;
    dst[(size_t)row * K + pin[j]] = src[(size_t)row * K + j];
}

// Blockwise FWHT along columns of [N, K], then multiply by post[n].
// One block per (col, blk_idx). Max block = 4096.
__global__ void k_rht_cols_post(
    float* __restrict__ W,
    const float* __restrict__ post,
    int K, int N, int block_sz, float inv_sqrt_b)
{
    extern __shared__ float sm[];
    const int n_blks = N / block_sz;
    const int col = blockIdx.y;
    const int b = blockIdx.x;
    if (col >= K || b >= n_blks) return;
    const int r0 = b * block_sz;

    for (int i = threadIdx.x; i < block_sz; i += blockDim.x) sm[i] = W[(size_t)(r0 + i) * K + col];
    __syncthreads();

    for (int h = 1; h < block_sz; h <<= 1) {
        for (int idx = threadIdx.x; idx < block_sz / 2; idx += blockDim.x) {
            const int blk = idx / h;
            const int off = idx % h;
            const int j = blk * (2 * h) + off;
            const float a = sm[j];
            const float bval = sm[j + h];
            sm[j] = a + bval;
            sm[j + h] = a - bval;
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < block_sz; i += blockDim.x) {
        W[(size_t)(r0 + i) * K + col] = sm[i] * inv_sqrt_b * post[r0 + i];
    }
}

__global__ void k_apply_pout(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ pout,
    int K, int N)
{
    const int row = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || j >= K) return;
    dst[(size_t)row * K + j] = src[(size_t)pout[row] * K + j];
}

// Quantize F32 [N, K] -> Q8_0 (34 bytes per 32 floats: fp16 d + 32 int8)
__global__ void k_quant_q8_0(const float* __restrict__ src, uint8_t* __restrict__ dst, int64_t n_blocks) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float* x = src + b * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* out = dst + b * 34;
    __half dh = __float2half_rn(d);
    uint16_t d16 = *reinterpret_cast<uint16_t*>(&dh);
    out[0] = (uint8_t)(d16 & 0xFF);
    out[1] = (uint8_t)(d16 >> 8);
    int8_t* qs = reinterpret_cast<int8_t*>(out + 2);
    for (int i = 0; i < 32; ++i) {
        int q = __float2int_rn(x[i] * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        qs[i] = (int8_t)q;
    }
}

__constant__ int8_t c_kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
static const int8_t h_kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

__device__ __forceinline__ int nearest_iq4nl(float v) {
    int best = 0;
    float best_e = fabsf(v - (float)c_kvalues_iq4nl[0]);
    #pragma unroll
    for (int k = 1; k < 16; ++k) {
        float e = fabsf(v - (float)c_kvalues_iq4nl[k]);
        if (e < best_e) { best_e = e; best = k; }
    }
    return best;
}

__global__ void k_quant_iq4_nl(const float* __restrict__ src, uint8_t* __restrict__ dst, int64_t n_blocks) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float* x = src + b * 32;
    float amax = 0.0f, vmax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = fabsf(x[i]);
        if (a > amax) { amax = a; vmax = x[i]; }
    }
    float d = vmax / -127.0f;
    uint8_t q[32];
    if (d == 0.0f) {
        for (int i = 0; i < 32; ++i) q[i] = 8;
    } else {
        // 2-step Lloyd-Max / least-squares scale refinement for near-exact IQ4_NL!
        for (int iter = 0; iter < 2; ++iter) {
            float id = 1.0f / d;
            float num = 0.0f, den = 0.0f;
            for (int i = 0; i < 32; ++i) {
                int idx = nearest_iq4nl(x[i] * id);
                q[i] = (uint8_t)idx;
                float kv = (float)c_kvalues_iq4nl[idx];
                num += x[i] * kv;
                den += kv * kv;
            }
            if (den > 0.0f) d = num / den;
        }
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        for (int i = 0; i < 32; ++i) q[i] = (uint8_t)nearest_iq4nl(x[i] * id);
    }
    uint8_t* out = dst + b * 18;
    __half dh = __float2half_rn(d);
    uint16_t d16 = *reinterpret_cast<uint16_t*>(&dh);
    out[0] = (uint8_t)(d16 & 0xFF);
    out[1] = (uint8_t)(d16 >> 8);
    for (int i = 0; i < 16; ++i) out[2 + i] = (uint8_t)(q[i] | (q[i + 16] << 4));
}

static void dequant_iq4_nl_host(const uint8_t* src, float* dst, int64_t ne) {
    int64_t nb = ne / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* p = src + b * 18;
        uint16_t d16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&d16));
        for (int i = 0; i < 16; ++i) {
            dst[b * 32 + i]      = d * (float)h_kvalues_iq4nl[p[2 + i] & 0xF];
            dst[b * 32 + i + 16] = d * (float)h_kvalues_iq4nl[p[2 + i] >> 4];
        }
    }
}


// Quantize F32 -> BF16 (round-to-nearest-even)
__global__ void k_quant_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t bits;
    memcpy(&bits, &src[i], 4);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        dst[i] = (uint16_t)((bits >> 16) | 0x0040u);
    } else {
        uint32_t lsb = (bits >> 16) & 1u;
        uint32_t rounding_bias = 0x7FFFu + lsb;
        dst[i] = (uint16_t)((bits + rounding_bias) >> 16);
    }
}

// Helper to decode one trellis tensor on GPU into d_W [N, K]
static void decode_trellis_gpu(
    const GgufReader& r,
    const std::string& base,
    const GgufTensor& tw,
    float* d_W,
    float* d_tmp,
    int K, int N,
    int bits,
    const void* h_codes, size_t codes_bytes,
    const void* h_s16, const void* h_pre, const void* h_post,
    bool pre_post_f16,
    const int32_t* h_pin, const int32_t* h_pout,
    int rows_block, int cols_block)
{
    void *d_codes = nullptr, *d_s16 = nullptr;
    float *d_pre = nullptr, *d_post = nullptr;
    int32_t *d_pin = nullptr, *d_pout = nullptr;

    CUDA_CHECK(cudaMalloc(&d_codes, codes_bytes));
    CUDA_CHECK(cudaMemcpy(d_codes, h_codes, codes_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_s16, (K / 16) * 2));
    CUDA_CHECK(cudaMemcpy(d_s16, h_s16, (K / 16) * 2, cudaMemcpyHostToDevice));

    std::vector<float> pre_f32(K), post_f32(N);
    if (pre_post_f16) {
        const uint16_t* p16 = (const uint16_t*)h_pre;
        const uint16_t* q16 = (const uint16_t*)h_post;
        for (int i = 0; i < K; ++i) pre_f32[i] = __half2float(*reinterpret_cast<const __half*>(&p16[i]));
        for (int i = 0; i < N; ++i) post_f32[i] = __half2float(*reinterpret_cast<const __half*>(&q16[i]));
    } else {
        memcpy(pre_f32.data(), h_pre, K * 4);
        memcpy(post_f32.data(), h_post, N * 4);
    }
    CUDA_CHECK(cudaMalloc(&d_pre, K * 4));
    CUDA_CHECK(cudaMemcpy(d_pre, pre_f32.data(), K * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_post, N * 4));
    CUDA_CHECK(cudaMemcpy(d_post, post_f32.data(), N * 4, cudaMemcpyHostToDevice));

    // 1. Decode trellis tiles -> d_W
    int ntiles = (K / 16) * (N / 16);
    k_decode_trellis<<<ntiles, 256>>>((const uint32_t*)d_codes, (const __half*)d_s16, bits, K, N, d_W);

    // 2. Input RHT + pre along rows
    {
        float inv_c = (float)std::pow((double)cols_block, -0.5);
        dim3 grid(K / cols_block, N);
        int threads = std::min(512, cols_block / 2);
        k_rht_rows_pre<<<grid, threads, cols_block * sizeof(float)>>>(d_W, d_pre, K, N, cols_block, inv_c);
    }

    // 3. Optional pin scatter along K
    float* cur = d_W;
    float* alt = d_tmp;
    if (h_pin) {
        CUDA_CHECK(cudaMalloc(&d_pin, K * 4));
        CUDA_CHECK(cudaMemcpy(d_pin, h_pin, K * 4, cudaMemcpyHostToDevice));
        dim3 grid((K + 255) / 256, N);
        k_apply_pin<<<grid, 256>>>(cur, alt, d_pin, K, N);
        std::swap(cur, alt);
    }

    // 4. Output RHT + post along columns
    {
        float inv_c = (float)std::pow((double)rows_block, -0.5);
        dim3 grid(N / rows_block, K);
        int threads = std::min(512, rows_block / 2);
        k_rht_cols_post<<<grid, threads, rows_block * sizeof(float)>>>(cur, d_post, K, N, rows_block, inv_c);
    }

    // 5. Optional pout gather along N
    if (h_pout) {
        CUDA_CHECK(cudaMalloc(&d_pout, N * 4));
        CUDA_CHECK(cudaMemcpy(d_pout, h_pout, N * 4, cudaMemcpyHostToDevice));
        dim3 grid((K + 255) / 256, N);
        k_apply_pout<<<grid, 256>>>(cur, alt, d_pout, K, N);
        std::swap(cur, alt);
    }

    if (cur != d_W) {
        CUDA_CHECK(cudaMemcpy(d_W, cur, (size_t)K * N * sizeof(float), cudaMemcpyDeviceToDevice));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaFree(d_codes); cudaFree(d_s16); cudaFree(d_pre); cudaFree(d_post);
    if (d_pin) cudaFree(d_pin);
    if (d_pout) cudaFree(d_pout);
}

// Host dequant of Q8_0 / BF16 / Q6_K from reference GGUF for cosine similarity check
static float f16_to_f32_host(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}
static float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f;
}
static void dequant_q8_0_host(const uint8_t* src, float* dst, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b) {
        uint16_t dh; memcpy(&dh, src + b * 34, 2);
        float d = f16_to_f32_host(dh);
        const int8_t* qs = (const int8_t*)(src + b * 34 + 2);
        for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * qs[i];
    }
}
static void dequant_q6_k_host(const uint8_t* src, float* dst, int64_t n) {
    for (int64_t b = 0; b < n / 256; ++b) {
        const uint8_t* p = src + b * 210;
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const int8_t* sc = (const int8_t*)(p + 192);
        uint16_t dh; memcpy(&dh, p + 208, 2);
        float d = f16_to_f32_host(dh);
        float* y = dst + b * 256;
        for (int n2 = 0; n2 < 256; n2 += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0]  = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

static double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-30);
}

static bool want_bf16_dense(const std::string& name) {
    if (name == "output_hc_up.weight") return true;
    if (name.find(".hc_attn_up.weight") != std::string::npos) return true;
    if (name.find(".hc_ffn_up.weight") != std::string::npos) return true;
    if (name.find(".attn_k.weight") != std::string::npos) return true;
    if (name.find(".attn_v.weight") != std::string::npos) return true;
    if (name == "blk.1.ple_key.weight" || name == "blk.1.ple_value.weight") return true;
    return false;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <nariq.gguf> <ref_q6k.gguf> <out_dense.gguf>\n", argv[0]);
        return 1;
    }
    GgufReader nq, ref;
    if (!nq.open(argv[1])) { fprintf(stderr, "Failed to open %s\n", argv[1]); return 1; }
    if (!ref.open(argv[2])) { fprintf(stderr, "Failed to open %s\n", argv[2]); return 1; }

    // Allocate reusable GPU scratch for largest dense/band matrix: 2048 x 15616 = 32M floats (~128 MB)
    const size_t max_elems = (size_t)2048 * 16384;
    float *d_W = nullptr, *d_tmp = nullptr;
    uint8_t *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_W, max_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tmp, max_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (max_elems / 32) * 34));

    // ---- 1. Verify routed expert 0 of blk.0.ffn_gate_exps (uniform TRL2) and blk.0.ffn_down_exps (banded I8) ----
    {
        printf("=== VERIFYING ROUTED EXPERTS AGAINST Q6_K ===\n");
        auto check_exp = [&](const std::string& tname, int K, int N, bool banded) {
            const auto* tw = nq.find(tname);
            std::string base = tname.substr(0, tname.size() - 7);
            const auto* ts16 = nq.find(base + ".trellis_s16");
            const auto* tpre = nq.find(base + ".trellis_pre");
            const auto* tpost = nq.find(base + ".trellis_post");
            const auto& desc = nq.i32_arrays.at("trellis.desc." + base);
            int bits = 0;
            uint64_t code_off = 0;
            if (banded) {
                const auto* teb = nq.find(base + ".trellis_expert_band");
                std::vector<int32_t> eb(teb->nbytes / 4);
                nq.read_tensor(*teb, eb.data());
                bits = eb[0];
                code_off = (uint64_t)eb[1] * 16ULL;
            } else {
                bits = (int)tw->type - 44 + 1;
                code_off = 0;
            }
            size_t ebytes = ((size_t)K * N / 16) * (2 * bits);
            std::vector<uint8_t> codes(ebytes);
            fseeko(nq.fp, (off_t)(nq.data_start + tw->offset + code_off), SEEK_SET);
            GgufReader::read_exact(nq.fp, codes.data(), ebytes);
            std::vector<uint16_t> s16(K / 16), pre(K), post(N);
            fseeko(nq.fp, (off_t)(nq.data_start + ts16->offset), SEEK_SET); GgufReader::read_exact(nq.fp, s16.data(), (K / 16) * 2);
            fseeko(nq.fp, (off_t)(nq.data_start + tpre->offset), SEEK_SET); GgufReader::read_exact(nq.fp, pre.data(), K * 2);
            fseeko(nq.fp, (off_t)(nq.data_start + tpost->offset), SEEK_SET); GgufReader::read_exact(nq.fp, post.data(), N * 2);
            decode_trellis_gpu(nq, base, *tw, d_W, d_tmp, K, N, bits,
                               codes.data(), ebytes, s16.data(), pre.data(), post.data(), true,
                               nullptr, nullptr, desc[1], desc[4]);
            std::vector<float> dec((size_t)K * N), rv((size_t)K * N);
            CUDA_CHECK(cudaMemcpy(dec.data(), d_W, dec.size() * 4, cudaMemcpyDeviceToHost));
            const auto* rtw = ref.find(tname);
            size_t rbytes = ((size_t)K * N / 256) * 210;
            std::vector<uint8_t> rraw(rbytes);
            fseeko(ref.fp, (off_t)(ref.data_start + rtw->offset), SEEK_SET);
            GgufReader::read_exact(ref.fp, rraw.data(), rbytes);
            dequant_q6_k_host(rraw.data(), rv.data(), (int64_t)K * N);
            printf("  %s [exp 0, %d-bit, banded=%d]: cos_sim = %.6f\n",
                   tname.c_str(), bits, (int)banded, cosine_sim(dec.data(), rv.data(), dec.size()));
        };
        check_exp("blk.0.ffn_gate_exps.weight", 2048, 512, false);
        check_exp("blk.0.ffn_down_exps.weight", 512, 2048, true);
        check_exp("blk.3.ffn_gate_exps.weight", 2048, 512, true);
    }

    // ---- 2. Prepare output GGUF tensor list ----
    struct OutTensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        uint64_t nbytes;
        uint64_t offset;
        // source mode: 0 = copy from nq, 1 = trellis decode (Q8_0 or BF16), 2 = banded output.weight (Q8_0)
        int mode;
        const GgufTensor* src_t;
    };
    std::vector<OutTensor> outs;
    for (const auto& t : nq.tensors) {
        if (t.name.find(".trellis_") != std::string::npos) continue;
        if (t.name.find("_exps.weight") != std::string::npos) continue; // routed experts stay in NariQ GGUF
        if (t.name.find("output.band") == 0 || t.name == "output.vocab_gather") continue;

        OutTensor o;
        o.name = t.name;
        o.dims = t.dims;
        o.src_t = &t;
        if (t.name.find(".ffn_gate_inp_shexp.weight") != std::string::npos && o.dims.size() == 2 && o.dims[1] == 1) {
            o.dims = {o.dims[0]}; // 1D [2048] matching Strata
        }
        if (t.type >= 44 && t.type <= 49) {
            o.mode = 1;
            o.type = want_bf16_dense(t.name) ? 30 : (t.name == "blk.39.attn_output.weight" ? 8 : 20); // BF16, Q8_0 (for ZERO_ATTN_HEADS), or IQ4_NL
            uint64_t ne = t.dims[0] * t.dims[1];
            o.nbytes = gguf_type_nbytes(o.type, ne);
        } else {
            o.mode = 0;
            o.type = t.type;
            o.nbytes = t.nbytes;
        }
        outs.push_back(std::move(o));
    }
    // Add unified output.weight (Q8_0, [2048, 248320])
    {
        OutTensor o;
        o.name = "output.weight";
        o.dims = {2048, 248320};
        o.type = 20; // IQ4_NL
        o.nbytes = gguf_type_nbytes(20, 2048ULL * 248320ULL);
        o.mode = 2;
        o.src_t = nullptr;
        outs.push_back(std::move(o));
    }

    // Filter metadata (drop trellis.* keys)
    std::vector<const GgufKV*> out_kvs;
    for (const auto& kv : nq.kvs) {
        if (kv.key.rfind("trellis.", 0) == 0) continue;
        out_kvs.push_back(&kv);
    }

    // Compute offsets
    const uint64_t align = 32;
    uint64_t cur_off = 0;
    for (auto& o : outs) {
        o.offset = cur_off;
        cur_off = (cur_off + o.nbytes + align - 1) & ~(align - 1);
    }

    // Write header
    FILE* outfp = fopen(argv[3], "wb");
    if (!outfp) { fprintf(stderr, "Failed to open output %s\n", argv[3]); return 1; }
    auto write_exact = [&](const void* p, size_t n) {
        if (n && fwrite(p, 1, n, outfp) != n) { fprintf(stderr, "Write failed\n"); exit(1); }
    };
    write_exact("GGUF", 4);
    uint32_t ver = 3; write_exact(&ver, 4);
    uint64_t nt = outs.size(), nkv = out_kvs.size();
    write_exact(&nt, 8);
    write_exact(&nkv, 8);
    for (const auto* kv : out_kvs) {
        uint64_t kl = kv->key.size(); write_exact(&kl, 8);
        write_exact(kv->key.data(), kl);
        write_exact(&kv->vtype, 4);
        write_exact(kv->raw.data(), kv->raw.size());
    }
    for (const auto& o : outs) {
        uint64_t nl = o.name.size(); write_exact(&nl, 8);
        write_exact(o.name.data(), nl);
        uint32_t nd = (uint32_t)o.dims.size(); write_exact(&nd, 4);
        for (uint64_t d : o.dims) write_exact(&d, 8);
        write_exact(&o.type, 4);
        write_exact(&o.offset, 8);
    }
    uint64_t hpos = (uint64_t)ftello(outfp);
    uint64_t hpad = ((hpos + align - 1) & ~(align - 1)) - hpos;
    std::vector<uint8_t> zeros(align, 0);
    write_exact(zeros.data(), hpad);
    uint64_t out_data_start = hpos + hpad;

    printf("=== VERIFYING & WRITING %zu DENSE TENSORS ===\n", outs.size());
    std::vector<std::string> check_names = {
        "blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "blk.0.hc_attn_up.weight",
        "blk.1.ple_key.weight", "blk.3.attn_q.weight", "blk.39.attn_output.weight"
    };

    for (size_t idx = 0; idx < outs.size(); ++idx) {
        const auto& o = outs[idx];
        uint64_t expected_pos = out_data_start + o.offset;
        uint64_t now_pos = (uint64_t)ftello(outfp);
        if (now_pos != expected_pos) {
            fprintf(stderr, "Offset mismatch at %s: %llu vs %llu\n", o.name.c_str(),
                    (unsigned long long)now_pos, (unsigned long long)expected_pos);
            return 1;
        }
        if (o.mode == 0) {
            // Copy verbatim in chunks (token_embd is 1 GB)
            fseeko(nq.fp, (off_t)(nq.data_start + o.src_t->offset), SEEK_SET);
            std::vector<uint8_t> buf(std::min<uint64_t>(o.nbytes, 64ULL << 20));
            uint64_t rem = o.nbytes;
            while (rem > 0) {
                size_t chunk = (size_t)std::min<uint64_t>(rem, buf.size());
                GgufReader::read_exact(nq.fp, buf.data(), chunk);
                write_exact(buf.data(), chunk);
                rem -= chunk;
            }
        } else if (o.mode == 1) {
            const auto& tw = *o.src_t;
            int K = (int)tw.dims[0], N = (int)tw.dims[1];
            int bits = (int)tw.type - 44 + 1;
            std::string base = tw.name.substr(0, tw.name.size() - 7);
            const auto& desc = nq.i32_arrays.at("trellis.desc." + base);
            const auto* ts16 = nq.find(base + ".trellis_s16");
            const auto* tpre = nq.find(base + ".trellis_pre");
            const auto* tpost = nq.find(base + ".trellis_post");
            const auto* tpin = nq.find(base + ".trellis_pin");
            const auto* tpout = nq.find(base + ".trellis_pout");
            std::vector<uint8_t> codes(tw.nbytes), s16(ts16->nbytes), pre(tpre->nbytes), post(tpost->nbytes);
            std::vector<int32_t> pin, pout;
            nq.read_tensor(tw, codes.data());
            nq.read_tensor(*ts16, s16.data());
            nq.read_tensor(*tpre, pre.data());
            nq.read_tensor(*tpost, post.data());
            if (tpin) { pin.resize(K); nq.read_tensor(*tpin, pin.data()); }
            if (tpout) { pout.resize(N); nq.read_tensor(*tpout, pout.data()); }
            decode_trellis_gpu(nq, base, tw, d_W, d_tmp, K, N, bits,
                               codes.data(), codes.size(), s16.data(), pre.data(), post.data(), false,
                               tpin ? pin.data() : nullptr, tpout ? pout.data() : nullptr, desc[1], desc[4]);

            // Optional verification against Q6_K reference
            if (std::find(check_names.begin(), check_names.end(), o.name) != check_names.end()) {
                std::vector<float> dec((size_t)K * N), rv((size_t)K * N);
                CUDA_CHECK(cudaMemcpy(dec.data(), d_W, dec.size() * 4, cudaMemcpyDeviceToHost));
                const auto* rtw = ref.find(o.name);
                std::vector<uint8_t> rraw(rtw->nbytes);
                ref.read_tensor(*rtw, rraw.data());
                if (rtw->type == 8) dequant_q8_0_host(rraw.data(), rv.data(), (int64_t)K * N);
                else if (rtw->type == 30) {
                    const uint16_t* bp = (const uint16_t*)rraw.data();
                    for (size_t k = 0; k < rv.size(); ++k) rv[k] = bf16_to_f32_host(bp[k]);
                } else if (rtw->type == 14) dequant_q6_k_host(rraw.data(), rv.data(), (int64_t)K * N);
                printf("  %s (TRL%d -> %s): cos_sim = %.6f\n",
                       o.name.c_str(), bits, o.type == 30 ? "BF16" : "IQ4_NL",
                       cosine_sim(dec.data(), rv.data(), dec.size()));
            }

            std::vector<uint8_t> outbuf(o.nbytes);
            if (o.type == 20) {
                int64_t nb = (int64_t)K * N / 32;
                k_quant_iq4_nl<<<(unsigned)((nb + 255) / 256), 256>>>(d_W, d_out, nb);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(outbuf.data(), d_out, o.nbytes, cudaMemcpyDeviceToHost));
            } else if (o.type == 8) {
                int64_t nb = (int64_t)K * N / 32;
                k_quant_q8_0<<<(unsigned)((nb + 255) / 256), 256>>>(d_W, d_out, nb);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(outbuf.data(), d_out, o.nbytes, cudaMemcpyDeviceToHost));
            } else {
                int64_t ne = (int64_t)K * N;
                k_quant_bf16<<<(unsigned)((ne + 255) / 256), 256>>>(d_W, (uint16_t*)d_out, ne);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(outbuf.data(), d_out, o.nbytes, cudaMemcpyDeviceToHost));
            }
            write_exact(outbuf.data(), outbuf.size());
        } else if (o.mode == 2) {
            // Decode 16 output bands -> Q8_0 rows, then reorder via output.vocab_gather!
            const int K = 2048, V = 248320;
            const size_t row_bytes = (K / 32) * 18; // 1152 bytes per row (IQ4_NL)
            std::vector<uint8_t> banded_q8((size_t)V * row_bytes);
            int row_off = 0;
            for (int b = 0; b < 16; ++b) {
                char bname[64]; snprintf(bname, sizeof(bname), "output.band%02d", b);
                std::string base(bname);
                const auto* tw = nq.find(base + ".weight");
                int N = (int)tw->dims[1];
                int bits = (int)tw->type - 44 + 1;
                const auto& desc = nq.i32_arrays.at("trellis.desc." + base);
                const auto* ts16 = nq.find(base + ".trellis_s16");
                const auto* tpre = nq.find(base + ".trellis_pre");
                const auto* tpost = nq.find(base + ".trellis_post");
                std::vector<uint8_t> codes(tw->nbytes), s16(ts16->nbytes), pre(tpre->nbytes), post(tpost->nbytes);
                nq.read_tensor(*tw, codes.data());
                nq.read_tensor(*ts16, s16.data());
                nq.read_tensor(*tpre, pre.data());
                nq.read_tensor(*tpost, post.data());
                decode_trellis_gpu(nq, base, *tw, d_W, d_tmp, K, N, bits,
                                   codes.data(), codes.size(), s16.data(), pre.data(), post.data(), false,
                                   nullptr, nullptr, desc[1], desc[4]);
                int64_t nb = (int64_t)K * N / 32;
                k_quant_iq4_nl<<<(unsigned)((nb + 255) / 256), 256>>>(d_W, d_out, nb);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(banded_q8.data() + (size_t)row_off * row_bytes, d_out, (size_t)N * row_bytes, cudaMemcpyDeviceToHost));
                row_off += N;
            }
            if (row_off != V) { fprintf(stderr, "Band rows %d != %d\n", row_off, V); return 1; }
            const auto* tv = nq.find("output.vocab_gather");
            std::vector<int32_t> vg(V);
            nq.read_tensor(*tv, vg.data());
            std::vector<uint8_t> final_q8((size_t)V * row_bytes);
            for (int v = 0; v < V; ++v) {
                int32_t src_row = vg[v];
                memcpy(final_q8.data() + (size_t)v * row_bytes, banded_q8.data() + (size_t)src_row * row_bytes, row_bytes);
            }
            // Verify first 2000 rows of output.weight against Q6_K reference!
            {
                const auto* rtw = ref.find("output.weight");
                const int check_rows = 2000;
                std::vector<float> dec((size_t)check_rows * K), rv((size_t)check_rows * K);
                dequant_iq4_nl_host(final_q8.data(), dec.data(), (int64_t)check_rows * K);
                size_t rrb = (K / 32) * 34;
                std::vector<uint8_t> rraw((size_t)check_rows * rrb);
                fseeko(ref.fp, (off_t)(ref.data_start + rtw->offset), SEEK_SET);
                GgufReader::read_exact(ref.fp, rraw.data(), rraw.size());
                dequant_q8_0_host(rraw.data(), rv.data(), (int64_t)check_rows * K);
                printf("  output.weight (16 bands + vocab_gather, first %d rows): cos_sim = %.6f\n",
                       check_rows, cosine_sim(dec.data(), rv.data(), dec.size()));
            }
            write_exact(final_q8.data(), final_q8.size());
        }

        uint64_t pad = ((o.nbytes + align - 1) & ~(align - 1)) - o.nbytes;
        if (pad) write_exact(zeros.data(), pad);
    }

    fclose(outfp);
    cudaFree(d_W); cudaFree(d_tmp); cudaFree(d_out);
    printf("DONE! Wrote %s (%.2f GB)\n", argv[3], (out_data_start + cur_off) / 1e9);
    return 0;
}
