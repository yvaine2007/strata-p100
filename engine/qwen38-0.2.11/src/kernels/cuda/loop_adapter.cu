// src/kernels/cuda/loop_adapter.cu - Looped Qwen3.8-Flash-Next (qwen4_exp) safetensors loader & CUDA kernels.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "loop_adapter_sm60.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kChunkTok = 256;
constexpr int kMaxRank = 128;
constexpr int kMaxDevices = 16;
constexpr int kCublasMinTok = 8;
constexpr float kRmsEps = 1e-6f;
constexpr float kBridgeRmsEps = 1e-5f;

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

// Minimal, zero-dependency JSON parser for safetensors header & sidecar ckpt_*.json.
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; return true;
        }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    return jp.parse_val(root);
}

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop_adapter: cannot open " + path; return false; }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20)) {
        err = "loop_adapter: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) { err = "loop_adapter: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "loop_adapter: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") continue;
        if (val.type != JsonVal::kObj) continue;
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
            it_of->second.arr.size() != 2) {
            err = "loop_adapter: malformed tensor entry '" + name + "'";
            return false;
        }
        const std::string& dtype = it_dt->second.str;
        const uint64_t off0 = (uint64_t) it_of->second.arr[0].num;
        const uint64_t off1 = (uint64_t) it_of->second.arr[1].num;
        if (off1 < off0) { err = "loop_adapter: invalid offsets for " + name; return false; }
        const uint64_t nbytes = off1 - off0;
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            const int64_t dim = (int64_t) d.num;
            ht.shape.push_back(dim);
            nelem *= (uint64_t) dim;
        }
        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
        if (!f) { err = "loop_adapter: truncated tensor data for " + name; return false; }

        ht.data.resize((size_t) nelem);
        if (dtype == "F32") {
            if (nbytes != nelem * 4) { err = "loop_adapter: F32 byte size mismatch for " + name; return false; }
            std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else if (dtype == "BF16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: BF16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
        } else if (dtype == "F16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: F16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = __half2float(*reinterpret_cast<const __half*>(&src[i]));
        } else {
            err = "loop_adapter: unsupported dtype '" + dtype + "' for " + name;
            return false;
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

struct WorkspaceEntryDev {
    float* norm_s_w = nullptr;      // [hc_dim] FP32
    float* norm_a_w = nullptr;      // [hc_dim] FP32 (ref mode only; folded into entry_a in sm60 mode)
    float* entry_a = nullptr;       // [entry_rank, 2 * hc_dim] FP32 (folded in sm60 mode)
    float* entry_b = nullptr;       // [hc_dim, entry_rank] FP32 (ref mode)
    float* entry_b_t = nullptr;     // [entry_rank, hc_dim] FP32 (sm60 FP32 mode)
    uint16_t* entry_a_f16 = nullptr;    // [entry_rank, 2 * hc_dim] FP16 * kF16Scale (sm60 FP16 mode)
    uint16_t* entry_b_t_f16 = nullptr;  // [entry_rank, hc_dim] FP16 * kF16Scale (sm60 FP16 mode)
    std::vector<float*> gs_eff;     // per extra pass [hc_dim] FP32 (already tanh-folded)
    std::vector<float*> gm_eff;     // per extra pass [hc_dim] FP32
};

struct CrossPassMixerStepDev {
    float* norm_w = nullptr;        // [hc_dim] FP32 (ref mode only; folded into mix_a in sm60 mode)
    float* mix_a = nullptr;         // [mixer_rank, hc_dim] FP32 (folded in sm60 mode)
    float* mix_b = nullptr;         // [hc_dim, mixer_rank] FP32 (ref mode)
    float* mix_b_t = nullptr;       // [mixer_rank, hc_dim] FP32 (sm60 FP32 mode)
    uint16_t* mix_a_f16 = nullptr;    // [mixer_rank, hc_dim] FP16 * kF16Scale (sm60 FP16 mode)
    uint16_t* mix_b_t_f16 = nullptr;  // [mixer_rank, hc_dim] FP16 * kF16Scale (sm60 FP16 mode)
    std::vector<float*> g_eff;      // per extra pass [hc_dim] FP32
    std::vector<float*> dk_eff;     // per extra pass [hc_dim] FP32 (ref: dk; sm60: 1 + dk)
};

struct DFlashBridgeDev {
    float* norm_w = nullptr;        // [n_embd] FP32 (ref mode only; folded into proj_a in sm60 mode)
    float* proj_a = nullptr;        // [rank, n_embd] FP32
    float* proj_b = nullptr;        // [n_embd, rank] FP32 (ref mode)
    float* proj_b_t = nullptr;      // [rank, n_embd] FP32 (sm60 FP32 mode)
    uint16_t* proj_a_f16 = nullptr;   // [rank, n_embd] FP16 * kF16Scale
    uint16_t* proj_b_t_f16 = nullptr; // [rank, n_embd] FP16 * kF16Scale
    int rank = 0;
    bool valid() const {
        return rank > 0 && ((proj_a && (proj_b || proj_b_t)) || (proj_a_f16 && proj_b_t_f16));
    }
};

constexpr uint8_t kFusedGdnIn = 1u << 0;
constexpr uint8_t kFusedQsaIn = 1u << 1;
constexpr uint8_t kFusedShGu = 1u << 2;

struct LoopAdapterStore {
    bool ready = false;
    int device = -1;
    cublasHandle_t blas = nullptr;
    std::vector<void*> dev_allocs;
    size_t dev_bytes = 0;
    WorkspaceEntryDev we;
    std::vector<CrossPassMixerStepDev> mixers;  // [core_len]

    // Core LoRAs: [extra_passes][core_len][kCount]
    std::vector<LoopLoraPair> core_loras;
    std::vector<uint8_t> core_fused;            // [extra_passes * core_len] bitmask of kFused*
    // Coda LoRAs: [coda_lora_layers][kCount]
    std::vector<LoopLoraPair> coda_loras;
    std::vector<uint8_t> coda_fused;            // [coda_lora_layers] bitmask of kFused*
    // Optional DFlash2 bridges: indexed by physical layer 0..n_layers-1
    std::vector<DFlashBridgeDev> dflash_bridges;

    // Fixed scratch buffers (zero token-path allocs, CUDA-Graph safe)
    float* d_lora_tmp = nullptr;        // [kChunkTok, kMaxRank] FP32 (also split-K partials for decode)
    float* d_sh_lora_tmp = nullptr;     // [kChunkTok, kMaxRank] FP32 (dedicated for shared-expert stream!)
    __half* d_lora_tmp_f16 = nullptr;   // [kChunkTok, kMaxRank] FP16 (prefill GemmEx intermediate)
    float* d_f16_tmp = nullptr;         // [kChunkTok, max_f16_in_dim] FP32 (ref/FP32 prefill staging only)
    int max_f16_in_dim = 0;
    float* d_ws_ns = nullptr;           // [kChunkTok, hc_dim] FP32 (cached unit m_prev in sm60 mode!)
    __half* d_ws_ns_f16 = nullptr;      // [kChunkTok, hc_dim] FP16 (cached unit m_prev FP16 in FP16 mode)
    float* d_ws_na = nullptr;           // [kChunkTok, hc_dim] FP32 (transient scratch: na / delta / bridge / f16 stage)
    float* d_ws_rms = nullptr;          // [kChunkTok, hc] FP32

    void* alloc_dev(size_t bytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMalloc failed (") + std::to_string(bytes >> 20) + " MiB): " +
                  cudaGetErrorString(e);
            return nullptr;
        }
        dev_allocs.push_back(p);
        dev_bytes += bytes;
        return p;
    }

    float* upload_f32(const std::vector<float>& v, std::string& err) {
        float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    uint16_t* upload_f16_scaled(const std::vector<float>& v, float scale, std::string& err) {
        std::vector<uint16_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            const float sv = v[i] * scale;
            if (!std::isfinite(sv) || std::fabs(sv) > 32768.0f) {
                err = "loop_adapter: FP16 weight prescale overflow (|w*scale| > 32768)";
                return nullptr;
            }
            const __half hv = __float2half_rn(sv);
            h[i] = *reinterpret_cast<const uint16_t*>(&hv);
        }
        uint16_t* p = static_cast<uint16_t*>(alloc_dev(h.size() * sizeof(uint16_t), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, h.data(), h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy FP16 failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    void reset() {
        if (device >= 0) {
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
            if (prev >= 0 && prev != device) cudaSetDevice(prev);
        } else {
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
        }
        dev_allocs.clear();
        dev_bytes = 0;
        we = WorkspaceEntryDev{};
        mixers.clear();
        core_loras.clear();
        core_fused.clear();
        coda_loras.clear();
        coda_fused.clear();
        dflash_bridges.clear();
        d_lora_tmp = nullptr;
        d_sh_lora_tmp = nullptr;
        d_lora_tmp_f16 = nullptr;
        d_f16_tmp = nullptr;
        max_f16_in_dim = 0;
        d_ws_ns = nullptr;
        d_ws_ns_f16 = nullptr;
        d_ws_na = nullptr;
        d_ws_rms = nullptr;
        ready = false;
        device = -1;
    }
};

LoopAdapter g_pub;
bool g_per_pass_cond = true;
LoopAdapterStore g_stores[kMaxDevices];

int current_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) dev = 0;
    return dev;
}

LoopAdapterStore& current_store() { return g_stores[current_dev()]; }

// ================================ CUDA KERNELS (REFERENCE FP32) ================================

__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

// Grouped RMSNorm: x [n_tok, hc * n_embd] -> out [n_tok, hc * n_embd]
// Optional rms_out [n_tok, hc] stores sqrt(mean(x^2) + eps) per (tok, stream).
// Launch: grid(hc, n_tok), block(256)
__global__ void grouped_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ out, float* __restrict__ rms_out, int n_embd, int hc,
                                       float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* xr = x + base;
    const float* wr = w + (size_t) c * (size_t) n_embd;
    float* yr = out + base;

    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) {
            const float ms = tot / (float) n_embd + eps;
            smem[0] = rsqrtf(ms);
            if (rms_out != nullptr) rms_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

// Strided 1-stream RMSNorm for ResidualTapBridge: taps [n_tok, tap_ld] -> out [n_tok, n_embd]
// Launch: grid(1, n_tok), block(256)
__global__ void strided_rmsnorm_kernel(const float* __restrict__ x, int x_ld, const float* __restrict__ w,
                                       float* __restrict__ out, int n_embd, float eps) {
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    float* yr = out + (size_t) t * (size_t) n_embd;
    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) smem[0] = rsqrtf(tot / (float) n_embd + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n_embd; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

// Project A: tmp[t, r] = sum_k x[t, k] * A[r, k]
// Launch: grid(rank, n_tok), block(256)
__global__ void lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) sum += xr[k] * ar[k];
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

__global__ void lora_proj_a_f16_kernel(const uint16_t* __restrict__ x_f16, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_f16 + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) {
        const float xv = __half2float(*reinterpret_cast<const __half*>(&xr[k]));
        sum += xv * ar[k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project A over concatenated [ns, na] of width 2 * hc_dim
// Launch: grid(rank, n_tok), block(256)
__global__ void workspace_proj_a_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                        const float* __restrict__ entry_a, float* __restrict__ tmp, int hc_dim,
                                        int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* nsr = ns + (size_t) t * (size_t) hc_dim;
    const float* nar = na + (size_t) t * (size_t) hc_dim;
    const float* ar = entry_a + (size_t) r * (size_t) (2 * hc_dim);
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        sum += nsr[k] * ar[k] + nar[k] * ar[hc_dim + k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project B and accumulate into y: y[t, o] += sum_r tmp[t, r] * b_eff[o, r]
// Launch: grid((out_dim + 255) / 256, n_tok), block(256)
__global__ void lora_proj_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff,
                                       float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b_eff + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

// WorkspaceEntry combine:
//   s_hat[t, j] = ns[t, j] * rms_a[t, j / n_embd]
//   delta[t, j] = sum_r tmp[t, r] * entry_b[j, r]
//   R_out[t, j] = anchor[t, j] + gs_eff[j] * (s_hat - anchor[t, j]) + gm_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void workspace_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                         const float* __restrict__ rms_a, const float* __restrict__ tmp,
                                         const float* __restrict__ entry_b, const float* __restrict__ gs_eff,
                                         const float* __restrict__ gm_eff, float* __restrict__ R_out, int n_embd,
                                         int hc, int hc_dim, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = entry_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
}

// CrossPassMixer combine:
//   delta[t, j] = sum_r tmp[t, r] * mix_b[j, r]
//   R_out[t, j] = x[t, j] + dk_eff[j] * x[t, j] + g_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void mixer_combine_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                     const float* __restrict__ mix_b, const float* __restrict__ g_eff,
                                     const float* __restrict__ dk_eff, float* __restrict__ R_out, int hc_dim,
                                     int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = mix_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}

// Elementwise FP16 -> FP32 row pack for cuBLAS prefill LoRA path
__global__ void f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                       int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    dst[idx] = __half2float(*reinterpret_cast<const __half*>(&src[(size_t) r * (size_t) src_ld + (size_t) c]));
}

// WorkspaceEntry elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void workspace_combine_delta_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                               const float* __restrict__ rms_a, const float* __restrict__ delta,
                                               const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                                               float* __restrict__ R_out, int n_embd, int hc, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta[idx];
}

// CrossPassMixer elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void mixer_combine_delta_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                                           const float* __restrict__ g_eff, const float* __restrict__ dk_eff,
                                           float* __restrict__ R_out, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta[idx];
}

// GDN alpha/beta epilogue: gate = softplus(alpha + dt) * ssm_a; beta = sigmoid(beta)
__global__ void gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                       const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                       float* __restrict__ gate_out, float* __restrict__ beta_out, int hv,
                                       int n_tok) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * hv) return;
    const int h = idx % hv;
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

// Ratio-preserving LoopCD-Hidden with per-stream RMS match
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                      float* __restrict__ R_out, float omega, int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    const float* rr = m_ref + base;
    float* yr = R_out + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

bool build_folded_lora_host(const std::map<std::string, HostTensor>& tensors, const std::string& pfx, float lora_alpha,
                            int p_idx, int rem_idx, bool per_pass, int max_slot, bool& found,
                            std::vector<float>& a_out, std::vector<float>& b_eff_out, std::vector<float>& b_t_out,
                            int& rank, int& in_dim, int& out_dim, std::string& err) {
    found = false;
    auto ita = tensors.find(pfx + ".lora_a");
    auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() || itb == tensors.end()) return true;
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop_adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    rank = (int) ta.shape[0];
    in_dim = (int) ta.shape[1];
    out_dim = (int) tb.shape[0];
    if (rank <= 0 || rank > kMaxRank) {
        err = "loop_adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float) rank) : 1.0f;
    std::vector<float> gate((size_t) rank, 1.0f);
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        auto itp = tensors.find(pfx + ".pass_delta");
        auto itr = tensors.find(pfx + ".rem_delta");
        if (itp != tensors.end() && itr != tensors.end() && itp->second.shape.size() == 2 &&
            itp->second.shape[1] == rank) {
            const int ns = (int) itp->second.shape[0];
            const int pi = clamp_slot(p_idx, ns, max_slot);
            const int ri = clamp_slot(rem_idx, ns, max_slot);
            for (int r = 0; r < rank; ++r) {
                gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                    itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
            }
        }
    }
    a_out = ta.data;
    b_eff_out.resize((size_t) out_dim * (size_t) rank);
    b_t_out.resize((size_t) rank * (size_t) out_dim);
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            const float v = tb.data[(size_t) o * (size_t) rank + (size_t) r] * (gate[(size_t) r] * scale);
            b_eff_out[(size_t) o * (size_t) rank + (size_t) r] = v;
            b_t_out[(size_t) r * (size_t) out_dim + (size_t) o] = v;
        }
    }
    found = true;
    return true;
}

bool upload_lora_slot(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors, const std::string& lpfx,
                      const LoopAdapter& cfg, int p_idx, int rem_idx, bool per_pass, int max_slot, LoopLoraPair* dst13,
                      uint8_t& fused_mask, int& total_hooks, int& max_in_dim, std::string& err) {
    constexpr int nT = (int) LoopTarget::kCount;
    bool found[nT]{};
    std::vector<float> a_h[nT], b_eff_h[nT], b_t_h[nT];
    int r_h[nT]{}, in_h[nT]{}, out_h[nT]{};
    for (int t = 0; t < nT; ++t) {
        if (!build_folded_lora_host(tensors, lpfx + target_suffix((LoopTarget) t), cfg.lora_alpha, p_idx, rem_idx,
                                    per_pass, max_slot, found[t], a_h[t], b_eff_h[t], b_t_h[t], r_h[t], in_h[t],
                                    out_h[t], err)) {
            return false;
        }
    }

    fused_mask = 0;
    bool a_uploaded[nT]{};
    auto try_fuse_group = [&](const LoopTarget* grp, int ng, uint8_t bit) -> bool {
        if (!cfg.use_sm60) return true;
        int common_in = -1, common_r = -1;
        for (int m = 0; m < ng; ++m) {
            const int ti = (int) grp[m];
            if (!found[ti]) return true;
            if (m == 0) { common_in = in_h[ti]; common_r = r_h[ti]; }
            else if (in_h[ti] != common_in || r_h[ti] != common_r) return true;
        }
        if ((common_in % 8) != 0 || (common_r % 2) != 0 || common_r * ng > kMaxRank) return true;
        std::vector<float> a_cat;
        a_cat.reserve((size_t) ng * (size_t) common_r * (size_t) common_in);
        for (int m = 0; m < ng; ++m) {
            const auto& av = a_h[(int) grp[m]];
            a_cat.insert(a_cat.end(), av.begin(), av.end());
        }
        if (cfg.use_fp16) {
            uint16_t* base = st.upload_f16_scaled(a_cat, loop_sm60::kF16Scale, err);
            if (!base) return false;
            for (int m = 0; m < ng; ++m) {
                dst13[(int) grp[m]].a_f16 = base + (size_t) m * (size_t) common_r * (size_t) common_in;
                a_uploaded[(int) grp[m]] = true;
            }
        } else {
            float* base = st.upload_f32(a_cat, err);
            if (!base) return false;
            for (int m = 0; m < ng; ++m) {
                dst13[(int) grp[m]].a = base + (size_t) m * (size_t) common_r * (size_t) common_in;
                a_uploaded[(int) grp[m]] = true;
            }
        }
        fused_mask |= bit;
        return true;
    };

    const LoopTarget gdn_grp[4] = {LoopTarget::kGdnQkv, LoopTarget::kGdnZ, LoopTarget::kGdnA, LoopTarget::kGdnB};
    const LoopTarget qsa_grp[3] = {LoopTarget::kQsaQ, LoopTarget::kQsaK, LoopTarget::kQsaV};
    const LoopTarget sh_grp[2] = {LoopTarget::kShGate, LoopTarget::kShUp};
    if (!try_fuse_group(gdn_grp, 4, kFusedGdnIn)) return false;
    if (!try_fuse_group(qsa_grp, 3, kFusedQsaIn)) return false;
    if (!try_fuse_group(sh_grp, 2, kFusedShGu)) return false;

    for (int t = 0; t < nT; ++t) {
        if (!found[t]) continue;
        LoopLoraPair& dst = dst13[t];
        if (cfg.use_fp16) {
            if (!a_uploaded[t]) {
                dst.a_f16 = st.upload_f16_scaled(a_h[t], loop_sm60::kF16Scale, err);
                if (!dst.a_f16) return false;
            }
            dst.b_t_f16 = st.upload_f16_scaled(b_t_h[t], loop_sm60::kF16Scale, err);
            if (!dst.b_t_f16) return false;
        } else if (cfg.use_sm60) {
            if (!a_uploaded[t]) {
                dst.a = st.upload_f32(a_h[t], err);
                if (!dst.a) return false;
            }
            dst.b_t = st.upload_f32(b_t_h[t], err);
            if (!dst.b_t) return false;
        } else {
            dst.a = st.upload_f32(a_h[t], err);
            if (!dst.a) return false;
            dst.b_eff = st.upload_f32(b_eff_h[t], err);
            if (!dst.b_eff) return false;
        }
        dst.in_dim = in_h[t];
        dst.out_dim = out_h[t];
        dst.rank = r_h[t];
        ++total_hooks;
        if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
    }
    return true;
}

bool upload_to_store(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                     bool per_pass_cond, std::string& err) {
    st.reset();
    st.device = dev;

    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "loop_adapter: missing tensor '" + name + "'"; return nullptr; }
        return &it->second;
    };

    const int num_passes = cfg.num_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry (shared norm_s, norm_a, entry_a, entry_b + per-pass gs_eff, gm_eff)
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea = req("workspace_entry.entry_a");
        const HostTensor* eb = req("workspace_entry.entry_b");
        const HostTensor* gsb = req("workspace_entry.g_state_base");
        const HostTensor* gmb = req("workspace_entry.g_mix_base");
        if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) { st.reset(); return false; }
        if ((int64_t) ns_w->data.size() != cfg.hc_dim || (int64_t) na_w->data.size() != cfg.hc_dim ||
            ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim || eb->shape.size() != 2 ||
            eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0]) {
            err = "loop_adapter: workspace_entry tensor shape mismatch";
            st.reset();
            return false;
        }
        cfg.entry_rank = (int) ea->shape[0];
        if (cfg.entry_rank > kMaxRank) {
            err = "loop_adapter: workspace_entry rank exceeds " + std::to_string(kMaxRank);
            st.reset();
            return false;
        }
        st.we.norm_s_w = st.upload_f32(ns_w->data, err);
        if (!st.we.norm_s_w) { st.reset(); return false; }
        if (cfg.use_sm60) {
            // Fold norm_s_w into left half and norm_a_w into right half of entry_a; transpose entry_b -> [rank, hc_dim]
            std::vector<float> ea_eff(ea->data.size());
            const int64_t D = cfg.hc_dim;
            for (int r = 0; r < cfg.entry_rank; ++r) {
                for (int64_t j = 0; j < D; ++j) {
                    ea_eff[(size_t) r * (size_t) (2 * D) + (size_t) j] =
                        ea->data[(size_t) r * (size_t) (2 * D) + (size_t) j] * ns_w->data[(size_t) j];
                    ea_eff[(size_t) r * (size_t) (2 * D) + (size_t) (D + j)] =
                        ea->data[(size_t) r * (size_t) (2 * D) + (size_t) (D + j)] * na_w->data[(size_t) j];
                }
            }
            std::vector<float> eb_t((size_t) cfg.entry_rank * (size_t) D);
            for (int64_t j = 0; j < D; ++j)
                for (int r = 0; r < cfg.entry_rank; ++r)
                    eb_t[(size_t) r * (size_t) D + (size_t) j] = eb->data[(size_t) j * (size_t) cfg.entry_rank + (size_t) r];
            if (cfg.use_fp16) {
                st.we.entry_a_f16 = st.upload_f16_scaled(ea_eff, loop_sm60::kF16Scale, err);
                st.we.entry_b_t_f16 = st.upload_f16_scaled(eb_t, loop_sm60::kF16Scale, err);
                if (!st.we.entry_a_f16 || !st.we.entry_b_t_f16) { st.reset(); return false; }
            } else {
                st.we.entry_a = st.upload_f32(ea_eff, err);
                st.we.entry_b_t = st.upload_f32(eb_t, err);
                if (!st.we.entry_a || !st.we.entry_b_t) { st.reset(); return false; }
            }
        } else {
            st.we.norm_a_w = st.upload_f32(na_w->data, err);
            st.we.entry_a = st.upload_f32(ea->data, err);
            st.we.entry_b = st.upload_f32(eb->data, err);
            if (!st.we.norm_a_w || !st.we.entry_a || !st.we.entry_b) { st.reset(); return false; }
        }
        st.we.gs_eff.resize((size_t) extra_p, nullptr);
        st.we.gm_eff.resize((size_t) extra_p, nullptr);
        auto it_gsp = tensors.find("workspace_entry.g_state_pass");
        auto it_gsr = tensors.find("workspace_entry.g_state_rem");
        auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
        auto it_gmr = tensors.find("workspace_entry.g_mix_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gs = gsb->data;
            std::vector<float> gm = gmb->data;
            if (per_pass_cond && it_gsp != tensors.end() && it_gsr != tensors.end() && it_gmp != tensors.end() &&
                it_gmr != tensors.end()) {
                const int nsl = (int) it_gsp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gsr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gmr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            st.we.gs_eff[(size_t) p_idx] = st.upload_f32(gs, err);
            st.we.gm_eff[(size_t) p_idx] = st.upload_f32(gm, err);
            if (!st.we.gs_eff[(size_t) p_idx] || !st.we.gm_eff[(size_t) p_idx]) {
                st.reset();
                return false;
            }
        }
    }

    // 2. CrossPassMixers [core_len]
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) { st.reset(); return false; }
        if ((int64_t) nw->data.size() != cfg.hc_dim || ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "loop_adapter: mixer shape mismatch at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        auto& mx = st.mixers[(size_t) i];
        if (cfg.use_sm60) {
            const int64_t D = cfg.hc_dim;
            std::vector<float> ma_eff((size_t) cfg.mixer_rank * (size_t) D);
            std::vector<float> mb_t((size_t) cfg.mixer_rank * (size_t) D);
            for (int r = 0; r < cfg.mixer_rank; ++r) {
                for (int64_t j = 0; j < D; ++j) {
                    ma_eff[(size_t) r * (size_t) D + (size_t) j] =
                        ma->data[(size_t) r * (size_t) D + (size_t) j] * nw->data[(size_t) j];
                    mb_t[(size_t) r * (size_t) D + (size_t) j] =
                        mb->data[(size_t) j * (size_t) cfg.mixer_rank + (size_t) r];
                }
            }
            if (cfg.use_fp16) {
                mx.mix_a_f16 = st.upload_f16_scaled(ma_eff, loop_sm60::kF16Scale, err);
                mx.mix_b_t_f16 = st.upload_f16_scaled(mb_t, loop_sm60::kF16Scale, err);
                if (!mx.mix_a_f16 || !mx.mix_b_t_f16) { st.reset(); return false; }
            } else {
                mx.mix_a = st.upload_f32(ma_eff, err);
                mx.mix_b_t = st.upload_f32(mb_t, err);
                if (!mx.mix_a || !mx.mix_b_t) { st.reset(); return false; }
            }
        } else {
            mx.norm_w = st.upload_f32(nw->data, err);
            mx.mix_a = st.upload_f32(ma->data, err);
            mx.mix_b = st.upload_f32(mb->data, err);
            if (!mx.norm_w || !mx.mix_a || !mx.mix_b) { st.reset(); return false; }
        }
        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.dk_eff.resize((size_t) extra_p, nullptr);
        auto it_gp = tensors.find(pfx + "gamma_pass");
        auto it_gr = tensors.find(pfx + "gamma_rem");
        auto it_dp = tensors.find(pfx + "dkappa_pass");
        auto it_dr = tensors.find(pfx + "dkappa_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gv = gm->data;
            std::vector<float> dv = dk->data;
            if (per_pass_cond && it_gp != tensors.end() && it_gr != tensors.end() && it_dp != tensors.end() &&
                it_dr != tensors.end()) {
                const int nsl = (int) it_gp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_dr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            if (cfg.use_sm60) {
                for (float& v : dv) v += 1.0f;  // pre-fold (1 + dk_eff)
            }
            mx.g_eff[(size_t) p_idx] = st.upload_f32(gv, err);
            mx.dk_eff[(size_t) p_idx] = st.upload_f32(dv, err);
            if (!mx.g_eff[(size_t) p_idx] || !mx.dk_eff[(size_t) p_idx]) { st.reset(); return false; }
        }
    }

    // 3. Core per-pass LoRAs
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    st.core_fused.assign((size_t) extra_p * (size_t) core_len, 0);
    int total_hooks = 0;
    int max_in_dim = (int) cfg.n_embd;
    for (int p = 1; p < num_passes; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = num_passes - 1 - p;
        for (int i = 0; i < core_len; ++i) {
            const size_t slot = (size_t) p_idx * (size_t) core_len + (size_t) i;
            const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
            if (!upload_lora_slot(st, tensors, lpfx, cfg, p_idx, rem_idx, per_pass_cond, max_slot,
                                  &st.core_loras[slot * n_tgt], st.core_fused[slot], total_hooks, max_in_dim, err)) {
                st.reset();
                return false;
            }
        }
    }

    // 4. Coda LoRAs
    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    st.coda_fused.assign((size_t) cfg.coda_lora_layers, 0);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        if (!upload_lora_slot(st, tensors, cpfx, cfg, -1, -1, false, max_slot, &st.coda_loras[(size_t) j * n_tgt],
                              st.coda_fused[(size_t) j], total_hooks, max_in_dim, err)) {
            st.reset();
            return false;
        }
    }

    // 4b. Optional DFlash2 ResidualTapBridges (loaded only when STRATA_LOOP_DFLASH_BRIDGE=1)
    st.dflash_bridges.resize((size_t) cfg.n_layers);
    int n_bridges = 0;
    if (cfg.use_dflash_bridge) {
        for (int64_t l = 0; l < cfg.n_layers; ++l) {
            const std::string bpfx = "dflash_bridges.layer_" + std::to_string(l) + ".";
            auto itn = tensors.find(bpfx + "norm.weight");
            auto ita = tensors.find(bpfx + "proj_a");
            auto itb = tensors.find(bpfx + "proj_b");
            if (itn == tensors.end() || ita == tensors.end() || itb == tensors.end()) continue;
            if ((int64_t) itn->second.data.size() != cfg.n_embd || ita->second.shape.size() != 2 ||
                itb->second.shape.size() != 2 || ita->second.shape[1] != cfg.n_embd ||
                itb->second.shape[0] != cfg.n_embd || ita->second.shape[0] != itb->second.shape[1]) {
                err = "loop_adapter: invalid dflash_bridge shapes for layer " + std::to_string(l);
                st.reset();
                return false;
            }
            const int r = (int) ita->second.shape[0];
            if (r <= 0 || r > kMaxRank) continue;
            auto& br = st.dflash_bridges[(size_t) l];
            br.rank = r;
            if (cfg.use_sm60) {
                const int64_t N = cfg.n_embd;
                std::vector<float> pa_eff((size_t) r * (size_t) N);
                std::vector<float> pb_t((size_t) r * (size_t) N);
                for (int ri = 0; ri < r; ++ri) {
                    for (int64_t j = 0; j < N; ++j) {
                        pa_eff[(size_t) ri * (size_t) N + (size_t) j] =
                            ita->second.data[(size_t) ri * (size_t) N + (size_t) j] * itn->second.data[(size_t) j];
                        pb_t[(size_t) ri * (size_t) N + (size_t) j] =
                            itb->second.data[(size_t) j * (size_t) r + (size_t) ri];
                    }
                }
                if (cfg.use_fp16) {
                    br.proj_a_f16 = st.upload_f16_scaled(pa_eff, loop_sm60::kF16Scale, err);
                    br.proj_b_t_f16 = st.upload_f16_scaled(pb_t, loop_sm60::kF16Scale, err);
                    if (!br.proj_a_f16 || !br.proj_b_t_f16) { st.reset(); return false; }
                } else {
                    br.proj_a = st.upload_f32(pa_eff, err);
                    br.proj_b_t = st.upload_f32(pb_t, err);
                    if (!br.proj_a || !br.proj_b_t) { st.reset(); return false; }
                }
            } else {
                br.norm_w = st.upload_f32(itn->second.data, err);
                br.proj_a = st.upload_f32(ita->second.data, err);
                br.proj_b = st.upload_f32(itb->second.data, err);
                if (!br.norm_w || !br.proj_a || !br.proj_b) { st.reset(); return false; }
            }
            ++n_bridges;
        }
    }
    cfg.dflash_bridge_count = n_bridges;

    // 5. Fixed scratch buffers + cuBLAS handle for fast batched prefill
    st.max_f16_in_dim = max_in_dim;
    st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_ws_ns = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_na = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_rms = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc * sizeof(float), err));
    if (cfg.use_fp16) {
        st.d_lora_tmp_f16 = static_cast<__half*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(__half), err));
        st.d_ws_ns_f16 =
            static_cast<__half*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(__half), err));
        if (!st.d_lora_tmp_f16 || !st.d_ws_ns_f16) { st.reset(); return false; }
    } else {
        st.d_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
        if (!st.d_f16_tmp) { st.reset(); return false; }
    }
    if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_ws_ns || !st.d_ws_na || !st.d_ws_rms) {
        st.reset();
        return false;
    }
    if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) {
        st.blas = nullptr;  // graceful fallback to custom kernels
    }

    cfg.total_lora_hooks = total_hooks;
    st.ready = true;
    return true;
}

uint8_t lookup_fused_mask(const LoopAdapter& la, const LoopAdapterStore& st, int pass, int64_t layer) {
    if (!la.loaded() || !la.use_sm60 || !st.ready) return 0;
    if (pass >= 1 && pass < la.num_passes && layer >= la.core_start && layer < la.core_end) {
        const size_t slot = (size_t) (pass - 1) * (size_t) la.core_len() + (size_t) (layer - la.core_start);
        return (slot < st.core_fused.size()) ? st.core_fused[slot] : 0;
    }
    if (pass == 0 && layer >= la.core_end && layer < la.core_end + la.coda_lora_layers) {
        const size_t slot = (size_t) (layer - la.core_end);
        return (slot < st.coda_fused.size()) ? st.coda_fused[slot] : 0;
    }
    return 0;
}

}  // namespace

const LoopAdapter& loop_adapter() { return g_pub; }

bool LoopAdapter::has_gdn_in_fused(int pass, int64_t layer) const {
    return (lookup_fused_mask(*this, current_store(), pass, layer) & kFusedGdnIn) != 0;
}
bool LoopAdapter::has_qsa_in_fused(int pass, int64_t layer) const {
    return (lookup_fused_mask(*this, current_store(), pass, layer) & kFusedQsaIn) != 0;
}
bool LoopAdapter::has_sh_gu_fused(int pass, int64_t layer) const {
    return (lookup_fused_mask(*this, current_store(), pass, layer) & kFusedShGu) != 0;
}

bool LoopAdapter::has_dflash_bridge(int64_t layer) const {
    if (!loaded() || !use_dflash_bridge || layer < 0 || layer >= n_layers) return false;
    const LoopAdapterStore& st = current_store();
    if (!st.ready || (size_t) layer >= st.dflash_bridges.size()) return false;
    return st.dflash_bridges[(size_t) layer].valid();
}

const LoopLoraPair* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
    if (!loaded()) return nullptr;
    const LoopAdapterStore& st = current_store();
    if (!st.ready) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
    if (pass >= 1 && pass < num_passes && layer >= core_start && layer < core_end) {
        const size_t idx =
            ((size_t) (pass - 1) * (size_t) core_len() + (size_t) (layer - core_start)) * (size_t) LoopTarget::kCount +
            (size_t) ti;
        if (idx < st.core_loras.size() && st.core_loras[idx].valid()) return &st.core_loras[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (layer - core_end) * (size_t) LoopTarget::kCount + (size_t) ti;
        if (idx < st.coda_loras.size() && st.coda_loras[idx].valid()) return &st.coda_loras[idx];
        return nullptr;
    }
    return nullptr;
}

void loop_adapter_free() {
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
    g_pub = LoopAdapter{};
}

bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, int64_t n_layers,
                       int64_t n_embd, int64_t hc, std::string& summary, std::string& err) {
    loop_adapter_free();
    if (num_passes < 2) {
        err = "loop_adapter: --loop-passes must be >= 2 (got " + std::to_string(num_passes) + ")";
        return false;
    }
    if (num_passes > 8) {
        err = "loop_adapter: --loop-passes > 8 is not supported";
        return false;
    }

    LoopAdapter cfg;
    cfg.num_passes = num_passes;
    cfg.cd_omega = cd_omega;
    cfg.n_layers = n_layers;
    cfg.n_embd = n_embd;
    cfg.hc = hc;
    cfg.hc_dim = n_embd * hc;
    cfg.ckpt_path = safetensors_path;
    {
        const char* eb = std::getenv("STRATA_LOOP_DFLASH_BRIDGE");
        cfg.use_dflash_bridge = (eb != nullptr && std::atoi(eb) != 0);
        const char* ef = std::getenv("STRATA_LOOP_FP16");
        cfg.use_fp16 = (ef != nullptr && std::atoi(ef) != 0);
        const char* es = std::getenv("STRATA_LOOP_SM60");
        cfg.use_sm60 = cfg.use_fp16 || (es == nullptr ? true : (std::atoi(es) != 0));
    }
    bool per_pass_cond = true;

    // Try sidecar JSON (<stem>.json) for core_start, core_end, coda_lora_layers, lora_alpha, t_max, mode.
    // Handles both top-level keys and nested {"loop_config": {...}} metadata (v3 checkpoints).
    {
        std::string jpath = safetensors_path;
        const size_t dot = jpath.rfind(".safetensors");
        if (dot != std::string::npos && dot + 12 == jpath.size()) jpath.replace(dot, 12, ".json");
        std::ifstream jf(jpath);
        if (jf) {
            std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            JsonVal jroot;
            if (parse_json(jtxt, jroot) && jroot.type == JsonVal::kObj) {
                const JsonVal* src = &jroot;
                auto it_lc = jroot.obj.find("loop_config");
                if (it_lc != jroot.obj.end() && it_lc->second.type == JsonVal::kObj) src = &it_lc->second;
                auto get_int = [&](const char* k, int& dst) {
                    auto it = src->obj.find(k);
                    if (it != src->obj.end() && it->second.type == JsonVal::kNum) dst = (int) it->second.num;
                };
                auto get_flt = [&](const char* k, float& dst) {
                    auto it = src->obj.find(k);
                    if (it != src->obj.end() && it->second.type == JsonVal::kNum) dst = (float) it->second.num;
                };
                auto get_bool = [&](const char* k, bool& dst) {
                    auto it = src->obj.find(k);
                    if (it != src->obj.end() && it->second.type == JsonVal::kBool) dst = it->second.b;
                };
                auto get_str = [&](const char* k, std::string& dst) {
                    auto it = src->obj.find(k);
                    if (it != src->obj.end() && it->second.type == JsonVal::kStr) dst = it->second.str;
                };
                get_int("core_start", cfg.core_start);
                get_int("core_end", cfg.core_end);
                get_int("coda_lora_layers", cfg.coda_lora_layers);
                {
                    auto it = src->obj.find("t_max");
                    if (it != src->obj.end()) {
                        if (it->second.type == JsonVal::kNum) cfg.t_max = (int) it->second.num;
                        else if (it->second.type == JsonVal::kNull) cfg.t_max = 0;
                    }
                }
                get_flt("lora_alpha", cfg.lora_alpha);
                get_bool("per_pass_conditioning", per_pass_cond);
                get_str("mode", cfg.mode);
            }
        }
    }

    if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > n_layers) {
        err = "loop_adapter: invalid core range [" + std::to_string(cfg.core_start) + ", " +
              std::to_string(cfg.core_end) + ") for n_layers=" + std::to_string(n_layers);
        return false;
    }
    if (cfg.mode != "gated_workspace") {
        err = "loop_adapter: only mode='gated_workspace' is currently implemented (got '" + cfg.mode + "')";
        return false;
    }

    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(safetensors_path, tensors, err)) return false;

    const int dev = current_dev();
    if (!upload_to_store(g_stores[dev], dev, tensors, cfg, per_pass_cond, err)) return false;

    cfg.is_loaded = true;
    g_pub = cfg;
    g_per_pass_cond = per_pass_cond;

    char buf[384];
    std::snprintf(buf, sizeof buf,
                  "T=%d core=[%d,%d) coda=%d hooks=%d bridges=%d sm60=%d fp16=%d vram=%.1f MiB mode=%s cd_omega=%.3f",
                  cfg.num_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks,
                  cfg.dflash_bridge_count, (int) cfg.use_sm60, (int) cfg.use_fp16,
                  (double) g_stores[dev].dev_bytes / (1024.0 * 1024.0), cfg.mode.c_str(), cfg.cd_omega);
    summary = buf;
    return true;
}

bool loop_adapter_replicate(std::string& err) {
    if (!g_pub.loaded()) return true;
    const int dev = current_dev();
    if (g_stores[dev].ready) return true;
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(g_pub.ckpt_path, tensors, err)) return false;
    LoopAdapter cfg_copy = g_pub;
    return upload_to_store(g_stores[dev], dev, tensors, cfg_copy, g_per_pass_cond, err);
}

int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_gdn = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) != (I - 1)) ++n_core_gdn;
    }
    return n_core_gdn * (int64_t) la.extra_passes();
}

int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_qsa = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) == (I - 1)) ++n_core_qsa;
    }
    return n_core_qsa * (int64_t) la.extra_passes();
}

std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi) {
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0) layer_lo = 0;

    std::vector<int64_t> base_gdn((size_t) n_layers, -1);
    std::vector<int64_t> base_qsa((size_t) n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if ((l % I) == (I - 1)) base_qsa[(size_t) l] = qi++;
        else base_gdn[(size_t) l] = gi++;
    }

    const LoopAdapter& la = g_pub;
    std::vector<LoopStep> out;
    if (!la.loaded()) {
        out.reserve((size_t) (layer_hi - layer_lo));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            LoopStep s;
            s.layer = l;
            s.pass = 0;
            s.gdn_slot = base_gdn[(size_t) l];
            s.qsa_slot = base_qsa[(size_t) l];
            s.materialize_after = (l == n_layers - 1) || (l == layer_hi - 1 && layer_hi < n_layers);
            s.pending_before = (l > layer_lo);
            out.push_back(s);
        }
        return out;
    }

    // Extra slots in SessionState immediately follow this stage's base range [ord0, ord0 + base_range).
    int64_t next_extra_gdn = layer_hi - layer_hi / I;
    int64_t next_extra_qsa = layer_hi / I;
    // Prelude + Core pass 0
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, (int64_t) la.core_end); ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        s.save_anchor_before = (layer_lo == la.core_start && l == la.core_start);
        s.save_anchor_after = (l == la.core_start - 1 && layer_hi >= la.core_end);
        s.save_mprev_after = (l == la.core_end - 1 && layer_lo <= la.core_start);
        out.push_back(s);
    }
    // Extra passes p = 1..T-1 over [core_start, core_end)
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.num_passes; ++p) {
            for (int i = 0; i < la.core_len(); ++i) {
                const int64_t l = la.core_start + i;
                LoopStep s;
                s.layer = l;
                s.pass = p;
                s.core_step = i;
                if ((l % I) == (I - 1)) s.qsa_slot = next_extra_qsa++;
                else s.gdn_slot = next_extra_gdn++;
                s.run_workspace_entry = (i == 0);
                s.run_cross_pass_mixer = true;
                s.save_mprev_after = (i == la.core_len() - 1);
                out.push_back(s);
            }
        }
    }
    // Coda [core_end, layer_hi)
    for (int64_t l = std::max<int64_t>(layer_lo, (int64_t) la.core_end); l < layer_hi; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        out.push_back(s);
    }

    // Mark materialization and pending FFN write flags consistently across all step boundaries
    for (size_t idx = 0; idx < out.size(); ++idx) {
        LoopStep& cur = out[idx];
        const bool next_needs_r =
            (idx + 1 < out.size()) &&
            (out[idx + 1].run_workspace_entry || out[idx + 1].run_cross_pass_mixer || out[idx + 1].save_anchor_before);
        const bool stage_exit = (idx + 1 == out.size() && layer_hi < n_layers);
        cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || next_needs_r;
        cur.pending_before = (idx > 0) && !out[idx - 1].materialize_after;
    }
    return out;
}

void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream, int tok_off) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.entry_rank;
    const float one = 1.0f, zero = 0.0f, invs = loop_sm60::kF16InvScale;

    if (la.use_sm60) {
        const bool use_blas = (n_tok > loop_sm60::kMaxDecodeTok && st.blas != nullptr);
        if (use_blas) cublasSetStream(st.blas, cs);
        const bool cache_ns = (tok_off >= 0 && tok_off + n_tok <= kChunkTok);
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const float* a_ptr = anchor + (size_t) t0 * (size_t) hc_dim;
            const float* s_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
            float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;
            const size_t ns_off = cache_ns ? (size_t) (tok_off + t0) * (size_t) hc_dim : 0;
            float* ns_buf = st.d_ws_ns + ns_off;

            if (!use_blas && nt <= loop_sm60::kMaxDecodeTok && (hc_dim % 8) == 0 && (rank % 4) == 0) {
                loop_sm60::workspace_dual_unit_rmsnorm_f4_kernel<<<dim3((unsigned) (hc * 2), (unsigned) nt), 256, 0, cs>>>(
                    s_ptr, a_ptr, ns_buf, st.d_ws_na, nullptr, nullptr, st.d_ws_rms, n_embd, hc, kRmsEps);
                const int rpb = 4;
                const int sk = 2;
                const void* ea_ptr = la.use_fp16 ? (const void*) st.we.entry_a_f16 : (const void*) st.we.entry_a;
                const void* eb_ptr = la.use_fp16 ? (const void*) st.we.entry_b_t_f16 : (const void*) st.we.entry_b_t;
                loop_sm60::launch_workspace_proj_a_sm60(ns_buf, st.d_ws_na, ea_ptr, st.d_lora_tmp, hc_dim, rank, rpb,
                                                        sk, la.use_fp16, invs, nt, cs);
                loop_sm60::launch_workspace_combine_sm60(a_ptr, ns_buf, st.we.norm_s_w, st.d_ws_rms, st.d_lora_tmp,
                                                         eb_ptr, st.we.gs_eff[(size_t) pass_idx],
                                                         st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim,
                                                         rank, sk, la.use_fp16, invs, nt, cs);
            } else if (la.use_fp16) {
                __half* ns_h = st.d_ws_ns_f16 + ns_off;
                __half* na_h = reinterpret_cast<__half*>(st.d_ws_na);
                loop_sm60::workspace_dual_unit_rmsnorm_f4_kernel<<<dim3((unsigned) (hc * 2), (unsigned) nt), 256, 0, cs>>>(
                    s_ptr, a_ptr, ns_buf, nullptr, ns_h, na_h, st.d_ws_rms, n_embd, hc, kRmsEps);
                cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &invs, st.we.entry_a_f16, CUDA_R_16F,
                             2 * hc_dim, ns_h, CUDA_R_16F, hc_dim, &zero, st.d_lora_tmp, CUDA_R_32F, rank,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &invs, st.we.entry_a_f16 + hc_dim,
                             CUDA_R_16F, 2 * hc_dim, na_h, CUDA_R_16F, hc_dim, &one, st.d_lora_tmp, CUDA_R_32F, rank,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                const size_t tmp4 = (size_t) nt * (size_t) (rank >> 2);
                loop_sm60::f32_to_f16_rows_f4_kernel<<<(unsigned) ((tmp4 + 255) / 256), 256, 0, cs>>>(
                    st.d_lora_tmp, rank, st.d_lora_tmp_f16, rank, nt);
                cublasGemmEx(st.blas, CUBLAS_OP_N, CUBLAS_OP_N, hc_dim, nt, rank, &invs, st.we.entry_b_t_f16,
                             CUDA_R_16F, hc_dim, st.d_lora_tmp_f16, CUDA_R_16F, rank, &zero, st.d_ws_na, CUDA_R_32F,
                             hc_dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                loop_sm60::workspace_combine_unit_delta_f4_kernel<<<
                    dim3((unsigned) (((hc_dim >> 2) + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    a_ptr, ns_buf, st.we.norm_s_w, st.d_ws_rms, st.d_ws_na, st.we.gs_eff[(size_t) pass_idx],
                    st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim);
            } else {
                loop_sm60::workspace_dual_unit_rmsnorm_f4_kernel<<<dim3((unsigned) (hc * 2), (unsigned) nt), 256, 0, cs>>>(
                    s_ptr, a_ptr, ns_buf, st.d_ws_na, nullptr, nullptr, st.d_ws_rms, n_embd, hc, kRmsEps);
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a, 2 * hc_dim, ns_buf,
                            hc_dim, &zero, st.d_lora_tmp, rank);
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a + hc_dim,
                            2 * hc_dim, st.d_ws_na, hc_dim, &one, st.d_lora_tmp, rank);
                cublasSgemm(st.blas, CUBLAS_OP_N, CUBLAS_OP_N, hc_dim, nt, rank, &one, st.we.entry_b_t, hc_dim,
                            st.d_lora_tmp, rank, &zero, st.d_ws_na, hc_dim);
                loop_sm60::workspace_combine_unit_delta_f4_kernel<<<
                    dim3((unsigned) (((hc_dim >> 2) + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    a_ptr, ns_buf, st.we.norm_s_w, st.d_ws_rms, st.d_ws_na, st.we.gs_eff[(size_t) pass_idx],
                    st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim);
            }
        }
        return;
    }

    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    if (use_blas) cublasSetStream(st.blas, cs);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t) t0 * (size_t) hc_dim;
        const float* s_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            s_ptr, st.we.norm_s_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            a_ptr, st.we.norm_a_w, st.d_ws_na, st.d_ws_rms, n_embd, hc, kRmsEps);
        if (use_blas) {
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a, 2 * hc_dim,
                        st.d_ws_ns, hc_dim, &zero, st.d_lora_tmp, rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a + hc_dim, 2 * hc_dim,
                        st.d_ws_na, hc_dim, &one, st.d_lora_tmp, rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, st.we.entry_b, rank, st.d_lora_tmp,
                        rank, &zero, st.d_ws_na, hc_dim);
            workspace_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_ws_na, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim);
        } else {
            workspace_proj_a_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, st.d_ws_na, st.we.entry_a, st.d_lora_tmp, hc_dim, rank);
            workspace_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_lora_tmp, st.we.entry_b, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim, rank);
        }
    }
}

void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream, int tok_off) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const auto& mx = st.mixers[(size_t) core_step];
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.mixer_rank;
    const float one = 1.0f, zero = 0.0f, invs = loop_sm60::kF16InvScale;

    if (la.use_sm60) {
        const bool use_blas = (n_tok > loop_sm60::kMaxDecodeTok && st.blas != nullptr);
        if (use_blas) cublasSetStream(st.blas, cs);
        const bool cached_unit = (tok_off >= 0 && tok_off + n_tok <= kChunkTok);
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
            const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
            float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;
            const size_t ns_off = cached_unit ? (size_t) (tok_off + t0) * (size_t) hc_dim : 0;

            if (!use_blas && nt <= loop_sm60::kMaxDecodeTok && (hc_dim % 8) == 0 && (rank % 4) == 0) {
                float* ns_buf = st.d_ws_ns + ns_off;
                if (!cached_unit) {
                    loop_sm60::grouped_unit_rmsnorm_f4_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
                        mp_ptr, ns_buf, nullptr, nullptr, n_embd, hc, kRmsEps);
                }
                const int rpb = 4;
                const int sk = 2;
                const void* ma_ptr = la.use_fp16 ? (const void*) mx.mix_a_f16 : (const void*) mx.mix_a;
                const void* mb_ptr = la.use_fp16 ? (const void*) mx.mix_b_t_f16 : (const void*) mx.mix_b_t;
                loop_sm60::launch_proj_a_sm60(ns_buf, hc_dim, ma_ptr, st.d_lora_tmp, hc_dim, rank, rpb, sk, la.use_fp16,
                                              invs, nt, cs);
                loop_sm60::launch_mixer_combine_sm60(x_ptr, st.d_lora_tmp, mb_ptr, mx.g_eff[(size_t) pass_idx],
                                                     mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim, rank, sk, la.use_fp16,
                                                     invs, nt, cs);
            } else if (la.use_fp16) {
                __half* ns_h = st.d_ws_ns_f16 + ns_off;
                if (!cached_unit) {
                    loop_sm60::grouped_unit_rmsnorm_f4_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
                        mp_ptr, nullptr, ns_h, nullptr, n_embd, hc, kRmsEps);
                }
                cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &invs, mx.mix_a_f16, CUDA_R_16F,
                             hc_dim, ns_h, CUDA_R_16F, hc_dim, &zero, st.d_lora_tmp, CUDA_R_32F, rank,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                const size_t tmp4 = (size_t) nt * (size_t) (rank >> 2);
                loop_sm60::f32_to_f16_rows_f4_kernel<<<(unsigned) ((tmp4 + 255) / 256), 256, 0, cs>>>(
                    st.d_lora_tmp, rank, st.d_lora_tmp_f16, rank, nt);
                cublasGemmEx(st.blas, CUBLAS_OP_N, CUBLAS_OP_N, hc_dim, nt, rank, &invs, mx.mix_b_t_f16, CUDA_R_16F,
                             hc_dim, st.d_lora_tmp_f16, CUDA_R_16F, rank, &zero, st.d_ws_na, CUDA_R_32F, hc_dim,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                loop_sm60::mixer_combine_dk1_delta_f4_kernel<<<
                    dim3((unsigned) (((hc_dim >> 2) + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
            } else {
                float* ns_buf = st.d_ws_ns + ns_off;
                if (!cached_unit) {
                    loop_sm60::grouped_unit_rmsnorm_f4_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
                        mp_ptr, ns_buf, nullptr, nullptr, n_embd, hc, kRmsEps);
                }
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim, ns_buf, hc_dim,
                            &zero, st.d_lora_tmp, rank);
                cublasSgemm(st.blas, CUBLAS_OP_N, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b_t, hc_dim,
                            st.d_lora_tmp, rank, &zero, st.d_ws_na, hc_dim);
                loop_sm60::mixer_combine_dk1_delta_f4_kernel<<<
                    dim3((unsigned) (((hc_dim >> 2) + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
            }
        }
        return;
    }

    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    if (use_blas) cublasSetStream(st.blas, cs);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
        const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            mp_ptr, mx.norm_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        if (use_blas) {
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim, st.d_ws_ns,
                        hc_dim, &zero, st.d_lora_tmp, rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, rank, st.d_lora_tmp, rank,
                        &zero, st.d_ws_na, hc_dim);
            mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, hc_dim, mx.mix_a, st.d_lora_tmp, hc_dim, rank);
            mixer_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, st.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                hc_dim, rank);
        }
    }
}

void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    const LoopLoraPair* lp = la.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    const float one = 1.0f, zero = 0.0f, invs = loop_sm60::kF16InvScale;

    if (la.use_sm60) {
        const bool use_blas = (n_tok > loop_sm60::kMaxDecodeTok && st.blas != nullptr);
        if (use_blas) cublasSetStream(st.blas, cs);
        const void* a_ptr = la.use_fp16 ? (const void*) lp->a_f16 : (const void*) lp->a;
        const void* bt_ptr = la.use_fp16 ? (const void*) lp->b_t_f16 : (const void*) lp->b_t;
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const float* xp = x + (size_t) t0 * (size_t) x_ld;
            float* yp = y + (size_t) t0 * (size_t) y_ld;
            if (!use_blas && nt <= loop_sm60::kMaxDecodeTok && (lp->in_dim % 8) == 0 && (x_ld % 4) == 0 &&
                (lp->out_dim % 2) == 0 && (y_ld % 2) == 0) {
                const int rpb = loop_sm60::pick_proj_a_rpb(lp->rank);
                const int sk = loop_sm60::pick_proj_a_split_k(lp->in_dim, lp->rank, rpb);
                loop_sm60::launch_proj_a_sm60(xp, x_ld, a_ptr, tmp, lp->in_dim, lp->rank, rpb, sk, la.use_fp16, invs,
                                              nt, cs);
                loop_sm60::launch_proj_b_add_sm60(tmp, lp->rank, 0, bt_ptr, yp, y_ld, lp->out_dim, lp->rank, sk,
                                                  la.use_fp16, invs, nt, cs);
            } else if (la.use_fp16) {
                __half* xh = reinterpret_cast<__half*>(st.d_ws_na);
                const size_t n4 = (size_t) nt * (size_t) (lp->in_dim >> 2);
                loop_sm60::f32_to_f16_rows_f4_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, cs>>>(xp, x_ld, xh,
                                                                                                    lp->in_dim, nt);
                cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &invs, lp->a_f16, CUDA_R_16F,
                             lp->in_dim, xh, CUDA_R_16F, lp->in_dim, &zero, tmp, CUDA_R_32F, lp->rank,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                const size_t tmp4 = (size_t) nt * (size_t) (lp->rank >> 2);
                loop_sm60::f32_to_f16_rows_f4_kernel<<<(unsigned) ((tmp4 + 255) / 256), 256, 0, cs>>>(
                    tmp, lp->rank, st.d_lora_tmp_f16, lp->rank, nt);
                cublasGemmEx(st.blas, CUBLAS_OP_N, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &invs, lp->b_t_f16,
                             CUDA_R_16F, lp->out_dim, st.d_lora_tmp_f16, CUDA_R_16F, lp->rank, &one, yp, CUDA_R_32F,
                             y_ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            } else {
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp,
                            x_ld, &zero, tmp, lp->rank);
                cublasSgemm(st.blas, CUBLAS_OP_N, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_t, lp->out_dim,
                            tmp, lp->rank, &one, yp, y_ld);
            }
        }
        return;
    }

    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    if (use_blas) cublasSetStream(st.blas, cs);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp, x_ld,
                        &zero, tmp, lp->rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    const LoopLoraPair* lp = la.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    const float one = 1.0f, zero = 0.0f, invs = loop_sm60::kF16InvScale;

    if (la.use_sm60) {
        const bool use_blas = (n_tok > loop_sm60::kMaxDecodeTok && st.blas != nullptr);
        if (use_blas) cublasSetStream(st.blas, cs);
        const void* a_ptr = la.use_fp16 ? (const void*) lp->a_f16 : (const void*) lp->a;
        const void* bt_ptr = la.use_fp16 ? (const void*) lp->b_t_f16 : (const void*) lp->b_t;
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
            float* yp = y + (size_t) t0 * (size_t) y_ld;
            if (!use_blas && nt <= loop_sm60::kMaxDecodeTok && (lp->in_dim % 8) == 0 && (x_ld % 8) == 0 &&
                (lp->out_dim % 2) == 0 && (y_ld % 2) == 0) {
                const int rpb = ((lp->rank % 2) == 0) ? 2 : 1;
                const int sk = loop_sm60::pick_proj_a_split_k(lp->in_dim, lp->rank, rpb);
                loop_sm60::launch_proj_a_in16_sm60(xp, x_ld, a_ptr, tmp, lp->in_dim, lp->rank, rpb, sk, la.use_fp16,
                                                   invs, nt, cs);
                loop_sm60::launch_proj_b_add_sm60(tmp, lp->rank, 0, bt_ptr, yp, y_ld, lp->out_dim, lp->rank, sk,
                                                  la.use_fp16, invs, nt, cs);
            } else if (la.use_fp16) {
                // Direct FP16 input x_f16 -> ZERO FP16->FP32 staging!
                cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &invs, lp->a_f16, CUDA_R_16F,
                             lp->in_dim, xp, CUDA_R_16F, x_ld, &zero, tmp, CUDA_R_32F, lp->rank, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT);
                const size_t tmp4 = (size_t) nt * (size_t) (lp->rank >> 2);
                loop_sm60::f32_to_f16_rows_f4_kernel<<<(unsigned) ((tmp4 + 255) / 256), 256, 0, cs>>>(
                    tmp, lp->rank, st.d_lora_tmp_f16, lp->rank, nt);
                cublasGemmEx(st.blas, CUBLAS_OP_N, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &invs, lp->b_t_f16,
                             CUDA_R_16F, lp->out_dim, st.d_lora_tmp_f16, CUDA_R_16F, lp->rank, &one, yp, CUDA_R_32F,
                             y_ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            } else {
                const size_t total = (size_t) nt * (size_t) lp->in_dim;
                f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(xp, x_ld, st.d_f16_tmp,
                                                                                         lp->in_dim, nt);
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim,
                            st.d_f16_tmp, lp->in_dim, &zero, tmp, lp->rank);
                cublasSgemm(st.blas, CUBLAS_OP_N, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_t, lp->out_dim,
                            tmp, lp->rank, &one, yp, y_ld);
            }
        }
        return;
    }

    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr && st.d_f16_tmp != nullptr &&
                           lp->in_dim <= st.max_f16_in_dim);
    if (use_blas) cublasSetStream(st.blas, cs);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            const size_t total = (size_t) nt * (size_t) lp->in_dim;
            f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(xp, x_ld, st.d_f16_tmp,
                                                                                     lp->in_dim, nt);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim,
                        st.d_f16_tmp, lp->in_dim, &zero, tmp, lp->rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            lora_proj_a_f16_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

// ---- Fused sm_60 multi-target decode helpers (n_tok <= 8) ----

void loop_gdn_in_proj_a(const float* x, int x_ld, int pass, int64_t layer, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (n_tok <= 0 || n_tok > loop_sm60::kMaxDecodeTok) return;
    const LoopLoraPair* lp = la.lora(pass, layer, LoopTarget::kGdnQkv);
    if (!lp) return;
    LoopAdapterStore& st = current_store();
    const int tot_rank = lp->rank * 4;
    const void* a_ptr = la.use_fp16 ? (const void*) lp->a_f16 : (const void*) lp->a;
    loop_sm60::launch_proj_a_sm60(x, x_ld, a_ptr, st.d_lora_tmp, lp->in_dim, tot_rank, 2, 2, la.use_fp16,
                                  loop_sm60::kF16InvScale, n_tok, static_cast<cudaStream_t>(stream));
}

void loop_gdn_in_apply_qkv(float* qkv, int qkv_ld, int pass, int64_t layer, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (n_tok <= 0 || n_tok > loop_sm60::kMaxDecodeTok) return;
    const LoopLoraPair* lp = la.lora(pass, layer, LoopTarget::kGdnQkv);
    if (!lp) return;
    LoopAdapterStore& st = current_store();
    const void* bt_ptr = la.use_fp16 ? (const void*) lp->b_t_f16 : (const void*) lp->b_t;
    loop_sm60::launch_proj_b_add_sm60(st.d_lora_tmp, lp->rank * 4, 0, bt_ptr, qkv, qkv_ld, lp->out_dim, lp->rank, 2,
                                      la.use_fp16, loop_sm60::kF16InvScale, n_tok, static_cast<cudaStream_t>(stream));
}

void loop_gdn_in_apply_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                                   float* gate_out, float* beta_out, int hv, int pass, int64_t layer, int n_tok,
                                   void* stream) {
    const LoopAdapter& la = g_pub;
    if (n_tok <= 0 || n_tok > loop_sm60::kMaxDecodeTok) return;
    const LoopLoraPair* lpa = la.lora(pass, layer, LoopTarget::kGdnA);
    const LoopLoraPair* lpb = la.lora(pass, layer, LoopTarget::kGdnB);
    if (!lpa || !lpb) return;
    LoopAdapterStore& st = current_store();
    const int r = lpa->rank;
    const void* bta = la.use_fp16 ? (const void*) lpa->b_t_f16 : (const void*) lpa->b_t;
    const void* btb = la.use_fp16 ? (const void*) lpb->b_t_f16 : (const void*) lpb->b_t;
    loop_sm60::launch_gdn_ab_lora_epilogue_sm60(alpha, beta, st.d_lora_tmp, r * 4, r * 2, r * 3, bta, btb, r, r, 2,
                                                la.use_fp16, loop_sm60::kF16InvScale, dt, ssm_a, gate_out, beta_out, hv,
                                                n_tok, static_cast<cudaStream_t>(stream));
}

void loop_gdn_in_apply_z(float* z, int z_ld, int pass, int64_t layer, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (n_tok <= 0 || n_tok > loop_sm60::kMaxDecodeTok) return;
    const LoopLoraPair* lp = la.lora(pass, layer, LoopTarget::kGdnZ);
    if (!lp) return;
    LoopAdapterStore& st = current_store();
    const void* bt_ptr = la.use_fp16 ? (const void*) lp->b_t_f16 : (const void*) lp->b_t;
    loop_sm60::launch_proj_b_add_sm60(st.d_lora_tmp, lp->rank * 4, lp->rank, bt_ptr, z, z_ld, lp->out_dim, lp->rank, 2,
                                      la.use_fp16, loop_sm60::kF16InvScale, n_tok, static_cast<cudaStream_t>(stream));
}

void loop_qsa_in_proj_a(const float* x, int x_ld, int pass, int64_t layer, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (n_tok <= 0 || n_tok > loop_sm60::kMaxDecodeTok) return;
    const LoopLoraPair* lp = la.lora(pass, layer, LoopTarget::kQsaQ);
    if (!lp) return;
    LoopAdapterStore& st = current_store();
    const int tot_rank = lp->rank * 3;
    const void* a_ptr = la.use_fp16 ? (const void*) lp->a_f16 : (const void*) lp->a;
    loop_sm60::launch_proj_a_sm60(x, x_ld, a_ptr, st.d_lora_tmp, lp->in_dim, tot_rank, 2, 2, la.use_fp16,
                                  loop_sm60::kF16InvScale, n_tok, static_cast<cudaStream_t>(stream));
}

void loop_qsa_in_apply(float* y, int y_ld, int pass, int64_t layer, LoopTarget target, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (n_tok <= 0 || n_tok > loop_sm60::kMaxDecodeTok) return;
    const LoopLoraPair* lp = la.lora(pass, layer, target);
    if (!lp) return;
    int slot = 0;
    if (target == LoopTarget::kQsaK) slot = 1;
    else if (target == LoopTarget::kQsaV) slot = 2;
    LoopAdapterStore& st = current_store();
    const void* bt_ptr = la.use_fp16 ? (const void*) lp->b_t_f16 : (const void*) lp->b_t;
    loop_sm60::launch_proj_b_add_sm60(st.d_lora_tmp, lp->rank * 3, slot * lp->rank, bt_ptr, y, y_ld, lp->out_dim,
                                      lp->rank, 2, la.use_fp16, loop_sm60::kF16InvScale, n_tok,
                                      static_cast<cudaStream_t>(stream));
}

void loop_sh_gu_lora_add(const float* x, int x_ld, float* gate, int gate_ld, float* up, int up_ld, int pass,
                         int64_t layer, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (n_tok <= 0) return;
    if (!la.has_sh_gu_fused(pass, layer) || n_tok > loop_sm60::kMaxDecodeTok) {
        loop_lora_add(x, x_ld, gate, gate_ld, pass, layer, LoopTarget::kShGate, n_tok, stream);
        loop_lora_add(x, x_ld, up, up_ld, pass, layer, LoopTarget::kShUp, n_tok, stream);
        return;
    }
    const LoopLoraPair* lg = la.lora(pass, layer, LoopTarget::kShGate);
    const LoopLoraPair* lu = la.lora(pass, layer, LoopTarget::kShUp);
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int r = lg->rank;
    const int tot_rank = r * 2;
    const int sk = 4;  // 16 row-blocks * 4 = 64 blocks saturating 56 GP100 SMs
    const void* a_ptr = la.use_fp16 ? (const void*) lg->a_f16 : (const void*) lg->a;
    const void* btg = la.use_fp16 ? (const void*) lg->b_t_f16 : (const void*) lg->b_t;
    const void* btu = la.use_fp16 ? (const void*) lu->b_t_f16 : (const void*) lu->b_t;
    loop_sm60::launch_proj_a_sm60(x, x_ld, a_ptr, st.d_sh_lora_tmp, lg->in_dim, tot_rank, 2, sk, la.use_fp16,
                                  loop_sm60::kF16InvScale, n_tok, cs);
    loop_sm60::launch_proj_b_add_pair_sm60(st.d_sh_lora_tmp, tot_rank, btg, btu, gate, gate_ld, up, up_ld, lg->out_dim,
                                           r, sk, la.use_fp16, loop_sm60::kF16InvScale, n_tok, cs);
}

void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int n = n_tok * hv;
    gdn_ab_epilogue_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok);
}

void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || omega == 0.0f || n_tok <= 0) return;
    loop_cd_hidden_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        m_cur, m_ref, R_out, omega, (int) la.n_embd, (int) la.hc);
}

void loop_dflash_bridge_apply(float* taps, int tap_ld, int64_t layer, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.has_dflash_bridge(layer) || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    const DFlashBridgeDev& br = st.dflash_bridges[(size_t) layer];
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int n_embd = (int) la.n_embd;
    const float one = 1.0f, zero = 0.0f, invs = loop_sm60::kF16InvScale;

    if (la.use_sm60) {
        const bool use_blas = (n_tok > loop_sm60::kMaxDecodeTok && st.blas != nullptr);
        if (use_blas) cublasSetStream(st.blas, cs);
        const void* pa_ptr = la.use_fp16 ? (const void*) br.proj_a_f16 : (const void*) br.proj_a;
        const void* pb_ptr = la.use_fp16 ? (const void*) br.proj_b_t_f16 : (const void*) br.proj_b_t;
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            float* tp = taps + (size_t) t0 * (size_t) tap_ld;
            // Always use transient st.d_ws_na (NEVER st.d_ws_ns, which caches unit m_prev across core steps!).
            if (!use_blas && nt <= loop_sm60::kMaxDecodeTok && (tap_ld % 4) == 0 && (n_embd % 8) == 0) {
                loop_sm60::strided_unit_rmsnorm_f4_kernel<<<dim3(1u, (unsigned) nt), 256, 0, cs>>>(
                    tp, tap_ld, st.d_ws_na, nullptr, n_embd, kBridgeRmsEps);
                const int rpb = loop_sm60::pick_proj_a_rpb(br.rank);
                const int sk = loop_sm60::pick_proj_a_split_k(n_embd, br.rank, rpb);
                loop_sm60::launch_proj_a_sm60(st.d_ws_na, n_embd, pa_ptr, st.d_lora_tmp, n_embd, br.rank, rpb, sk,
                                              la.use_fp16, invs, nt, cs);
                loop_sm60::launch_proj_b_add_sm60(st.d_lora_tmp, br.rank, 0, pb_ptr, tp, tap_ld, n_embd, br.rank, sk,
                                                  la.use_fp16, invs, nt, cs);
            } else if (la.use_fp16) {
                __half* nh = reinterpret_cast<__half*>(st.d_ws_na);
                loop_sm60::strided_unit_rmsnorm_f4_kernel<<<dim3(1u, (unsigned) nt), 256, 0, cs>>>(
                    tp, tap_ld, nullptr, nh, n_embd, kBridgeRmsEps);
                cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, br.rank, nt, n_embd, &invs, br.proj_a_f16, CUDA_R_16F,
                             n_embd, nh, CUDA_R_16F, n_embd, &zero, st.d_lora_tmp, CUDA_R_32F, br.rank,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                const size_t tmp4 = (size_t) nt * (size_t) (br.rank >> 2);
                loop_sm60::f32_to_f16_rows_f4_kernel<<<(unsigned) ((tmp4 + 255) / 256), 256, 0, cs>>>(
                    st.d_lora_tmp, br.rank, st.d_lora_tmp_f16, br.rank, nt);
                cublasGemmEx(st.blas, CUBLAS_OP_N, CUBLAS_OP_N, n_embd, nt, br.rank, &invs, br.proj_b_t_f16, CUDA_R_16F,
                             n_embd, st.d_lora_tmp_f16, CUDA_R_16F, br.rank, &one, tp, CUDA_R_32F, tap_ld,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            } else {
                loop_sm60::strided_unit_rmsnorm_f4_kernel<<<dim3(1u, (unsigned) nt), 256, 0, cs>>>(
                    tp, tap_ld, st.d_ws_na, nullptr, n_embd, kBridgeRmsEps);
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, br.rank, nt, n_embd, &one, br.proj_a, n_embd, st.d_ws_na,
                            n_embd, &zero, st.d_lora_tmp, br.rank);
                cublasSgemm(st.blas, CUBLAS_OP_N, CUBLAS_OP_N, n_embd, nt, br.rank, &one, br.proj_b_t, n_embd,
                            st.d_lora_tmp, br.rank, &one, tp, tap_ld);
            }
        }
        return;
    }

    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    if (use_blas) cublasSetStream(st.blas, cs);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        float* tp = taps + (size_t) t0 * (size_t) tap_ld;
        strided_rmsnorm_kernel<<<dim3(1u, (unsigned) nt), 256, 0, cs>>>(tp, tap_ld, br.norm_w, st.d_ws_na, n_embd,
                                                                        kBridgeRmsEps);
        if (use_blas) {
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, br.rank, nt, n_embd, &one, br.proj_a, n_embd, st.d_ws_na,
                        n_embd, &zero, st.d_lora_tmp, br.rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, n_embd, nt, br.rank, &one, br.proj_b, br.rank, st.d_lora_tmp,
                        br.rank, &one, tp, tap_ld);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) br.rank, (unsigned) nt), 256, 0, cs>>>(st.d_ws_na, n_embd,
                                                                                            br.proj_a, st.d_lora_tmp,
                                                                                            n_embd, br.rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                st.d_lora_tmp, br.proj_b, tp, tap_ld, n_embd, br.rank);
        }
    }
}

}  // namespace strata::kernels
