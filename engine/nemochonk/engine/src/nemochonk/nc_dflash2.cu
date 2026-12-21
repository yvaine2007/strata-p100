// engine/src/nemochonk/nc_dflash2.cu - Native CUDA DFlash2 speculative drafter (Q4_P / Q8_P, conv_k=4, no_rope, CandidateSelector).
#include "nc_dflash2.hpp"
#include "nc_safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

namespace strata::nemochonk {
namespace {

// ---- Minimal JSON helpers for config.json ----
bool read_file_str(const std::string& path, std::string& out) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    out = ss.str();
    return true;
}

bool json_find_key_pos(const std::string& s, const std::string& key, size_t& pos_out, size_t start = 0) {
    std::string pat = "\"" + key + "\"";
    size_t p = start;
    while (true) {
        p = s.find(pat, p);
        if (p == std::string::npos) return false;
        size_t q = p + pat.size();
        while (q < s.size() && (s[q] == ' ' || s[q] == '\t' || s[q] == '\r' || s[q] == '\n')) ++q;
        if (q < s.size() && s[q] == ':') {
            pos_out = q + 1;
            return true;
        }
        p += pat.size();
    }
}

int json_int(const std::string& s, const std::string& key, int def_val, size_t start = 0) {
    size_t p = 0;
    if (!json_find_key_pos(s, key, p, start)) return def_val;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    return std::atoi(s.c_str() + p);
}

float json_float(const std::string& s, const std::string& key, float def_val, size_t start = 0) {
    size_t p = 0;
    if (!json_find_key_pos(s, key, p, start)) return def_val;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    return std::strtof(s.c_str() + p, nullptr);
}

std::vector<int> json_int_array(const std::string& s, const std::string& key, size_t start = 0) {
    std::vector<int> out;
    size_t p = 0;
    if (!json_find_key_pos(s, key, p, start)) return out;
    size_t lb = s.find('[', p);
    size_t rb = s.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return out;
    std::string sub = s.substr(lb + 1, rb - lb - 1);
    const char* cur = sub.c_str();
    while (*cur) {
        while (*cur && (*cur == ' ' || *cur == ',' || *cur == '\n' || *cur == '\r' || *cur == '\t')) ++cur;
        if (!*cur) break;
        char* endp = nullptr;
        long v = std::strtol(cur, &endp, 10);
        if (endp == cur) break;
        out.push_back((int)v);
        cur = endp;
    }
    return out;
}

std::vector<std::string> json_str_array(const std::string& s, const std::string& key, size_t start = 0) {
    std::vector<std::string> out;
    size_t p = 0;
    if (!json_find_key_pos(s, key, p, start)) return out;
    size_t lb = s.find('[', p);
    size_t rb = s.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return out;
    size_t cur = lb + 1;
    while (cur < rb) {
        size_t q0 = s.find('"', cur);
        if (q0 == std::string::npos || q0 >= rb) break;
        size_t q1 = s.find('"', q0 + 1);
        if (q1 == std::string::npos || q1 >= rb) break;
        out.push_back(s.substr(q0 + 1, q1 - q0 - 1));
        cur = q1 + 1;
    }
    return out;
}

// ---- Planar Q4_P (4-bit symmetric block-32, 256B-aligned nibbles + fp16 scales) ----
inline size_t q4p_qs_bytes(int N, int K) noexcept {
    return (((size_t)N * (size_t)(K >> 1)) + 255u) & ~size_t(255);
}

struct Df2Mat {
    bool is_q8 = false;
    uint8_t* raw = nullptr;
    int N = 0;
    int K = 0;
};

__device__ __forceinline__ float df2_bf16_to_f32(__nv_bfloat16 x) {
    unsigned short raw;
    memcpy(&raw, &x, sizeof(raw));
    return __uint_as_float(((unsigned int)raw) << 16);
}

__device__ __forceinline__ __nv_bfloat16 df2_f32_to_bf16(float x) {
    unsigned int bits = __float_as_uint(x);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    unsigned short raw = (unsigned short)(bits >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, sizeof(out));
    return out;
}

__device__ __forceinline__ float df2_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// Q4_P GEMV for M <= 8 (2 rows/warp, 16 elems/lane -> 64-bit uint2 nibble load)
template <typename OutT, int MC, int R>
__global__ void __launch_bounds__(128, 4)
k_q4p_gemv_t(const __nv_bfloat16* __restrict__ A,
             const uint8_t* __restrict__ qs_base,
             const uint16_t* __restrict__ d_base,
             OutT* __restrict__ C, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (row0 >= N) return;
    const int nb = K >> 5;
    const int half_K = K >> 1;
    const uint8_t* qs_r[R];
    const uint16_t* d_r[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        qs_r[r] = (row < N) ? (qs_base + (size_t)row * half_K) : nullptr;
        d_r[r]  = (row < N) ? (d_base  + (size_t)row * nb) : nullptr;
    }
    float acc[R][MC];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
    }
    const int bl   = lane >> 1;
    const int half = lane & 1;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            const int elem_off = (b << 5) + (half << 4);
            const int byte_off = (b << 4) + (half << 3);
            float dw[R];
            float wf[R][16];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (qs_r[r]) {
                    dw[r] = __half2float(__ushort_as_half(__ldg(d_r[r] + b)));
                    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(qs_r[r] + byte_off));
                    const uint32_t words[2] = {qv.x, qv.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t w = words[u];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t byte_v = (w >> (j * 8)) & 0xFFu;
                            wf[r][u * 8 + j * 2 + 0] = (float)((int)(byte_v & 0x0Fu) - 8);
                            wf[r][u * 8 + j * 2 + 1] = (float)((int)(byte_v >> 4) - 8);
                        }
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const uint4* ap = reinterpret_cast<const uint4*>(A + (int64_t)m * K + elem_off);
                const uint4 av0 = __ldg(ap);
                const uint4 av1 = __ldg(ap + 1);
                const __nv_bfloat16* ab0 = reinterpret_cast<const __nv_bfloat16*>(&av0);
                const __nv_bfloat16* ab1 = reinterpret_cast<const __nv_bfloat16*>(&av1);
                float af[16];
                #pragma unroll
                for (int i = 0; i < 8; ++i) af[i]     = df2_bf16_to_f32(ab0[i]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) af[i + 8] = df2_bf16_to_f32(ab1[i]);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (qs_r[r]) {
                        float s = af[0] * wf[r][0];
                        #pragma unroll
                        for (int i = 1; i < 16; ++i) s = fmaf(af[i], wf[r][i], s);
                        acc[r][m] = fmaf(s, dw[r], acc[r][m]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                float s = df2_warp_sum(acc[r][m]);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                    else C[(int64_t)m * N + row] = df2_f32_to_bf16(s);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8)
k_dequant_q4p_f16(const uint8_t* __restrict__ qs_base, const uint16_t* __restrict__ d_base,
                  __half* __restrict__ dst, int64_t nb) {
    const int64_t b = (int64_t)blockIdx.x * 16 + (threadIdx.x >> 3);
    const int g = threadIdx.x & 7;
    if (b >= nb) return;
    const float d = __half2float(__ushort_as_half(__ldg(d_base + b)));
    const uint16_t q2 = __ldg(reinterpret_cast<const uint16_t*>(qs_base + b * 16 + g * 2));
    const float f0 = d * (float)((int)(q2 & 0x0Fu) - 8);
    const float f1 = d * (float)((int)((q2 >> 4) & 0x0Fu) - 8);
    const float f2 = d * (float)((int)((q2 >> 8) & 0x0Fu) - 8);
    const float f3 = d * (float)((int)((q2 >> 12) & 0x0Fu) - 8);
    const __half2 h01 = __floats2half2_rn(f0, f1);
    const __half2 h23 = __floats2half2_rn(f2, f3);
    uint2 out2;
    memcpy(&out2.x, &h01, 4);
    memcpy(&out2.y, &h23, 4);
    reinterpret_cast<uint2*>(dst + b * 32)[g] = out2;
}

__global__ void k_df2_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(df2_bf16_to_f32(in[i]));
}

__global__ void k_df2_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = df2_f32_to_bf16(__half2float(in[i]));
}

template <typename OutT>
void df2_linear(cublasHandle_t cublas, const __nv_bfloat16* A, const Df2Mat& W, OutT* C,
                int M, __nv_bfloat16* deq_scratch, cudaStream_t stream) {
    if (M <= 0) return;
    if (W.is_q8) {
        NcLinearWeight lw{};
        lw.qtype = NcQuantType::Q8_P;
        lw.raw = W.raw;
        lw.N = W.N;
        lw.K = W.K;
        if constexpr (sizeof(OutT) == 4) {
            for (int m = 0; m < M; m += 8) {
                int mc = (M - m < 8) ? (M - m) : 8;
                nc_kquant_linear_f32(cublas, A + (int64_t)m * W.K, nullptr, lw, C + (int64_t)m * W.N, mc, deq_scratch, nullptr, stream, 0);
            }
        } else {
            if (M <= 16) {
                for (int m = 0; m < M; m += 8) {
                    int mc = (M - m < 8) ? (M - m) : 8;
                    nc_kquant_linear(cublas, A + (int64_t)m * W.K, nullptr, lw, C + (int64_t)m * W.N, mc, deq_scratch, nullptr, stream, 0);
                }
            } else {
                nc_kquant_linear(cublas, A, nullptr, lw, C, M, deq_scratch, nullptr, stream, 0);
            }
        }
        return;
    }
    const uint8_t* qs_base = W.raw;
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(W.raw + q4p_qs_bytes(W.N, W.K));
    if (M <= 16 || deq_scratch == nullptr) {
        const int grid = (W.N + 7) / 8;
        for (int m = 0; m < M; m += 8) {
            const int mc = (M - m < 8) ? (M - m) : 8;
            const __nv_bfloat16* Am = A + (int64_t)m * W.K;
            OutT* Cm = C + (int64_t)m * W.N;
            switch (mc) {
                case 1: k_q4p_gemv_t<OutT, 1, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, Cm, W.N, W.K); break;
                case 2: k_q4p_gemv_t<OutT, 2, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, Cm, W.N, W.K); break;
                case 3: k_q4p_gemv_t<OutT, 3, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, Cm, W.N, W.K); break;
                case 4: k_q4p_gemv_t<OutT, 4, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, Cm, W.N, W.K); break;
                case 5: k_q4p_gemv_t<OutT, 5, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, Cm, W.N, W.K); break;
                case 6: k_q4p_gemv_t<OutT, 6, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, Cm, W.N, W.K); break;
                case 7: k_q4p_gemv_t<OutT, 7, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, Cm, W.N, W.K); break;
                default: k_q4p_gemv_t<OutT, 8, 2><<<grid, 128, 0, stream>>>(Am, qs_base, d_base, Cm, W.N, W.K); break;
            }
        }
        return;
    }
    // Prefill M > 16: dequant Q4_P -> F16 and run cublasHgemm
    __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
    __half* a_f16 = w_f16 + (int64_t)W.N * W.K;
    __half* c_f16 = a_f16 + (int64_t)M * W.K;
    const int64_t nb = ((int64_t)W.N * W.K) >> 5;
    k_dequant_q4p_f16<<<(int)((nb + 15) / 16), 128, 0, stream>>>(qs_base, d_base, w_f16, nb);
    k_df2_bf16_to_f16<<<(int)(((int64_t)M * W.K + 255) / 256), 256, 0, stream>>>(A, a_f16, (int64_t)M * W.K);
    cublasSetStream(cublas, stream);
    const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
    cublasHgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &ha1, w_f16, W.K, a_f16, W.K, &hb0, c_f16, W.N);
    if constexpr (sizeof(OutT) == 2) {
        k_df2_f16_to_bf16<<<(int)(((int64_t)M * W.N + 255) / 256), 256, 0, stream>>>(c_f16, reinterpret_cast<__nv_bfloat16*>(C), (int64_t)M * W.N);
    }
}

// ---- DFlash2 Specialized Kernels ----

// Build [B, H] initial embeddings: row 0 = anchor_emb, rows 1..B-1 = mask_emb
__global__ void k_df2_init_emb(const __nv_bfloat16* __restrict__ anchor_emb,
                               const __nv_bfloat16* __restrict__ mask_emb,
                               __nv_bfloat16* __restrict__ out, int B, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    const int b = idx / H;
    const int c = idx - b * H;
    out[idx] = (b == 0) ? anchor_emb[c] : mask_emb[c];
}

// Grouped dynamic convolution: x[B, H], dyn[B, 2, ks, groups] (we pick slice 0 or 1), base[ks, H]
// dyn layout: [B, 2 * ks * groups], slice = 0 or 1
__global__ void k_df2_dyn_conv(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ dyn,
                               const __nv_bfloat16* __restrict__ base_k,
                               __nv_bfloat16* __restrict__ out,
                               int B, int H, int ks, int gs, int slice_idx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    const int b = idx / H;
    const int c = idx - b * H;
    const int groups = H / gs;
    const int g = c / gs;
    const int dyn_stride = 2 * ks * groups;
    const __nv_bfloat16* dyn_b = dyn + (size_t)b * dyn_stride + (size_t)slice_idx * ks * groups;
    float acc = 0.0f;
    for (int o = 0; o < ks; ++o) {
        if (b >= o) {
            const float xv = df2_bf16_to_f32(x[(size_t)(b - o) * H + c]);
            const float bv = df2_bf16_to_f32(base_k[((size_t)slice_idx * ks + o) * H + c]);
            const float dv = df2_bf16_to_f32(dyn_b[(size_t)o * groups + g]);
            acc = fmaf(bv + dv, xv, acc);
        }
    }
    out[idx] = df2_f32_to_bf16(acc);
}

// Residual add: dst[i] += src[i]
__global__ void k_df2_res_add(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = df2_f32_to_bf16(df2_bf16_to_f32(dst[i]) + df2_bf16_to_f32(src[i]));
}

// SwiGLU: out[i] = silu(gate[i]) * up[i] where qkv/gate_up is stacked per row [B, 2 * I]
__global__ void k_df2_swiglu_stacked(const __nv_bfloat16* __restrict__ gate_up,
                                     __nv_bfloat16* __restrict__ out, int B, int I) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * I) return;
    const int b = idx / I;
    const int c = idx - b * I;
    const float g = df2_bf16_to_f32(gate_up[(size_t)b * (2 * I) + c]);
    const float u = df2_bf16_to_f32(gate_up[(size_t)b * (2 * I) + I + c]);
    const float s = g / (1.0f + expf(-g));
    out[idx] = df2_f32_to_bf16(s * u);
}

// Per-head RMSNorm + optional RoPE on Q[T, NH*HD] or K[T, NKV*HD] from stacked [T, (NH+2*NKV)*HD]
// Also writes K (FP16) and V (FP16) directly into KV ring cache for context update or block!
__global__ void k_df2_qknorm_rope_kv(const __nv_bfloat16* __restrict__ qkv,
                                     const __nv_bfloat16* __restrict__ q_norm_w,
                                     const __nv_bfloat16* __restrict__ k_norm_w,
                                     __nv_bfloat16* __restrict__ q_out,
                                     __half* __restrict__ k_dst,
                                     __half* __restrict__ v_dst,
                                     int T, int pos0, int cap, int NH, int NKV, int HD,
                                     float eps, float rope_theta, bool apply_rope, bool write_q) {
    const int tot_heads = (write_q ? NH : 0) + NKV;
    const int h_idx = blockIdx.x; // 0..T*tot_heads-1
    const int t = h_idx / tot_heads;
    const int hh = h_idx - t * tot_heads;
    if (t >= T) return;

    const int lane = threadIdx.x; // 0..63 (handles 2 elems: lane and lane + 64 for HD=128)
    const int half_hd = HD >> 1;
    const int qkv_stride = (NH + 2 * NKV) * HD;

    const bool is_q = write_q && (hh < NH);
    const int kv_h = is_q ? 0 : (hh - (write_q ? NH : 0));
    const __nv_bfloat16* src = is_q
        ? (qkv + (size_t)t * qkv_stride + (size_t)hh * HD)
        : (qkv + (size_t)t * qkv_stride + (size_t)(NH + kv_h) * HD);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    const float x0 = df2_bf16_to_f32(src[lane]);
    const float x1 = df2_bf16_to_f32(src[lane + half_hd]);
    float ss = x0 * x0 + x1 * x1;
    __shared__ float s_buf[2];
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
    if ((lane & 31) == 0) s_buf[lane >> 5] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((s_buf[0] + s_buf[1]) / (float)HD + eps);

    float y0 = x0 * inv_rms * df2_bf16_to_f32(nw[lane]);
    float y1 = x1 * inv_rms * df2_bf16_to_f32(nw[lane + half_hd]);
    if (apply_rope) {
        const float freq = 1.0f / powf(rope_theta, (float)(2 * lane) / (float)HD);
        const float ang = (float)(pos0 + t) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const float ry0 = y0 * c - y1 * s;
        const float ry1 = y1 * c + y0 * s;
        y0 = ry0;
        y1 = ry1;
    }

    if (is_q) {
        __nv_bfloat16* dst = q_out + (size_t)t * (NH * HD) + (size_t)hh * HD;
        dst[lane] = df2_f32_to_bf16(y0);
        dst[lane + half_hd] = df2_f32_to_bf16(y1);
    } else {
        const int slot = (cap > 0) ? ((pos0 + t) % cap) : t;
        __half* kd = k_dst + (size_t)slot * (NKV * HD) + (size_t)kv_h * HD;
        kd[lane] = __float2half_rn(y0);
        kd[lane + half_hd] = __float2half_rn(y1);

        const __nv_bfloat16* vsrc = qkv + (size_t)t * qkv_stride + (size_t)(NH + NKV + kv_h) * HD;
        __half* vd = v_dst + (size_t)slot * (NKV * HD) + (size_t)kv_h * HD;
        vd[lane] = __float2half_rn(df2_bf16_to_f32(vsrc[lane]));
        vd[lane + half_hd] = __float2half_rn(df2_bf16_to_f32(vsrc[lane + half_hd]));
    }
}

// Non-causal DFlash2 attention over [lo..s-1] (in ring/cache) + [0..B-1] (in k_blk/v_blk).
// 1 block per (query_head, block_pos_b), 128 threads (4 warps) cooperate over key positions.
__global__ void __launch_bounds__(128, 4)
k_df2_attn(const __nv_bfloat16* __restrict__ q_blk,
           const __half* __restrict__ k_cache,
           const __half* __restrict__ v_cache,
           const __half* __restrict__ k_blk,
           const __half* __restrict__ v_blk,
           __nv_bfloat16* __restrict__ out,
           int s, int B, int cap, int win, int NH, int NKV, int HD, bool is_full) {
    const int q_h = blockIdx.x;
    const int b   = blockIdx.y;
    const int kv_h = q_h / (NH / NKV);
    const int tid = threadIdx.x; // 0..127 (each thread owns 1 dim d = tid for HD=128)
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const int q_pos = s + b;
    int lo = 0;
    if (!is_full) {
        lo = max(0, q_pos - win + 1);
    } else if (s > cap) {
        lo = s - cap;
    }
    const int n_ctx = max(0, s - lo);
    const int tot_k = n_ctx + B;

    const float qv = df2_bf16_to_f32(q_blk[(size_t)b * (NH * HD) + (size_t)q_h * HD + tid]) * rsqrtf((float)HD);

    // Compute online softmax across tot_k keys using shared memory reduction across 4 warps
    __shared__ float s_dot[4];
    float m_val = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (int ki = 0; ki < tot_k; ++ki) {
        const __half* kp;
        const __half* vp;
        if (ki < n_ctx) {
            const int k_pos = lo + ki;
            const int slot = k_pos % cap;
            kp = k_cache + (size_t)slot * (NKV * HD) + (size_t)kv_h * HD;
            vp = v_cache + (size_t)slot * (NKV * HD) + (size_t)kv_h * HD;
        } else {
            const int kb = ki - n_ctx;
            kp = k_blk + (size_t)kb * (NKV * HD) + (size_t)kv_h * HD;
            vp = v_blk + (size_t)kb * (NKV * HD) + (size_t)kv_h * HD;
        }
        float p = qv * __half2float(__ldg(kp + tid));
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
        if (lane == 0) s_dot[wid] = p;
        __syncthreads();
        const float score = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
        const float m_new = fmaxf(m_val, score);
        const float alpha = expf(m_val - m_new);
        const float beta  = expf(score - m_new);
        l_sum = l_sum * alpha + beta;
        o_acc = o_acc * alpha + beta * __half2float(__ldg(vp + tid));
        m_val = m_new;
    }

    out[(size_t)b * (NH * HD) + (size_t)q_h * HD + tid] = df2_f32_to_bf16((l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f);
}

// Fast 1-pass top-32 extraction per row of logits[M, V]
__global__ void k_df2_topk32(const float* __restrict__ logits, int V,
                             int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const float* row_p = logits + (size_t)row * V;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int   i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = row_p[i];
        if (v > v0) {
            v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = i;
        } else if (v > v1) {
            v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = i;
        } else if (v > v2) {
            v3 = v2; i3 = i2; v2 = v; i2 = i;
        } else if (v > v3) {
            v3 = v; i3 = i;
        }
    }
    __shared__ float sv[1024];
    __shared__ int   si[1024];
    sv[tid * 4 + 0] = v0; si[tid * 4 + 0] = i0;
    sv[tid * 4 + 1] = v1; si[tid * 4 + 1] = i1;
    sv[tid * 4 + 2] = v2; si[tid * 4 + 2] = i2;
    sv[tid * 4 + 3] = v3; si[tid * 4 + 3] = i3;
    __syncthreads();

    __shared__ float r_v[256];
    __shared__ int   r_p[256];
    for (int k = 0; k < 32; ++k) {
        float bv = -1e30f;
        int bp = 0;
        for (int j = 0; j < 4; ++j) {
            const int idx = tid * 4 + j;
            if (sv[idx] > bv) { bv = sv[idx]; bp = idx; }
        }
        r_v[tid] = bv;
        r_p[tid] = bp;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                if (r_v[tid + s] > r_v[tid]) {
                    r_v[tid] = r_v[tid + s];
                    r_p[tid] = r_p[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int best_idx = r_p[0];
            out_vals[row * 32 + k] = r_v[0];
            out_ids[row * 32 + k]  = si[best_idx];
            sv[best_idx] = -1e30f;
        }
        __syncthreads();
    }
}

}  // namespace

struct NcDFlash2::Impl {
    int dev_id = 0;
    bool use_q8 = false;
    int full_cap = 16384;

    std::vector<uint8_t*> dev_allocs;
    template <typename T>
    T* alloc(size_t count, std::string& err) {
        T* p = nullptr;
        size_t bytes = count * sizeof(T);
        if (bytes == 0) return nullptr;
        cudaError_t ce = cudaMalloc((void**)&p, bytes);
        if (ce != cudaSuccess) {
            err = std::string("NcDFlash2 cudaMalloc failed: ") + cudaGetErrorString(ce);
            return nullptr;
        }
        dev_allocs.push_back(reinterpret_cast<uint8_t*>(p));
        return p;
    }

    Df2Mat fc;
    __nv_bfloat16* hidden_norm_w = nullptr;
    __nv_bfloat16* final_norm_w = nullptr;
    Df2Mat hidden_proj;

    struct Layer {
        __nv_bfloat16* in_norm = nullptr;
        __nv_bfloat16* post_norm = nullptr;
        __nv_bfloat16* q_norm = nullptr;
        __nv_bfloat16* k_norm = nullptr;
        __nv_bfloat16* attn_conv_base = nullptr; // [2, ks, H]
        __nv_bfloat16* mlp_conv_base = nullptr;  // [2, ks, H]
        Df2Mat attn_conv_proj;
        Df2Mat mlp_conv_proj;
        Df2Mat qkv_proj;     // stacked [NH*HD + 2*NKV*HD, H]
        Df2Mat o_proj;
        Df2Mat gate_up_proj; // stacked [2*I, H]
        Df2Mat down_proj;
        __half* k_cache = nullptr;
        __half* v_cache = nullptr;
    };
    std::vector<Layer> layers;

    // Host BF16 selector codebooks [V, rank]
    std::vector<uint16_t> pred_cb;
    std::vector<uint16_t> succ_cb;

    // Scratch buffers
    __nv_bfloat16* d_h = nullptr;        // [B, H]
    __nv_bfloat16* d_x = nullptr;        // [B, H]
    __nv_bfloat16* d_xc = nullptr;       // [B, H]
    __nv_bfloat16* d_dyn = nullptr;      // [B, 2 * ks * groups]
    __nv_bfloat16* d_qkv = nullptr;      // [max_T, (NH + 2*NKV)*HD]
    __nv_bfloat16* d_q = nullptr;        // [B, NH * HD]
    __nv_bfloat16* d_attn_o = nullptr;   // [B, NH * HD]
    __nv_bfloat16* d_o = nullptr;        // [B, H]
    __nv_bfloat16* d_gate_up = nullptr;  // [B, 2 * I]
    __nv_bfloat16* d_inter = nullptr;    // [B, I]
    __nv_bfloat16* d_ctx_h = nullptr;    // [max_ctx_chunk, H]
    __nv_bfloat16* d_deq = nullptr;      // prefill dequant scratch
    __half*        d_k_blk = nullptr;    // [B, NKV * HD]
    __half*        d_v_blk = nullptr;    // [B, NKV * HD]
    float*         d_logits = nullptr;   // [B, V]
    float*         d_hp = nullptr;       // [B, rank]
    int32_t*       d_top32_ids = nullptr;// [B, 32]
    float*         d_top32_vals = nullptr;// [B, 32]

    void free_all() {
        cudaSetDevice(dev_id);
        for (uint8_t* p : dev_allocs) cudaFree(p);
        dev_allocs.clear();
    }
};

NcDFlash2::~NcDFlash2() { unload(); }

void NcDFlash2::unload() {
    if (impl_) {
        impl_->free_all();
        delete impl_;
        impl_ = nullptr;
    }
    loaded_ = false;
    ctx_len_ = 0;
    vram_bytes_ = 0;
}

void NcDFlash2::reset() { ctx_len_ = 0; }
void NcDFlash2::rollback(int new_ctx_len) { ctx_len_ = std::max(0, std::min(ctx_len_, new_ctx_len)); }

template <typename T>
static T* alloc_df2_dev(std::vector<uint8_t*>& dev_allocs, size_t count, std::string& err) {
    T* p = nullptr;
    size_t bytes = count * sizeof(T);
    if (bytes == 0) return nullptr;
    cudaError_t ce = cudaMalloc((void**)&p, bytes);
    if (ce != cudaSuccess) {
        err = std::string("NcDFlash2 cudaMalloc failed: ") + cudaGetErrorString(ce);
        return nullptr;
    }
    dev_allocs.push_back(reinterpret_cast<uint8_t*>(p));
    return p;
}

static bool quant_upload_df2_mat(const SafetensorsDir& st, std::vector<uint8_t*>& dev_allocs,
                                 const std::vector<std::string>& names,
                                 const std::vector<int>& Ns, int K, Df2Mat& out,
                                 bool use_q8, std::string& err) {
    int total_N = 0;
    for (int n : Ns) total_N += n;
    std::vector<uint16_t> bf((size_t)total_N * K);
    size_t off = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        size_t cnt = (size_t)Ns[i] * K;
        if (!st.read_bf16(names[i], bf.data() + off, cnt, err)) return false;
        off += cnt;
    }
    out.is_q8 = use_q8;
    out.N = total_N;
    out.K = K;
    const int nb_row = K / 32;
    const size_t qs_b = use_q8 ? nc_q8p_qs_bytes(total_N, K) : q4p_qs_bytes(total_N, K);
    const size_t tot_b = qs_b + (size_t)total_N * nb_row * sizeof(uint16_t);
    std::vector<uint8_t> buf(tot_b, 0);
    const int n_thr = std::min(16, std::max(1, (int)std::thread::hardware_concurrency()));
    std::vector<std::thread> ths;
    for (int ti = 0; ti < n_thr; ++ti) {
        ths.emplace_back([&, ti]() {
            const int r0 = (int)((int64_t)total_N * ti / n_thr);
            const int r1 = (int)((int64_t)total_N * (ti + 1) / n_thr);
            for (int r = r0; r < r1; ++r) {
                const uint16_t* srow = bf.data() + (size_t)r * K;
                uint16_t* d_row = reinterpret_cast<uint16_t*>(buf.data() + qs_b) + (size_t)r * nb_row;
                for (int b = 0; b < nb_row; ++b) {
                    float vals[32], amax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        uint32_t u = (uint32_t)srow[b * 32 + j] << 16;
                        float v; std::memcpy(&v, &u, 4);
                        vals[j] = v;
                        amax = std::max(amax, std::fabs(v));
                    }
                    if (use_q8) {
                        float d = amax / 127.0f;
                        float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
                        __half dh = __float2half_rn(d);
                        std::memcpy(&d_row[b], &dh, 2);
                        int8_t* qp = reinterpret_cast<int8_t*>(buf.data()) + (size_t)r * K + b * 32;
                        for (int j = 0; j < 32; ++j) qp[j] = (int8_t)std::clamp((int)std::lrintf(vals[j] * id), -127, 127);
                    } else {
                        float d = amax / 7.0f;
                        float id = (d > 0.0f) ? (7.0f / amax) : 0.0f;
                        __half dh = __float2half_rn(d);
                        std::memcpy(&d_row[b], &dh, 2);
                        uint8_t* qp = buf.data() + (size_t)r * (K >> 1) + (b << 4);
                        for (int j = 0; j < 16; ++j) {
                            int q0 = std::clamp((int)std::lrintf(vals[2 * j] * id), -8, 7) + 8;
                            int q1 = std::clamp((int)std::lrintf(vals[2 * j + 1] * id), -8, 7) + 8;
                            qp[j] = (uint8_t)(q0 | (q1 << 4));
                        }
                    }
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    out.raw = alloc_df2_dev<uint8_t>(dev_allocs, tot_b, err);
    if (!out.raw) return false;
    cudaMemcpy(out.raw, buf.data(), tot_b, cudaMemcpyHostToDevice);
    return true;
}

static bool upload_df2_bf16(const SafetensorsDir& st, std::vector<uint8_t*>& dev_allocs,
                            const std::string& name, size_t n_elems,
                            __nv_bfloat16*& out, std::string& err) {
    std::vector<uint16_t> bf(n_elems);
    if (!st.read_bf16(name, bf.data(), n_elems, err)) return false;
    out = alloc_df2_dev<__nv_bfloat16>(dev_allocs, n_elems, err);
    if (!out) return false;
    cudaMemcpy(out, bf.data(), n_elems * 2, cudaMemcpyHostToDevice);
    return true;
}

bool NcDFlash2::load(const std::string& dir, int max_ctx, int dev_id, std::string& err) {
    unload();
    std::string cfg_s;
    std::string cfg_path = (std::filesystem::path(dir) / "config.json").string();
    if (!read_file_str(cfg_path, cfg_s)) {
        err = "Failed to read DFlash2 config.json: " + cfg_path;
        return false;
    }

    cfg_.hidden_size = json_int(cfg_s, "hidden_size", 3072);
    cfg_.intermediate_size = json_int(cfg_s, "intermediate_size", 12288);
    cfg_.num_layers = json_int(cfg_s, "num_hidden_layers", 5);
    cfg_.num_attention_heads = json_int(cfg_s, "num_attention_heads", 24);
    cfg_.num_key_value_heads = json_int(cfg_s, "num_key_value_heads", 8);
    cfg_.head_dim = json_int(cfg_s, "head_dim", 128);
    cfg_.sliding_window = json_int(cfg_s, "sliding_window", 4096);
    cfg_.vocab_size = json_int(cfg_s, "vocab_size", 262144);
    cfg_.rope_theta = json_float(cfg_s, "rope_theta", 10000.0f);
    cfg_.rms_norm_eps = json_float(cfg_s, "rms_norm_eps", 1e-6f);
    cfg_.block_size = json_int(cfg_s, "block_size", 16);
    cfg_.conv_kernel_size = json_int(cfg_s, "conv_kernel_size", 4);
    cfg_.conv_group_size = json_int(cfg_s, "conv_group_size", 16);
    cfg_.mask_token_id = json_int(cfg_s, "mask_token_id", 999);
    cfg_.selector_rank = json_int(cfg_s, "selector_rank", 256);
    cfg_.selector_top_k = json_int(cfg_s, "selector_top_k", 32);
    auto tids = json_int_array(cfg_s, "target_layer_ids");
    if (!tids.empty()) cfg_.target_layer_ids = std::move(tids);

    cfg_.no_rope_layers.assign((size_t)cfg_.num_layers, false);
    for (int idx : json_int_array(cfg_s, "no_rope_layers")) {
        if (idx >= 0 && idx < cfg_.num_layers) cfg_.no_rope_layers[(size_t)idx] = true;
    }
    cfg_.layer_is_full.assign((size_t)cfg_.num_layers, false);
    auto ltypes = json_str_array(cfg_s, "layer_types");
    for (size_t i = 0; i < ltypes.size() && i < (size_t)cfg_.num_layers; ++i) {
        cfg_.layer_is_full[i] = (ltypes[i] == "full_attention");
    }

    SafetensorsDir st;
    if (!st.open(dir, err)) return false;

    impl_ = new Impl();
    impl_->dev_id = dev_id;
    cudaSetDevice(dev_id);
    const char* q8_env = std::getenv("STRATA_NC_DFLASH2_Q8");
    impl_->use_q8 = (q8_env && std::atoi(q8_env) != 0);
    impl_->full_cap = std::min(std::max(max_ctx, cfg_.sliding_window), 16384);

    size_t fb0 = 0, tb = 0;
    cudaMemGetInfo(&fb0, &tb);

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int NH = cfg_.num_attention_heads;
    const int NKV = cfg_.num_key_value_heads;
    const int HD = cfg_.head_dim;
    const int B = cfg_.block_size;
    const int L = cfg_.num_layers;
    const int n_taps = (int)cfg_.target_layer_ids.size();

    if (!quant_upload_df2_mat(st, impl_->dev_allocs, {"fc.weight"}, {H}, n_taps * H, impl_->fc, impl_->use_q8, err)) return false;
    if (!upload_df2_bf16(st, impl_->dev_allocs, "hidden_norm.weight", H, impl_->hidden_norm_w, err)) return false;
    if (!upload_df2_bf16(st, impl_->dev_allocs, "norm.weight", H, impl_->final_norm_w, err)) return false;
    if (!quant_upload_df2_mat(st, impl_->dev_allocs, {"candidate_selector.hidden_projection.weight"}, {cfg_.selector_rank}, H, impl_->hidden_proj, impl_->use_q8, err)) return false;

    impl_->pred_cb.resize((size_t)cfg_.vocab_size * cfg_.selector_rank);
    impl_->succ_cb.resize((size_t)cfg_.vocab_size * cfg_.selector_rank);
    if (!st.read_bf16("candidate_selector.predecessor_codebook", impl_->pred_cb.data(), impl_->pred_cb.size(), err)) return false;
    if (!st.read_bf16("candidate_selector.successor_codebook", impl_->succ_cb.data(), impl_->succ_cb.size(), err)) return false;

    impl_->layers.resize((size_t)L);
    const int groups = H / cfg_.conv_group_size;
    const int dyn_rows = 2 * cfg_.conv_kernel_size * groups;
    for (int l = 0; l < L; ++l) {
        auto& ly = impl_->layers[(size_t)l];
        std::string p = "layers." + std::to_string(l) + ".";
        if (!upload_df2_bf16(st, impl_->dev_allocs, p + "input_layernorm.weight", H, ly.in_norm, err)) return false;
        if (!upload_df2_bf16(st, impl_->dev_allocs, p + "post_attention_layernorm.weight", H, ly.post_norm, err)) return false;
        if (!upload_df2_bf16(st, impl_->dev_allocs, p + "self_attn.q_norm.weight", HD, ly.q_norm, err)) return false;
        if (!upload_df2_bf16(st, impl_->dev_allocs, p + "self_attn.k_norm.weight", HD, ly.k_norm, err)) return false;
        if (!upload_df2_bf16(st, impl_->dev_allocs, p + "attention_conv.base_kernel", (size_t)2 * cfg_.conv_kernel_size * H, ly.attn_conv_base, err)) return false;
        if (!upload_df2_bf16(st, impl_->dev_allocs, p + "mlp_conv.base_kernel", (size_t)2 * cfg_.conv_kernel_size * H, ly.mlp_conv_base, err)) return false;

        if (!quant_upload_df2_mat(st, impl_->dev_allocs, {p + "attention_conv.kernel_projection.weight"}, {dyn_rows}, H, ly.attn_conv_proj, impl_->use_q8, err)) return false;
        if (!quant_upload_df2_mat(st, impl_->dev_allocs, {p + "mlp_conv.kernel_projection.weight"}, {dyn_rows}, H, ly.mlp_conv_proj, impl_->use_q8, err)) return false;
        if (!quant_upload_df2_mat(st, impl_->dev_allocs,
                {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
                {NH * HD, NKV * HD, NKV * HD}, H, ly.qkv_proj, impl_->use_q8, err)) return false;
        if (!quant_upload_df2_mat(st, impl_->dev_allocs, {p + "self_attn.o_proj.weight"}, {H}, NH * HD, ly.o_proj, impl_->use_q8, err)) return false;
        if (!quant_upload_df2_mat(st, impl_->dev_allocs, {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, {I, I}, H, ly.gate_up_proj, impl_->use_q8, err)) return false;
        if (!quant_upload_df2_mat(st, impl_->dev_allocs, {p + "mlp.down_proj.weight"}, {H}, I, ly.down_proj, impl_->use_q8, err)) return false;

        const int cap = cfg_.layer_is_full[(size_t)l] ? impl_->full_cap : cfg_.sliding_window;
        if (!(ly.k_cache = impl_->alloc<__half>((size_t)cap * NKV * HD, err))) return false;
        if (!(ly.v_cache = impl_->alloc<__half>((size_t)cap * NKV * HD, err))) return false;
    }

    const int ctx_chunk = 512;
    if (!(impl_->d_h       = impl_->alloc<__nv_bfloat16>((size_t)B * H, err))) return false;
    if (!(impl_->d_x       = impl_->alloc<__nv_bfloat16>((size_t)B * H, err))) return false;
    if (!(impl_->d_xc      = impl_->alloc<__nv_bfloat16>((size_t)B * H, err))) return false;
    if (!(impl_->d_dyn     = impl_->alloc<__nv_bfloat16>((size_t)B * dyn_rows, err))) return false;
    if (!(impl_->d_qkv     = impl_->alloc<__nv_bfloat16>((size_t)ctx_chunk * (NH + 2 * NKV) * HD, err))) return false;
    if (!(impl_->d_q       = impl_->alloc<__nv_bfloat16>((size_t)B * NH * HD, err))) return false;
    if (!(impl_->d_attn_o  = impl_->alloc<__nv_bfloat16>((size_t)B * NH * HD, err))) return false;
    if (!(impl_->d_o       = impl_->alloc<__nv_bfloat16>((size_t)B * H, err))) return false;
    if (!(impl_->d_gate_up = impl_->alloc<__nv_bfloat16>((size_t)B * 2 * I, err))) return false;
    if (!(impl_->d_inter   = impl_->alloc<__nv_bfloat16>((size_t)B * I, err))) return false;
    if (!(impl_->d_ctx_h   = impl_->alloc<__nv_bfloat16>((size_t)ctx_chunk * H, err))) return false;
    // Scratch for prefill fc.weight [3072, 15360] + A[512, 15360] + C[512, 3072]
    const size_t deq_elems = (size_t)H * (n_taps * H) + (size_t)ctx_chunk * (n_taps * H + H);
    if (!(impl_->d_deq     = impl_->alloc<__nv_bfloat16>(deq_elems, err))) return false;
    if (!(impl_->d_k_blk   = impl_->alloc<__half>((size_t)B * NKV * HD, err))) return false;
    if (!(impl_->d_v_blk   = impl_->alloc<__half>((size_t)B * NKV * HD, err))) return false;
    if (!(impl_->d_logits  = impl_->alloc<float>((size_t)B * cfg_.vocab_size, err))) return false;
    if (!(impl_->d_hp      = impl_->alloc<float>((size_t)B * cfg_.selector_rank, err))) return false;
    if (!(impl_->d_top32_ids  = impl_->alloc<int32_t>((size_t)B * 32, err))) return false;
    if (!(impl_->d_top32_vals = impl_->alloc<float>((size_t)B * 32, err))) return false;

    size_t fb1 = 0;
    cudaMemGetInfo(&fb1, &tb);
    vram_bytes_ = (fb0 > fb1) ? (fb0 - fb1) : 0;
    loaded_ = true;
    ctx_len_ = 0;
    return true;
}

bool NcDFlash2::update_context(const __nv_bfloat16* d_taps, int n_new, cublasHandle_t cublas, cudaStream_t stream) {
    if (!loaded_ || n_new <= 0) return true;
    const int H = cfg_.hidden_size;
    const int NH = cfg_.num_attention_heads;
    const int NKV = cfg_.num_key_value_heads;
    const int HD = cfg_.head_dim;
    const int n_taps = (int)cfg_.target_layer_ids.size();

    for (int off = 0; off < n_new; off += 512) {
        const int tc = std::min(512, n_new - off);
        const __nv_bfloat16* t_in = d_taps + (size_t)off * (n_taps * H);
        df2_linear(cublas, t_in, impl_->fc, impl_->d_ctx_h, tc, impl_->d_deq, stream);
        nc_rmsnorm_bf16(impl_->d_ctx_h, impl_->hidden_norm_w, impl_->d_ctx_h, tc, H, cfg_.rms_norm_eps, stream);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& ly = impl_->layers[(size_t)l];
            df2_linear(cublas, impl_->d_ctx_h, ly.qkv_proj, impl_->d_qkv, tc, impl_->d_deq, stream);
            const int cap = cfg_.layer_is_full[(size_t)l] ? impl_->full_cap : cfg_.sliding_window;
            k_df2_qknorm_rope_kv<<<tc * NKV, 64, 0, stream>>>(
                impl_->d_qkv, ly.q_norm, ly.k_norm, nullptr, ly.k_cache, ly.v_cache,
                tc, ctx_len_, cap, NH, NKV, HD, cfg_.rms_norm_eps, cfg_.rope_theta,
                !cfg_.no_rope_layers[(size_t)l], false);
        }
        ctx_len_ += tc;
    }
    return true;
}

bool NcDFlash2::draft(int anchor_token, int anchor_pos, const __nv_bfloat16* d_anchor_emb,
                      const __nv_bfloat16* d_mask_emb, const NcLinearWeight& output_w,
                      const int32_t* d_draft_vocab_ids, const int32_t* h_draft_vocab_ids, int draft_V,
                      int verify_k, float min_p_cum, cublasHandle_t cublas, cudaStream_t stream,
                      std::vector<int>& out_drafts, std::vector<float>* out_probs) {
    out_drafts.clear();
    if (out_probs) out_probs->clear();
    if (!loaded_ || verify_k <= 0) return false;

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int NH = cfg_.num_attention_heads;
    const int NKV = cfg_.num_key_value_heads;
    const int HD = cfg_.head_dim;
    const int B = cfg_.block_size;
    const int ks = cfg_.conv_kernel_size;
    const int gs = cfg_.conv_group_size;
    const int k_draft = std::min(verify_k, B - 1);

    k_df2_init_emb<<<(B * H + 255) / 256, 256, 0, stream>>>(d_anchor_emb, d_mask_emb, impl_->d_h, B, H);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& ly = impl_->layers[(size_t)l];
        nc_rmsnorm_bf16(impl_->d_h, ly.in_norm, impl_->d_x, B, H, cfg_.rms_norm_eps, stream);
        df2_linear(cublas, impl_->d_x, ly.attn_conv_proj, impl_->d_dyn, B, impl_->d_deq, stream);
        k_df2_dyn_conv<<<(B * H + 255) / 256, 256, 0, stream>>>(impl_->d_x, impl_->d_dyn, ly.attn_conv_base, impl_->d_xc, B, H, ks, gs, 0);

        df2_linear(cublas, impl_->d_xc, ly.qkv_proj, impl_->d_qkv, B, impl_->d_deq, stream);
        k_df2_qknorm_rope_kv<<<B * (NH + NKV), 64, 0, stream>>>(
            impl_->d_qkv, ly.q_norm, ly.k_norm, impl_->d_q, impl_->d_k_blk, impl_->d_v_blk,
            B, anchor_pos, 0, NH, NKV, HD, cfg_.rms_norm_eps, cfg_.rope_theta,
            !cfg_.no_rope_layers[(size_t)l], true);

        const int cap = cfg_.layer_is_full[(size_t)l] ? impl_->full_cap : cfg_.sliding_window;
        dim3 ag(NH, B);
        k_df2_attn<<<ag, 128, 0, stream>>>(
            impl_->d_q, ly.k_cache, ly.v_cache, impl_->d_k_blk, impl_->d_v_blk, impl_->d_attn_o,
            anchor_pos, B, cap, cfg_.sliding_window, NH, NKV, HD, cfg_.layer_is_full[(size_t)l]);

        df2_linear(cublas, impl_->d_attn_o, ly.o_proj, impl_->d_o, B, impl_->d_deq, stream);
        k_df2_dyn_conv<<<(B * H + 255) / 256, 256, 0, stream>>>(impl_->d_o, impl_->d_dyn, ly.attn_conv_base, impl_->d_xc, B, H, ks, gs, 1);
        k_df2_res_add<<<(B * H + 255) / 256, 256, 0, stream>>>(impl_->d_h, impl_->d_xc, B * H);

        nc_rmsnorm_bf16(impl_->d_h, ly.post_norm, impl_->d_x, B, H, cfg_.rms_norm_eps, stream);
        df2_linear(cublas, impl_->d_x, ly.mlp_conv_proj, impl_->d_dyn, B, impl_->d_deq, stream);
        k_df2_dyn_conv<<<(B * H + 255) / 256, 256, 0, stream>>>(impl_->d_x, impl_->d_dyn, ly.mlp_conv_base, impl_->d_xc, B, H, ks, gs, 0);

        df2_linear(cublas, impl_->d_xc, ly.gate_up_proj, impl_->d_gate_up, B, impl_->d_deq, stream);
        k_df2_swiglu_stacked<<<(B * I + 255) / 256, 256, 0, stream>>>(impl_->d_gate_up, impl_->d_inter, B, I);
        df2_linear(cublas, impl_->d_inter, ly.down_proj, impl_->d_o, B, impl_->d_deq, stream);
        k_df2_dyn_conv<<<(B * H + 255) / 256, 256, 0, stream>>>(impl_->d_o, impl_->d_dyn, ly.mlp_conv_base, impl_->d_xc, B, H, ks, gs, 1);
        k_df2_res_add<<<(B * H + 255) / 256, 256, 0, stream>>>(impl_->d_h, impl_->d_xc, B * H);
    }

    nc_rmsnorm_bf16(impl_->d_h + H, impl_->final_norm_w, impl_->d_x, k_draft, H, cfg_.rms_norm_eps, stream);
    df2_linear(cublas, impl_->d_x, impl_->hidden_proj, impl_->d_hp, k_draft, impl_->d_deq, stream);

    const bool use_shortlist = (d_draft_vocab_ids != nullptr && h_draft_vocab_ids != nullptr && output_w.qtype == NcQuantType::Q8_P);
    const int V_eff = use_shortlist ? draft_V : output_w.N;
    if (use_shortlist) {
        nc_q8p_indexed_linear_f32(impl_->d_x, output_w, d_draft_vocab_ids, V_eff, impl_->d_logits, k_draft, stream);
    } else {
        const int m_step = (output_w.qtype == NcQuantType::Q8_P) ? 8 : 6;
        for (int m = 0; m < k_draft; m += m_step) {
            int mc = (k_draft - m < m_step) ? (k_draft - m) : m_step;
            nc_linear_f32(cublas, impl_->d_x + (int64_t)m * H, output_w, impl_->d_logits + (int64_t)m * V_eff,
                          mc, impl_->d_deq, stream, nullptr, nullptr, 0);
        }
    }
    k_df2_topk32<<<k_draft, 256, 0, stream>>>(impl_->d_logits, V_eff, impl_->d_top32_ids, impl_->d_top32_vals);

    std::vector<int32_t> h_ids((size_t)k_draft * 32);
    std::vector<float> h_vals((size_t)k_draft * 32);
    std::vector<float> h_hp((size_t)k_draft * cfg_.selector_rank);
    cudaMemcpyAsync(h_ids.data(), impl_->d_top32_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_vals.data(), impl_->d_top32_vals, h_vals.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_hp.data(), impl_->d_hp, h_hp.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    const int rank = cfg_.selector_rank;
    int pred = anchor_token;
    float cum_p = 1.0f;
    out_drafts.reserve((size_t)k_draft);
    if (out_probs) out_probs->reserve((size_t)k_draft);

    for (int i = 0; i < k_draft; ++i) {
        const uint16_t* pred_row = impl_->pred_cb.data() + (size_t)std::clamp(pred, 0, cfg_.vocab_size - 1) * rank;
        const float* hp_i = h_hp.data() + (size_t)i * rank;
        float q_vec[256];
        for (int r = 0; r < rank; ++r) {
            uint32_t u = (uint32_t)pred_row[r] << 16;
            float f; std::memcpy(&f, &u, 4);
            q_vec[r] = f * hp_i[r];
        }

        float sc[32];
        int cand_tok[32];
        float max_sc = -1e30f;
        int best_j = 0;
        for (int j = 0; j < 32; ++j) {
            int raw_id = h_ids[i * 32 + j];
            int tok_id = use_shortlist ? h_draft_vocab_ids[raw_id] : raw_id;
            cand_tok[j] = tok_id;
            const uint16_t* succ_row = impl_->succ_cb.data() + (size_t)std::clamp(tok_id, 0, cfg_.vocab_size - 1) * rank;
            float dot = 0.0f;
            for (int r = 0; r < rank; ++r) {
                uint32_t u = (uint32_t)succ_row[r] << 16;
                float f; std::memcpy(&f, &u, 4);
                dot += f * q_vec[r];
            }
            sc[j] = h_vals[i * 32 + j] + dot;
            if (sc[j] > max_sc) { max_sc = sc[j]; best_j = j; }
        }
        double sum_e = 0.0;
        for (int j = 0; j < 32; ++j) sum_e += std::exp((double)(sc[j] - max_sc));
        const float prob = (float)(1.0 / std::max(1e-12, sum_e));
        cum_p *= prob;
        if (min_p_cum > 0.0f && i >= 1 && cum_p < min_p_cum) break;

        pred = cand_tok[best_j];
        out_drafts.push_back(pred);
        if (out_probs) out_probs->push_back(prob);
    }
    return true;
}

}  // namespace strata::nemochonk
