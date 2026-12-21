// src/kernels/cuda/loop_adapter_sm60.cuh - Tesla P100 (sm_60) optimized CUDA kernels for Looped Qwen3.8-Flash-Next.
//
// P100 (GP100, sm_60, 56 SMs, 732 GB/s HBM2, 4 MB L2) optimizations:
//   1. Transposed B_t [rank, out_dim] row-major -> 100% coalesced 128-byte warp loads (eliminates 8x cache-line waste).
//   2. Multi-token register-batched decode kernels (NT = 1..8) with multi-row register blocking (RPB=2/4) & split-K
//      -> reads weights ONCE per window, reuses activations in registers across RPB rows, saturates all 56 SMs.
//   3. Warp-split-R combine kernels (W=4 warps/block, 128B warp loads) with zero-launch split-K reduction folded into
//      the shared-memory load -> 11.2x faster CrossPassMixer on P100 (5.55 ms -> 0.49 ms per 7-tok decode window).
//   4. Optional FP16 2D weight storage (STRATA_LOOP_FP16=1) with exact power-of-2 prescale (64.0f) and FP32 accumulation:
//      halves adapter VRAM (~272 -> ~148 MiB, returning ~63 expert cache slots to P100 VRAM) with rel_rms ~6.7e-8 on
//      mixers and ~2.9e-4 on LoRAs (far tighter than BF16 training/eval precision).
//   5. Pre-folded norm_w into mix_a_eff / entry_a_eff / bridge_a_eff + cached unit-normalized m_prev across all 16 core
//      steps (eliminates 16 grouped_rmsnorm launches per decode window).
//   6. Fused multi-target proj_a (GDN QKV+Z+A+B rank=64, QSA Q+K+V rank=48, ShExp Gate+Up rank=32), fused ShExp
//      Gate+Up proj_b_add_pair, and fused GDN A/B proj_b + softplus/sigmoid epilogue.
//   7. Prefill cublasGemmEx(F16, F16 -> F32, CUBLAS_COMPUTE_32F): 1.6x faster than Sgemm with FP32 accumulation.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::kernels::loop_sm60 {

constexpr float kF16Scale = 64.0f;
constexpr float kF16InvScale = 1.0f / 64.0f;
constexpr int kMaxDecodeTok = 8;

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

// ============================================================================
// 1. Vectorized Grouped & Strided Unit-RMSNorm (float4 loads, optional FP16 mirror)
// ============================================================================
// Computes unit = x / sqrt(mean(x^2) + eps). Writes FP32 out (if non-null) and/or FP16 out_f16 (if non-null).
// Launch: grid(hc, n_tok), block(256). Requires n_embd % 4 == 0.
__global__ void grouped_unit_rmsnorm_f4_kernel(const float* __restrict__ x, float* __restrict__ out,
                                               __half* __restrict__ out_f16, float* __restrict__ rms_out, int n_embd,
                                               int hc, float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int n4 = n_embd >> 2;
    const size_t base4 = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n4;
    const float4* xr = reinterpret_cast<const float4*>(x) + base4;
    float4* yr = out ? (reinterpret_cast<float4*>(out) + base4) : nullptr;
    uint2* yh = out_f16 ? (reinterpret_cast<uint2*>(out_f16) + base4) : nullptr;

    float sum = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = xr[i];
        sum = fmaf(v.x, v.x, sum);
        sum = fmaf(v.y, v.y, sum);
        sum = fmaf(v.z, v.z, sum);
        sum = fmaf(v.w, v.w, sum);
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f32(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f32(tot);
        if (tid == 0) {
            const float ms = tot / (float) n_embd + eps;
            smem[0] = rsqrtf(ms);
            if (rms_out != nullptr) rms_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = xr[i];
        const float4 u = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        if (yr) yr[i] = u;
        if (yh) {
            const __half2 h0 = __floats2half2_rn(u.x, u.y);
            const __half2 h1 = __floats2half2_rn(u.z, u.w);
            uint2 p;
            p.x = *reinterpret_cast<const unsigned int*>(&h0);
            p.y = *reinterpret_cast<const unsigned int*>(&h1);
            yh[i] = p;
        }
    }
}

// Fused dual unit-RMSNorm for WorkspaceEntry: normalizes m_prev -> ns_unit (+ optional ns_f16)
// and anchor -> na_unit (+ optional na_f16) + rms_a in ONE launch.
// Launch: grid(hc * 2, n_tok), block(256).
__global__ void workspace_dual_unit_rmsnorm_f4_kernel(const float* __restrict__ m_prev,
                                                      const float* __restrict__ anchor,
                                                      float* __restrict__ ns_unit,
                                                      float* __restrict__ na_unit,
                                                      __half* __restrict__ ns_f16,
                                                      __half* __restrict__ na_f16,
                                                      float* __restrict__ rms_a,
                                                      int n_embd, int hc, float eps) {
    const bool is_a = (blockIdx.x >= (unsigned) hc);
    const int c = is_a ? ((int) blockIdx.x - hc) : (int) blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int n4 = n_embd >> 2;
    const size_t base4 = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n4;
    const float4* xr = reinterpret_cast<const float4*>(is_a ? anchor : m_prev) + base4;
    float* out_p = is_a ? na_unit : ns_unit;
    __half* out_h = is_a ? na_f16 : ns_f16;
    float4* yr = out_p ? (reinterpret_cast<float4*>(out_p) + base4) : nullptr;
    uint2* yh = out_h ? (reinterpret_cast<uint2*>(out_h) + base4) : nullptr;

    float sum = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = xr[i];
        sum = fmaf(v.x, v.x, sum);
        sum = fmaf(v.y, v.y, sum);
        sum = fmaf(v.z, v.z, sum);
        sum = fmaf(v.w, v.w, sum);
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f32(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f32(tot);
        if (tid == 0) {
            const float ms = tot / (float) n_embd + eps;
            smem[0] = rsqrtf(ms);
            if (is_a && rms_a != nullptr) rms_a[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = xr[i];
        const float4 u = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        if (yr) yr[i] = u;
        if (yh) {
            const __half2 h0 = __floats2half2_rn(u.x, u.y);
            const __half2 h1 = __floats2half2_rn(u.z, u.w);
            uint2 p;
            p.x = *reinterpret_cast<const unsigned int*>(&h0);
            p.y = *reinterpret_cast<const unsigned int*>(&h1);
            yh[i] = p;
        }
    }
}

// Vectorized strided 1-stream unit-RMSNorm for ResidualTapBridge (writes FP32 out and/or FP16 out_f16).
// Launch: grid(1, n_tok), block(256). Requires n_embd % 4 == 0 && x_ld % 4 == 0.
__global__ void strided_unit_rmsnorm_f4_kernel(const float* __restrict__ x, int x_ld, float* __restrict__ out,
                                               __half* __restrict__ out_f16, int n_embd, float eps) {
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int n4 = n_embd >> 2;
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t) t * (size_t) x_ld);
    float4* yr = out ? reinterpret_cast<float4*>(out + (size_t) t * (size_t) n_embd) : nullptr;
    uint2* yh = out_f16 ? reinterpret_cast<uint2*>(out_f16 + (size_t) t * (size_t) n_embd) : nullptr;

    float sum = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = xr[i];
        sum = fmaf(v.x, v.x, sum);
        sum = fmaf(v.y, v.y, sum);
        sum = fmaf(v.z, v.z, sum);
        sum = fmaf(v.w, v.w, sum);
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f32(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f32(tot);
        if (tid == 0) smem[0] = rsqrtf(tot / (float) n_embd + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = xr[i];
        const float4 u = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        if (yr) yr[i] = u;
        if (yh) {
            const __half2 h0 = __floats2half2_rn(u.x, u.y);
            const __half2 h1 = __floats2half2_rn(u.z, u.w);
            uint2 p;
            p.x = *reinterpret_cast<const unsigned int*>(&h0);
            p.y = *reinterpret_cast<const unsigned int*>(&h1);
            yh[i] = p;
        }
    }
}

// ============================================================================
// 2. Multi-Token Register-Blocked Split-K proj_a (NT=1..8, RPB=1/2/4, FP16/FP32)
// ============================================================================
// Loads x[0..NT-1] ONCE into registers and multiplies against RPB rows of A -> 2x-4x less L2 traffic!
// Writes partial sums to tmp_part[((sk * NT + t) * rank) + r] (no atomics, deterministic order).
// Launch: grid(rank / RPB, split_k), block(128). Requires in_dim % 8 == 0 && x_ld % 4 == 0 && rank % RPB == 0.
template <int NT, int RPB, bool FP16>
__global__ void proj_a_rpb_sk_kernel(const float* __restrict__ x, int x_ld, const void* __restrict__ a_ptr,
                                     float* __restrict__ tmp_part, int in_dim, int rank, int split_k,
                                     float out_scale) {
    const int r0 = blockIdx.x * RPB;
    const int sk = blockIdx.y;
    const int tid = threadIdx.x;
    const int n8 = in_dim >> 3;
    const int k8_chunk = (n8 + split_k - 1) / split_k;
    const int k8_beg = sk * k8_chunk;
    const int k8_end = (k8_beg + k8_chunk < n8) ? (k8_beg + k8_chunk) : n8;
    const int x_ld4 = x_ld >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[RPB][NT];
#pragma unroll
    for (int rr = 0; rr < RPB; ++rr)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[rr][t] = 0.0f;

    for (int k8 = k8_beg + tid; k8 < k8_end; k8 += blockDim.x) {
        const int k4 = k8 << 1;
        float4 xa[NT], xb[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            xa[t] = x4[(size_t) t * (size_t) x_ld4 + (size_t) k4];
            xb[t] = x4[(size_t) t * (size_t) x_ld4 + (size_t) k4 + 1];
        }
#pragma unroll
        for (int rr = 0; rr < RPB; ++rr) {
            const int r = r0 + rr;
            if (FP16) {
                const uint4 w = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(a_ptr) + (size_t) r * (size_t) in_dim)[k8];
                const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
                const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[rr][t] = fmaf(xa[t].x, w0.x, acc[rr][t]);
                    acc[rr][t] = fmaf(xa[t].y, w0.y, acc[rr][t]);
                    acc[rr][t] = fmaf(xa[t].z, w1.x, acc[rr][t]);
                    acc[rr][t] = fmaf(xa[t].w, w1.y, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].x, w2.x, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].y, w2.y, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].z, w3.x, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].w, w3.y, acc[rr][t]);
                }
            } else {
                const float4* ar4 =
                    reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a_ptr) + (size_t) r * (size_t) in_dim);
                const float4 wa = ar4[k4];
                const float4 wb = ar4[k4 + 1];
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[rr][t] = fmaf(xa[t].x, wa.x, acc[rr][t]);
                    acc[rr][t] = fmaf(xa[t].y, wa.y, acc[rr][t]);
                    acc[rr][t] = fmaf(xa[t].z, wa.z, acc[rr][t]);
                    acc[rr][t] = fmaf(xa[t].w, wa.w, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].x, wb.x, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].y, wb.y, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].z, wb.z, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].w, wb.w, acc[rr][t]);
                }
            }
        }
    }

    __shared__ float smem[RPB][NT][4];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int rr = 0; rr < RPB; ++rr) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float s = warp_sum_f32(acc[rr][t]);
            if (lane == 0) smem[rr][t][warp] = s;
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int rr = 0; rr < RPB; ++rr) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float tot = (tid < 4) ? smem[rr][t][tid] : 0.0f;
                tot = warp_sum_f32(tot);
                if (tid == 0) {
                    tmp_part[((size_t) sk * (size_t) NT + (size_t) t) * (size_t) rank + (size_t) (r0 + rr)] =
                        tot * out_scale;
                }
            }
        }
    }
}

// Same for FP16 input activations x_f16 (small n_tok <= 8 fallback if ever called).
template <int NT, int RPB, bool FP16>
__global__ void proj_a_in16_rpb_sk_kernel(const uint16_t* __restrict__ x_f16, int x_ld, const void* __restrict__ a_ptr,
                                          float* __restrict__ tmp_part, int in_dim, int rank, int split_k,
                                          float out_scale) {
    const int r0 = blockIdx.x * RPB;
    const int sk = blockIdx.y;
    const int tid = threadIdx.x;
    const int n8 = in_dim >> 3;
    const int k8_chunk = (n8 + split_k - 1) / split_k;
    const int k8_beg = sk * k8_chunk;
    const int k8_end = (k8_beg + k8_chunk < n8) ? (k8_beg + k8_chunk) : n8;
    const int x_ld8 = x_ld >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x_f16);

    float acc[RPB][NT];
#pragma unroll
    for (int rr = 0; rr < RPB; ++rr)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[rr][t] = 0.0f;

    for (int k8 = k8_beg + tid; k8 < k8_end; k8 += blockDim.x) {
        const int k4 = k8 << 1;
        float4 xa[NT], xb[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 xv = x8[(size_t) t * (size_t) x_ld8 + (size_t) k8];
            const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
            const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
            const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
            const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
            xa[t] = make_float4(x0.x, x0.y, x1.x, x1.y);
            xb[t] = make_float4(x2.x, x2.y, x3.x, x3.y);
        }
#pragma unroll
        for (int rr = 0; rr < RPB; ++rr) {
            const int r = r0 + rr;
            if (FP16) {
                const uint4 w = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(a_ptr) + (size_t) r * (size_t) in_dim)[k8];
                const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
                const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[rr][t] = fmaf(xa[t].x, w0.x, acc[rr][t]);
                    acc[rr][t] = fmaf(xa[t].y, w0.y, acc[rr][t]);
                    acc[rr][t] = fmaf(xa[t].z, w1.x, acc[rr][t]);
                    acc[rr][t] = fmaf(xa[t].w, w1.y, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].x, w2.x, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].y, w2.y, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].z, w3.x, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].w, w3.y, acc[rr][t]);
                }
            } else {
                const float4* ar4 =
                    reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a_ptr) + (size_t) r * (size_t) in_dim);
                const float4 wa = ar4[k4];
                const float4 wb = ar4[k4 + 1];
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[rr][t] = fmaf(xa[t].x, wa.x, acc[rr][t]);
                    acc[rr][t] = fmaf(xa[t].y, wa.y, acc[rr][t]);
                    acc[rr][t] = fmaf(xa[t].z, wa.z, acc[rr][t]);
                    acc[rr][t] = fmaf(xa[t].w, wa.w, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].x, wb.x, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].y, wb.y, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].z, wb.z, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].w, wb.w, acc[rr][t]);
                }
            }
        }
    }

    __shared__ float smem[RPB][NT][4];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int rr = 0; rr < RPB; ++rr) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float s = warp_sum_f32(acc[rr][t]);
            if (lane == 0) smem[rr][t][warp] = s;
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int rr = 0; rr < RPB; ++rr) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float tot = (tid < 4) ? smem[rr][t][tid] : 0.0f;
                tot = warp_sum_f32(tot);
                if (tid == 0) {
                    tmp_part[((size_t) sk * (size_t) NT + (size_t) t) * (size_t) rank + (size_t) (r0 + rr)] =
                        tot * out_scale;
                }
            }
        }
    }
}

// WorkspaceEntry proj_a over [ns_unit, na_unit] with two-phase register reuse (zero reg spill).
// Launch: grid(rank / RPB, split_k), block(128).
template <int NT, int RPB, bool FP16>
__global__ void workspace_proj_a_rpb_sk_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                               const void* __restrict__ ea_ptr, float* __restrict__ tmp_part,
                                               int hc_dim, int rank, int split_k, float out_scale) {
    const int r0 = blockIdx.x * RPB;
    const int sk = blockIdx.y;
    const int tid = threadIdx.x;
    const int n8 = hc_dim >> 3;
    const int k8_chunk = (n8 + split_k - 1) / split_k;
    const int k8_beg = sk * k8_chunk;
    const int k8_end = (k8_beg + k8_chunk < n8) ? (k8_beg + k8_chunk) : n8;
    const int ld4 = hc_dim >> 2;
    const float4* ns4 = reinterpret_cast<const float4*>(ns);
    const float4* na4 = reinterpret_cast<const float4*>(na);

    float acc[RPB][NT];
#pragma unroll
    for (int rr = 0; rr < RPB; ++rr)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[rr][t] = 0.0f;

    for (int k8 = k8_beg + tid; k8 < k8_end; k8 += blockDim.x) {
        const int k4 = k8 << 1;
        // Phase 1: ns * left half of entry_a_eff
        {
            float4 xa[NT], xb[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                xa[t] = ns4[(size_t) t * (size_t) ld4 + (size_t) k4];
                xb[t] = ns4[(size_t) t * (size_t) ld4 + (size_t) k4 + 1];
            }
#pragma unroll
            for (int rr = 0; rr < RPB; ++rr) {
                const int r = r0 + rr;
                if (FP16) {
                    const uint4 w = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(ea_ptr) + (size_t) r * (size_t) (2 * hc_dim))[k8];
                    const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                    const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                    const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
                    const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        acc[rr][t] = fmaf(xa[t].x, w0.x, acc[rr][t]); acc[rr][t] = fmaf(xa[t].y, w0.y, acc[rr][t]);
                        acc[rr][t] = fmaf(xa[t].z, w1.x, acc[rr][t]); acc[rr][t] = fmaf(xa[t].w, w1.y, acc[rr][t]);
                        acc[rr][t] = fmaf(xb[t].x, w2.x, acc[rr][t]); acc[rr][t] = fmaf(xb[t].y, w2.y, acc[rr][t]);
                        acc[rr][t] = fmaf(xb[t].z, w3.x, acc[rr][t]); acc[rr][t] = fmaf(xb[t].w, w3.y, acc[rr][t]);
                    }
                } else {
                    const float4* ar4 = reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(ea_ptr) + (size_t) r * (size_t) (2 * hc_dim));
                    const float4 wa = ar4[k4], wb = ar4[k4 + 1];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        acc[rr][t] = fmaf(xa[t].x, wa.x, acc[rr][t]); acc[rr][t] = fmaf(xa[t].y, wa.y, acc[rr][t]);
                        acc[rr][t] = fmaf(xa[t].z, wa.z, acc[rr][t]); acc[rr][t] = fmaf(xa[t].w, wa.w, acc[rr][t]);
                        acc[rr][t] = fmaf(xb[t].x, wb.x, acc[rr][t]); acc[rr][t] = fmaf(xb[t].y, wb.y, acc[rr][t]);
                        acc[rr][t] = fmaf(xb[t].z, wb.z, acc[rr][t]); acc[rr][t] = fmaf(xb[t].w, wb.w, acc[rr][t]);
                    }
                }
            }
        }
        // Phase 2: na * right half of entry_a_eff
        {
            float4 xa[NT], xb[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                xa[t] = na4[(size_t) t * (size_t) ld4 + (size_t) k4];
                xb[t] = na4[(size_t) t * (size_t) ld4 + (size_t) k4 + 1];
            }
#pragma unroll
            for (int rr = 0; rr < RPB; ++rr) {
                const int r = r0 + rr;
                if (FP16) {
                    const uint4 w = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(ea_ptr) + (size_t) r * (size_t) (2 * hc_dim) + hc_dim)[k8];
                    const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                    const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                    const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
                    const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        acc[rr][t] = fmaf(xa[t].x, w0.x, acc[rr][t]); acc[rr][t] = fmaf(xa[t].y, w0.y, acc[rr][t]);
                        acc[rr][t] = fmaf(xa[t].z, w1.x, acc[rr][t]); acc[rr][t] = fmaf(xa[t].w, w1.y, acc[rr][t]);
                        acc[rr][t] = fmaf(xb[t].x, w2.x, acc[rr][t]); acc[rr][t] = fmaf(xb[t].y, w2.y, acc[rr][t]);
                        acc[rr][t] = fmaf(xb[t].z, w3.x, acc[rr][t]); acc[rr][t] = fmaf(xb[t].w, w3.y, acc[rr][t]);
                    }
                } else {
                    const float4* ar4 = reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(ea_ptr) + (size_t) r * (size_t) (2 * hc_dim) + hc_dim);
                    const float4 wa = ar4[k4], wb = ar4[k4 + 1];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        acc[rr][t] = fmaf(xa[t].x, wa.x, acc[rr][t]); acc[rr][t] = fmaf(xa[t].y, wa.y, acc[rr][t]);
                        acc[rr][t] = fmaf(xa[t].z, wa.z, acc[rr][t]); acc[rr][t] = fmaf(xa[t].w, wa.w, acc[rr][t]);
                        acc[rr][t] = fmaf(xb[t].x, wb.x, acc[rr][t]); acc[rr][t] = fmaf(xb[t].y, wb.y, acc[rr][t]);
                        acc[rr][t] = fmaf(xb[t].z, wb.z, acc[rr][t]); acc[rr][t] = fmaf(xb[t].w, wb.w, acc[rr][t]);
                    }
                }
            }
        }
    }

    __shared__ float smem[RPB][NT][4];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int rr = 0; rr < RPB; ++rr) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float s = warp_sum_f32(acc[rr][t]);
            if (lane == 0) smem[rr][t][warp] = s;
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int rr = 0; rr < RPB; ++rr) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float tot = (tid < 4) ? smem[rr][t][tid] : 0.0f;
                tot = warp_sum_f32(tot);
                if (tid == 0) {
                    tmp_part[((size_t) sk * (size_t) NT + (size_t) t) * (size_t) rank + (size_t) (r0 + rr)] =
                        tot * out_scale;
                }
            }
        }
    }
}

// ============================================================================
// 3. Coalesced Multi-Token Split-K proj_b_add & proj_b_add_pair (NT=1..8, SK=1/2/4)
// ============================================================================
template <int NT, int SK, bool FP16>
__global__ void proj_b_add_sk_kernel(const float* __restrict__ tmp_part, int tmp_ld, int tmp_r0,
                                     const void* __restrict__ b_t_ptr, float* __restrict__ y, int y_ld, int out_dim,
                                     int rank, float b_inv_scale) {
    const int idx2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int out2 = out_dim >> 1;
    const int y_ld2 = y_ld >> 1;

    __shared__ float s_tmp[NT * 128];
    const int tot_tmp = NT * rank;
    for (int i = threadIdx.x; i < tot_tmp; i += blockDim.x) {
        const int t = i / rank;
        const int r = i - t * rank;
        float s = 0.0f;
#pragma unroll
        for (int sk = 0; sk < SK; ++sk) {
            s += tmp_part[((size_t) sk * (size_t) NT + (size_t) t) * (size_t) tmp_ld + (size_t) (tmp_r0 + r)];
        }
        s_tmp[i] = s * b_inv_scale;
    }
    __syncthreads();
    if (idx2 >= out2) return;

    float a0[NT], a1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (int r = 0; r < rank; ++r) {
        const float2 w = FP16
                             ? __half22float2(reinterpret_cast<const __half2*>(b_t_ptr)[(size_t) r * (size_t) out2 +
                                                                                        (size_t) idx2])
                             : reinterpret_cast<const float2*>(b_t_ptr)[(size_t) r * (size_t) out2 + (size_t) idx2];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float tv = s_tmp[t * rank + r];
            a0[t] = fmaf(tv, w.x, a0[t]);
            a1[t] = fmaf(tv, w.y, a1[t]);
        }
    }

    float2* y2 = reinterpret_cast<float2*>(y);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float2 cur = y2[(size_t) t * (size_t) y_ld2 + (size_t) idx2];
        cur.x += a0[t];
        cur.y += a1[t];
        y2[(size_t) t * (size_t) y_ld2 + (size_t) idx2] = cur;
    }
}

// Fused ShExp Gate + Up proj_b_add in ONE launch (blockIdx.y = 0 -> gate, 1 -> up).
template <int NT, int SK, bool FP16>
__global__ void proj_b_add_pair_sk_kernel(const float* __restrict__ tmp_part, int tmp_ld,
                                          const void* __restrict__ bt0_ptr, const void* __restrict__ bt1_ptr,
                                          float* __restrict__ y0, int y0_ld, float* __restrict__ y1, int y1_ld,
                                          int out_dim, int rank, float b_inv_scale) {
    const int which = blockIdx.y;
    const int tmp_r0 = which * rank;
    const void* b_t_ptr = which ? bt1_ptr : bt0_ptr;
    float* y = which ? y1 : y0;
    const int y_ld = which ? y1_ld : y0_ld;

    const int idx2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int out2 = out_dim >> 1;
    const int y_ld2 = y_ld >> 1;

    __shared__ float s_tmp[NT * 64];
    const int tot_tmp = NT * rank;
    for (int i = threadIdx.x; i < tot_tmp; i += blockDim.x) {
        const int t = i / rank;
        const int r = i - t * rank;
        float s = 0.0f;
#pragma unroll
        for (int sk = 0; sk < SK; ++sk) {
            s += tmp_part[((size_t) sk * (size_t) NT + (size_t) t) * (size_t) tmp_ld + (size_t) (tmp_r0 + r)];
        }
        s_tmp[i] = s * b_inv_scale;
    }
    __syncthreads();
    if (idx2 >= out2) return;

    float a0[NT], a1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (int r = 0; r < rank; ++r) {
        const float2 w = FP16
                             ? __half22float2(reinterpret_cast<const __half2*>(b_t_ptr)[(size_t) r * (size_t) out2 +
                                                                                        (size_t) idx2])
                             : reinterpret_cast<const float2*>(b_t_ptr)[(size_t) r * (size_t) out2 + (size_t) idx2];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float tv = s_tmp[t * rank + r];
            a0[t] = fmaf(tv, w.x, a0[t]);
            a1[t] = fmaf(tv, w.y, a1[t]);
        }
    }

    float2* y2 = reinterpret_cast<float2*>(y);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float2 cur = y2[(size_t) t * (size_t) y_ld2 + (size_t) idx2];
        cur.x += a0[t];
        cur.y += a1[t];
        y2[(size_t) t * (size_t) y_ld2 + (size_t) idx2] = cur;
    }
}

// ============================================================================
// 4. Warp-Split-R CrossPassMixer Combine (W=4 warps/block, SK=1/2, 128B warp loads)
// ============================================================================
// Launch: grid((hc_dim/2 + 31) / 32), block(32 * W). Never early-returns before __syncthreads()!
template <int NT, int W, int SK, bool FP16>
__global__ void mixer_combine_wsplit_sk_kernel(const float* __restrict__ x, const float* __restrict__ tmp_part,
                                               const void* __restrict__ mix_b_t_ptr, const float* __restrict__ g_eff,
                                               const float* __restrict__ dk1_eff, float* __restrict__ R_out, int hc_dim,
                                               int rank, float b_inv_scale) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int idx2 = blockIdx.x * 32 + lane;
    const int out2 = hc_dim >> 1;
    const bool active = (idx2 < out2);

    __shared__ float s_buf[(NT * 128 > (W * 32 * 2)) ? (NT * 128) : (W * 32 * 2)];
    const int tot_tmp = NT * rank;
    for (int i = threadIdx.x; i < tot_tmp; i += blockDim.x) {
        const int t = i / rank;
        const int r = i - t * rank;
        float s = 0.0f;
#pragma unroll
        for (int sk = 0; sk < SK; ++sk) {
            s += tmp_part[((size_t) sk * (size_t) NT + (size_t) t) * (size_t) rank + (size_t) r];
        }
        s_buf[i] = s * b_inv_scale;
    }
    __syncthreads();

    float a0[NT], a1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    if (active) {
        const int r_per_w = rank / W;
        const int r_beg = wid * r_per_w;
        const int r_end = (wid == W - 1) ? rank : (r_beg + r_per_w);
        for (int r = r_beg; r < r_end; ++r) {
            const float2 w = FP16 ? __half22float2(reinterpret_cast<const __half2*>(
                                        mix_b_t_ptr)[(size_t) r * (size_t) out2 + (size_t) idx2])
                                  : reinterpret_cast<const float2*>(
                                        mix_b_t_ptr)[(size_t) r * (size_t) out2 + (size_t) idx2];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float tv = s_buf[t * rank + r];
                a0[t] = fmaf(tv, w.x, a0[t]);
                a1[t] = fmaf(tv, w.y, a1[t]);
            }
        }
    }
    __syncthreads();

    const float2 g2 = (wid == 0 && active) ? reinterpret_cast<const float2*>(g_eff)[idx2] : make_float2(0.0f, 0.0f);
    const float2 k2 = (wid == 0 && active) ? reinterpret_cast<const float2*>(dk1_eff)[idx2] : make_float2(0.0f, 0.0f);
    const float2* x2 = reinterpret_cast<const float2*>(x);
    float2* o2 = reinterpret_cast<float2*>(R_out);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        s_buf[(wid * 32 + lane) * 2 + 0] = a0[t];
        s_buf[(wid * 32 + lane) * 2 + 1] = a1[t];
        __syncthreads();
        if (wid == 0 && active) {
            float s0 = a0[t], s1 = a1[t];
#pragma unroll
            for (int w = 1; w < W; ++w) {
                s0 += s_buf[(w * 32 + lane) * 2 + 0];
                s1 += s_buf[(w * 32 + lane) * 2 + 1];
            }
            const float2 xv = x2[(size_t) t * (size_t) out2 + (size_t) idx2];
            o2[(size_t) t * (size_t) out2 + (size_t) idx2] =
                make_float2(fmaf(g2.x, s0, k2.x * xv.x), fmaf(g2.y, s1, k2.y * xv.y));
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. Warp-Split-R WorkspaceEntry Combine (W=4 warps/block, SK=1/2)
// ============================================================================
template <int NT, int W, int SK, bool FP16>
__global__ void workspace_combine_wsplit_sk_kernel(const float* __restrict__ anchor, const float* __restrict__ ns_unit,
                                                   const float* __restrict__ norm_s_w, const float* __restrict__ rms_a,
                                                   const float* __restrict__ tmp_part,
                                                   const void* __restrict__ entry_b_t_ptr,
                                                   const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                                                   float* __restrict__ R_out, int n_embd, int hc, int hc_dim, int rank,
                                                   float b_inv_scale) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int idx2 = blockIdx.x * 32 + lane;
    const int out2 = hc_dim >> 1;
    const bool active = (idx2 < out2);

    __shared__ float s_buf[(NT * 128 > (W * 32 * 2)) ? (NT * 128) : (W * 32 * 2)];
    const int tot_tmp = NT * rank;
    for (int i = threadIdx.x; i < tot_tmp; i += blockDim.x) {
        const int t = i / rank;
        const int r = i - t * rank;
        float s = 0.0f;
#pragma unroll
        for (int sk = 0; sk < SK; ++sk) {
            s += tmp_part[((size_t) sk * (size_t) NT + (size_t) t) * (size_t) rank + (size_t) r];
        }
        s_buf[i] = s * b_inv_scale;
    }
    __syncthreads();

    float a0[NT], a1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    if (active) {
        const int r_per_w = rank / W;
        const int r_beg = wid * r_per_w;
        const int r_end = (wid == W - 1) ? rank : (r_beg + r_per_w);
        for (int r = r_beg; r < r_end; ++r) {
            const float2 w = FP16 ? __half22float2(reinterpret_cast<const __half2*>(
                                        entry_b_t_ptr)[(size_t) r * (size_t) out2 + (size_t) idx2])
                                  : reinterpret_cast<const float2*>(
                                        entry_b_t_ptr)[(size_t) r * (size_t) out2 + (size_t) idx2];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float tv = s_buf[t * rank + r];
                a0[t] = fmaf(tv, w.x, a0[t]);
                a1[t] = fmaf(tv, w.y, a1[t]);
            }
        }
    }
    __syncthreads();

    const int c = active ? ((idx2 << 1) / n_embd) : 0;
    const float2 nw2 = (wid == 0 && active) ? reinterpret_cast<const float2*>(norm_s_w)[idx2] : make_float2(0.0f, 0.0f);
    const float2 gs2 = (wid == 0 && active) ? reinterpret_cast<const float2*>(gs_eff)[idx2] : make_float2(0.0f, 0.0f);
    const float2 gm2 = (wid == 0 && active) ? reinterpret_cast<const float2*>(gm_eff)[idx2] : make_float2(0.0f, 0.0f);
    const float2* anc2 = reinterpret_cast<const float2*>(anchor);
    const float2* nsu2 = reinterpret_cast<const float2*>(ns_unit);
    float2* o2 = reinterpret_cast<float2*>(R_out);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        s_buf[(wid * 32 + lane) * 2 + 0] = a0[t];
        s_buf[(wid * 32 + lane) * 2 + 1] = a1[t];
        __syncthreads();
        if (wid == 0 && active) {
            float s0 = a0[t], s1 = a1[t];
#pragma unroll
            for (int w = 1; w < W; ++w) {
                s0 += s_buf[(w * 32 + lane) * 2 + 0];
                s1 += s_buf[(w * 32 + lane) * 2 + 1];
            }
            const float ra = rms_a[(size_t) t * (size_t) hc + (size_t) c];
            const float2 av = anc2[(size_t) t * (size_t) out2 + (size_t) idx2];
            const float2 sv = nsu2[(size_t) t * (size_t) out2 + (size_t) idx2];
            const float sh0 = sv.x * nw2.x * ra;
            const float sh1 = sv.y * nw2.y * ra;
            o2[(size_t) t * (size_t) out2 + (size_t) idx2] =
                make_float2(fmaf(gm2.x, s0, fmaf(gs2.x, sh0 - av.x, av.x)),
                            fmaf(gm2.y, s1, fmaf(gs2.y, sh1 - av.y, av.y)));
        }
        __syncthreads();
    }
}

// ============================================================================
// 6. Fused GDN alpha/beta LoRA B-projection (with SK reduction) + softplus/sigmoid epilogue
// ============================================================================
template <int NT, int SK, bool FP16>
__global__ void gdn_ab_lora_epilogue_sk_kernel(const float* __restrict__ alpha_base,
                                               const float* __restrict__ beta_base,
                                               const float* __restrict__ tmp_part, int tmp_ld, int r0_a, int r0_b,
                                               const void* __restrict__ bt_a, const void* __restrict__ bt_b,
                                               int rank_a, int rank_b, float b_inv_scale,
                                               const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                               float* __restrict__ gate_out, float* __restrict__ beta_out, int hv) {
    const int h = threadIdx.x;
    __shared__ float s_a[NT * 32], s_b[NT * 32];
    for (int i = h; i < NT * rank_a; i += blockDim.x) {
        const int t = i / rank_a, r = i - t * rank_a;
        float s = 0.0f;
#pragma unroll
        for (int sk = 0; sk < SK; ++sk)
            s += tmp_part[((size_t) sk * (size_t) NT + (size_t) t) * (size_t) tmp_ld + (size_t) (r0_a + r)];
        s_a[i] = s * b_inv_scale;
    }
    for (int i = h; i < NT * rank_b; i += blockDim.x) {
        const int t = i / rank_b, r = i - t * rank_b;
        float s = 0.0f;
#pragma unroll
        for (int sk = 0; sk < SK; ++sk)
            s += tmp_part[((size_t) sk * (size_t) NT + (size_t) t) * (size_t) tmp_ld + (size_t) (r0_b + r)];
        s_b[i] = s * b_inv_scale;
    }
    __syncthreads();
    if (h >= hv) return;

    const float dtv = dt[h];
    const float sav = ssm_a[h];
    float da[NT], db[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { da[t] = 0.0f; db[t] = 0.0f; }

    if (bt_a != nullptr) {
        for (int r = 0; r < rank_a; ++r) {
            const float w = FP16 ? __half2float(reinterpret_cast<const __half*>(bt_a)[(size_t) r * (size_t) hv + h])
                                 : reinterpret_cast<const float*>(bt_a)[(size_t) r * (size_t) hv + h];
#pragma unroll
            for (int t = 0; t < NT; ++t) da[t] = fmaf(s_a[t * rank_a + r], w, da[t]);
        }
    }
    if (bt_b != nullptr) {
        for (int r = 0; r < rank_b; ++r) {
            const float w = FP16 ? __half2float(reinterpret_cast<const __half*>(bt_b)[(size_t) r * (size_t) hv + h])
                                 : reinterpret_cast<const float*>(bt_b)[(size_t) r * (size_t) hv + h];
#pragma unroll
            for (int t = 0; t < NT; ++t) db[t] = fmaf(s_b[t * rank_b + r], w, db[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const size_t idx = (size_t) t * (size_t) hv + (size_t) h;
        const float a = alpha_base[idx] + da[t] + dtv;
        const float sp = (a > 20.0f) ? a : log1pf(expf(a));
        gate_out[idx] = sp * sav;
        const float b = beta_base[idx] + db[t];
        beta_out[idx] = 1.0f / (1.0f + expf(-b));
    }
}

// ============================================================================
// 7. Prefill Vectorized Helpers (FP32->FP16 pack, Workspace/Mixer delta combines)
// ============================================================================
__global__ void f32_to_f16_rows_f4_kernel(const float* __restrict__ src, int src_ld, __half* __restrict__ dst,
                                          int cols, int rows) {
    const int c4 = cols >> 2;
    const size_t idx4 = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total4 = (size_t) rows * (size_t) c4;
    if (idx4 >= total4) return;
    const int r = (int) (idx4 / (size_t) c4);
    const int c = (int) (idx4 - (size_t) r * (size_t) c4);
    const float4 v = reinterpret_cast<const float4*>(src + (size_t) r * (size_t) src_ld)[c];
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const unsigned int*>(&h0);
    out.y = *reinterpret_cast<const unsigned int*>(&h1);
    reinterpret_cast<uint2*>(dst)[idx4] = out;
}

__global__ void workspace_combine_unit_delta_f4_kernel(const float* __restrict__ anchor,
                                                       const float* __restrict__ ns_unit,
                                                       const float* __restrict__ norm_s_w,
                                                       const float* __restrict__ rms_a,
                                                       const float* __restrict__ delta,
                                                       const float* __restrict__ gs_eff,
                                                       const float* __restrict__ gm_eff,
                                                       float* __restrict__ R_out, int n_embd, int hc, int hc_dim) {
    const int j4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int out4 = hc_dim >> 2;
    const int t = blockIdx.y;
    if (j4 >= out4) return;
    const int c = (j4 << 2) / n_embd;  // n_embd % 4 == 0
    const size_t idx4 = (size_t) t * (size_t) out4 + (size_t) j4;
    const float ra = rms_a[(size_t) t * (size_t) hc + (size_t) c];
    const float4 a = reinterpret_cast<const float4*>(anchor)[idx4];
    const float4 ns = reinterpret_cast<const float4*>(ns_unit)[idx4];
    const float4 nw = reinterpret_cast<const float4*>(norm_s_w)[j4];
    const float4 d = reinterpret_cast<const float4*>(delta)[idx4];
    const float4 gs = reinterpret_cast<const float4*>(gs_eff)[j4];
    const float4 gm = reinterpret_cast<const float4*>(gm_eff)[j4];
    reinterpret_cast<float4*>(R_out)[idx4] = make_float4(
        fmaf(gm.x, d.x, fmaf(gs.x, ns.x * nw.x * ra - a.x, a.x)),
        fmaf(gm.y, d.y, fmaf(gs.y, ns.y * nw.y * ra - a.y, a.y)),
        fmaf(gm.z, d.z, fmaf(gs.z, ns.z * nw.z * ra - a.z, a.z)),
        fmaf(gm.w, d.w, fmaf(gs.w, ns.w * nw.w * ra - a.w, a.w)));
}

__global__ void mixer_combine_dk1_delta_f4_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                                                  const float* __restrict__ g_eff, const float* __restrict__ dk1_eff,
                                                  float* __restrict__ R_out, int hc_dim) {
    const int j4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int out4 = hc_dim >> 2;
    const int t = blockIdx.y;
    if (j4 >= out4) return;
    const size_t idx4 = (size_t) t * (size_t) out4 + (size_t) j4;
    const float4 xv = reinterpret_cast<const float4*>(x)[idx4];
    const float4 dv = reinterpret_cast<const float4*>(delta)[idx4];
    const float4 g = reinterpret_cast<const float4*>(g_eff)[j4];
    const float4 k = reinterpret_cast<const float4*>(dk1_eff)[j4];
    reinterpret_cast<float4*>(R_out)[idx4] = make_float4(
        fmaf(g.x, dv.x, k.x * xv.x), fmaf(g.y, dv.y, k.y * xv.y),
        fmaf(g.z, dv.z, k.z * xv.z), fmaf(g.w, dv.w, k.w * xv.w));
}

// ============================================================================
// 8. Dispatch Wrappers (NT = 1..8)
// ============================================================================
#define LOOP_DISPATCH_NT(N_TOK, CALL) \
    switch (N_TOK) {                  \
        case 1: CALL(1); break;       \
        case 2: CALL(2); break;       \
        case 3: CALL(3); break;       \
        case 4: CALL(4); break;       \
        case 5: CALL(5); break;       \
        case 6: CALL(6); break;       \
        case 7: CALL(7); break;       \
        case 8: CALL(8); break;       \
        default: break;               \
    }

inline int pick_proj_a_split_k(int in_dim, int rank, int rpb) {
    if (in_dim < 2048) return 1;
    const int row_blocks = rank / rpb;
    if (row_blocks <= 16) return 4;
    if (row_blocks <= 32) return 2;
    return 1;
}

inline int pick_proj_a_rpb(int rank) {
    if (rank >= 128 && (rank % 4) == 0) return 4;
    if ((rank % 2) == 0) return 2;
    return 1;
}

inline void launch_proj_a_sm60(const float* x, int x_ld, const void* a_ptr, float* tmp_part, int in_dim, int rank,
                               int rpb, int split_k, bool fp16, float out_scale, int n_tok, cudaStream_t cs) {
    const dim3 grid((unsigned) (rank / rpb), (unsigned) split_k);
    if (fp16) {
        if (rpb == 4) {
#define CALL_PA(NT) proj_a_rpb_sk_kernel<NT, 4, true><<<grid, 128, 0, cs>>>(x, x_ld, a_ptr, tmp_part, in_dim, rank, split_k, out_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_PA);
#undef CALL_PA
        } else if (rpb == 2) {
#define CALL_PA(NT) proj_a_rpb_sk_kernel<NT, 2, true><<<grid, 128, 0, cs>>>(x, x_ld, a_ptr, tmp_part, in_dim, rank, split_k, out_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_PA);
#undef CALL_PA
        } else {
#define CALL_PA(NT) proj_a_rpb_sk_kernel<NT, 1, true><<<grid, 128, 0, cs>>>(x, x_ld, a_ptr, tmp_part, in_dim, rank, split_k, out_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_PA);
#undef CALL_PA
        }
    } else {
        if (rpb == 4) {
#define CALL_PA(NT) proj_a_rpb_sk_kernel<NT, 4, false><<<grid, 128, 0, cs>>>(x, x_ld, a_ptr, tmp_part, in_dim, rank, split_k, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_PA);
#undef CALL_PA
        } else if (rpb == 2) {
#define CALL_PA(NT) proj_a_rpb_sk_kernel<NT, 2, false><<<grid, 128, 0, cs>>>(x, x_ld, a_ptr, tmp_part, in_dim, rank, split_k, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_PA);
#undef CALL_PA
        } else {
#define CALL_PA(NT) proj_a_rpb_sk_kernel<NT, 1, false><<<grid, 128, 0, cs>>>(x, x_ld, a_ptr, tmp_part, in_dim, rank, split_k, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_PA);
#undef CALL_PA
        }
    }
}

inline void launch_proj_a_in16_sm60(const uint16_t* x_f16, int x_ld, const void* a_ptr, float* tmp_part, int in_dim,
                                    int rank, int rpb, int split_k, bool fp16, float out_scale, int n_tok,
                                    cudaStream_t cs) {
    const dim3 grid((unsigned) (rank / rpb), (unsigned) split_k);
    if (fp16) {
        if (rpb == 2) {
#define CALL_PAI(NT) proj_a_in16_rpb_sk_kernel<NT, 2, true><<<grid, 128, 0, cs>>>(x_f16, x_ld, a_ptr, tmp_part, in_dim, rank, split_k, out_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_PAI);
#undef CALL_PAI
        } else {
#define CALL_PAI(NT) proj_a_in16_rpb_sk_kernel<NT, 1, true><<<grid, 128, 0, cs>>>(x_f16, x_ld, a_ptr, tmp_part, in_dim, rank, split_k, out_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_PAI);
#undef CALL_PAI
        }
    } else {
        if (rpb == 2) {
#define CALL_PAI(NT) proj_a_in16_rpb_sk_kernel<NT, 2, false><<<grid, 128, 0, cs>>>(x_f16, x_ld, a_ptr, tmp_part, in_dim, rank, split_k, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_PAI);
#undef CALL_PAI
        } else {
#define CALL_PAI(NT) proj_a_in16_rpb_sk_kernel<NT, 1, false><<<grid, 128, 0, cs>>>(x_f16, x_ld, a_ptr, tmp_part, in_dim, rank, split_k, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_PAI);
#undef CALL_PAI
        }
    }
}

inline void launch_workspace_proj_a_sm60(const float* ns, const float* na, const void* ea_ptr, float* tmp_part,
                                         int hc_dim, int rank, int rpb, int split_k, bool fp16, float out_scale,
                                         int n_tok, cudaStream_t cs) {
    const dim3 grid((unsigned) (rank / rpb), (unsigned) split_k);
    if (fp16) {
        if (rpb == 4) {
#define CALL_WPA(NT) workspace_proj_a_rpb_sk_kernel<NT, 4, true><<<grid, 128, 0, cs>>>(ns, na, ea_ptr, tmp_part, hc_dim, rank, split_k, out_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_WPA);
#undef CALL_WPA
        } else {
#define CALL_WPA(NT) workspace_proj_a_rpb_sk_kernel<NT, 1, true><<<grid, 128, 0, cs>>>(ns, na, ea_ptr, tmp_part, hc_dim, rank, split_k, out_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_WPA);
#undef CALL_WPA
        }
    } else {
        if (rpb == 4) {
#define CALL_WPA(NT) workspace_proj_a_rpb_sk_kernel<NT, 4, false><<<grid, 128, 0, cs>>>(ns, na, ea_ptr, tmp_part, hc_dim, rank, split_k, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_WPA);
#undef CALL_WPA
        } else {
#define CALL_WPA(NT) workspace_proj_a_rpb_sk_kernel<NT, 1, false><<<grid, 128, 0, cs>>>(ns, na, ea_ptr, tmp_part, hc_dim, rank, split_k, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_WPA);
#undef CALL_WPA
        }
    }
}

inline void launch_proj_b_add_sm60(const float* tmp_part, int tmp_ld, int tmp_r0, const void* b_t_ptr, float* y,
                                   int y_ld, int out_dim, int rank, int split_k, bool fp16, float b_inv_scale,
                                   int n_tok, cudaStream_t cs) {
    const int out2 = out_dim >> 1;
    const int blk = (out2 >= 2048) ? 64 : 128;
    const unsigned grid = (unsigned) ((out2 + blk - 1) / blk);
    if (fp16) {
        if (split_k == 4) {
#define CALL_PB(NT) proj_b_add_sk_kernel<NT, 4, true><<<grid, blk, 0, cs>>>(tmp_part, tmp_ld, tmp_r0, b_t_ptr, y, y_ld, out_dim, rank, b_inv_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_PB);
#undef CALL_PB
        } else if (split_k == 2) {
#define CALL_PB(NT) proj_b_add_sk_kernel<NT, 2, true><<<grid, blk, 0, cs>>>(tmp_part, tmp_ld, tmp_r0, b_t_ptr, y, y_ld, out_dim, rank, b_inv_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_PB);
#undef CALL_PB
        } else {
#define CALL_PB(NT) proj_b_add_sk_kernel<NT, 1, true><<<grid, blk, 0, cs>>>(tmp_part, tmp_ld, tmp_r0, b_t_ptr, y, y_ld, out_dim, rank, b_inv_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_PB);
#undef CALL_PB
        }
    } else {
        if (split_k == 4) {
#define CALL_PB(NT) proj_b_add_sk_kernel<NT, 4, false><<<grid, blk, 0, cs>>>(tmp_part, tmp_ld, tmp_r0, b_t_ptr, y, y_ld, out_dim, rank, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_PB);
#undef CALL_PB
        } else if (split_k == 2) {
#define CALL_PB(NT) proj_b_add_sk_kernel<NT, 2, false><<<grid, blk, 0, cs>>>(tmp_part, tmp_ld, tmp_r0, b_t_ptr, y, y_ld, out_dim, rank, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_PB);
#undef CALL_PB
        } else {
#define CALL_PB(NT) proj_b_add_sk_kernel<NT, 1, false><<<grid, blk, 0, cs>>>(tmp_part, tmp_ld, tmp_r0, b_t_ptr, y, y_ld, out_dim, rank, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_PB);
#undef CALL_PB
        }
    }
}

inline void launch_proj_b_add_pair_sm60(const float* tmp_part, int tmp_ld, const void* bt0_ptr, const void* bt1_ptr,
                                        float* y0, int y0_ld, float* y1, int y1_ld, int out_dim, int rank, int split_k,
                                        bool fp16, float b_inv_scale, int n_tok, cudaStream_t cs) {
    const int out2 = out_dim >> 1;
    const int blk = 64;
    const dim3 grid((unsigned) ((out2 + blk - 1) / blk), 2u);
    if (fp16) {
        if (split_k == 4) {
#define CALL_PBP(NT) proj_b_add_pair_sk_kernel<NT, 4, true><<<grid, blk, 0, cs>>>(tmp_part, tmp_ld, bt0_ptr, bt1_ptr, y0, y0_ld, y1, y1_ld, out_dim, rank, b_inv_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_PBP);
#undef CALL_PBP
        } else {
#define CALL_PBP(NT) proj_b_add_pair_sk_kernel<NT, 2, true><<<grid, blk, 0, cs>>>(tmp_part, tmp_ld, bt0_ptr, bt1_ptr, y0, y0_ld, y1, y1_ld, out_dim, rank, b_inv_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_PBP);
#undef CALL_PBP
        }
    } else {
        if (split_k == 4) {
#define CALL_PBP(NT) proj_b_add_pair_sk_kernel<NT, 4, false><<<grid, blk, 0, cs>>>(tmp_part, tmp_ld, bt0_ptr, bt1_ptr, y0, y0_ld, y1, y1_ld, out_dim, rank, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_PBP);
#undef CALL_PBP
        } else {
#define CALL_PBP(NT) proj_b_add_pair_sk_kernel<NT, 2, false><<<grid, blk, 0, cs>>>(tmp_part, tmp_ld, bt0_ptr, bt1_ptr, y0, y0_ld, y1, y1_ld, out_dim, rank, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_PBP);
#undef CALL_PBP
        }
    }
}

inline void launch_mixer_combine_sm60(const float* x, const float* tmp_part, const void* mb_t_ptr, const float* g_eff,
                                      const float* dk1_eff, float* R_out, int hc_dim, int rank, int split_k, bool fp16,
                                      float b_inv_scale, int n_tok, cudaStream_t cs) {
    const unsigned grid = (unsigned) (((hc_dim >> 1) + 31) / 32);
    if (fp16) {
        if (split_k == 2) {
#define CALL_MC(NT) mixer_combine_wsplit_sk_kernel<NT, 4, 2, true><<<grid, 128, 0, cs>>>(x, tmp_part, mb_t_ptr, g_eff, dk1_eff, R_out, hc_dim, rank, b_inv_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_MC);
#undef CALL_MC
        } else {
#define CALL_MC(NT) mixer_combine_wsplit_sk_kernel<NT, 4, 1, true><<<grid, 128, 0, cs>>>(x, tmp_part, mb_t_ptr, g_eff, dk1_eff, R_out, hc_dim, rank, b_inv_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_MC);
#undef CALL_MC
        }
    } else {
        if (split_k == 2) {
#define CALL_MC(NT) mixer_combine_wsplit_sk_kernel<NT, 4, 2, false><<<grid, 128, 0, cs>>>(x, tmp_part, mb_t_ptr, g_eff, dk1_eff, R_out, hc_dim, rank, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_MC);
#undef CALL_MC
        } else {
#define CALL_MC(NT) mixer_combine_wsplit_sk_kernel<NT, 4, 1, false><<<grid, 128, 0, cs>>>(x, tmp_part, mb_t_ptr, g_eff, dk1_eff, R_out, hc_dim, rank, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_MC);
#undef CALL_MC
        }
    }
}

inline void launch_workspace_combine_sm60(const float* anchor, const float* ns_unit, const float* norm_s_w,
                                          const float* rms_a, const float* tmp_part, const void* eb_t_ptr,
                                          const float* gs_eff, const float* gm_eff, float* R_out, int n_embd, int hc,
                                          int hc_dim, int rank, int split_k, bool fp16, float b_inv_scale, int n_tok,
                                          cudaStream_t cs) {
    const unsigned grid = (unsigned) (((hc_dim >> 1) + 31) / 32);
    if (fp16) {
        if (split_k == 2) {
#define CALL_WC(NT) workspace_combine_wsplit_sk_kernel<NT, 4, 2, true><<<grid, 128, 0, cs>>>(anchor, ns_unit, norm_s_w, rms_a, tmp_part, eb_t_ptr, gs_eff, gm_eff, R_out, n_embd, hc, hc_dim, rank, b_inv_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_WC);
#undef CALL_WC
        } else {
#define CALL_WC(NT) workspace_combine_wsplit_sk_kernel<NT, 4, 1, true><<<grid, 128, 0, cs>>>(anchor, ns_unit, norm_s_w, rms_a, tmp_part, eb_t_ptr, gs_eff, gm_eff, R_out, n_embd, hc, hc_dim, rank, b_inv_scale)
            LOOP_DISPATCH_NT(n_tok, CALL_WC);
#undef CALL_WC
        }
    } else {
        if (split_k == 2) {
#define CALL_WC(NT) workspace_combine_wsplit_sk_kernel<NT, 4, 2, false><<<grid, 128, 0, cs>>>(anchor, ns_unit, norm_s_w, rms_a, tmp_part, eb_t_ptr, gs_eff, gm_eff, R_out, n_embd, hc, hc_dim, rank, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_WC);
#undef CALL_WC
        } else {
#define CALL_WC(NT) workspace_combine_wsplit_sk_kernel<NT, 4, 1, false><<<grid, 128, 0, cs>>>(anchor, ns_unit, norm_s_w, rms_a, tmp_part, eb_t_ptr, gs_eff, gm_eff, R_out, n_embd, hc, hc_dim, rank, 1.0f)
            LOOP_DISPATCH_NT(n_tok, CALL_WC);
#undef CALL_WC
        }
    }
}

inline void launch_gdn_ab_lora_epilogue_sm60(const float* alpha_base, const float* beta_base, const float* tmp_part,
                                             int tmp_ld, int r0_a, int r0_b, const void* bt_a, const void* bt_b,
                                             int rank_a, int rank_b, int split_k, bool fp16, float b_inv_scale,
                                             const float* dt, const float* ssm_a, float* gate_out, float* beta_out,
                                             int hv, int n_tok, cudaStream_t cs) {
    if (fp16) {
        if (split_k == 2) {
#define CALL_AB(NT) gdn_ab_lora_epilogue_sk_kernel<NT, 2, true><<<1, 64, 0, cs>>>(alpha_base, beta_base, tmp_part, tmp_ld, r0_a, r0_b, bt_a, bt_b, rank_a, rank_b, b_inv_scale, dt, ssm_a, gate_out, beta_out, hv)
            LOOP_DISPATCH_NT(n_tok, CALL_AB);
#undef CALL_AB
        } else {
#define CALL_AB(NT) gdn_ab_lora_epilogue_sk_kernel<NT, 1, true><<<1, 64, 0, cs>>>(alpha_base, beta_base, tmp_part, tmp_ld, r0_a, r0_b, bt_a, bt_b, rank_a, rank_b, b_inv_scale, dt, ssm_a, gate_out, beta_out, hv)
            LOOP_DISPATCH_NT(n_tok, CALL_AB);
#undef CALL_AB
        }
    } else {
        if (split_k == 2) {
#define CALL_AB(NT) gdn_ab_lora_epilogue_sk_kernel<NT, 2, false><<<1, 64, 0, cs>>>(alpha_base, beta_base, tmp_part, tmp_ld, r0_a, r0_b, bt_a, bt_b, rank_a, rank_b, 1.0f, dt, ssm_a, gate_out, beta_out, hv)
            LOOP_DISPATCH_NT(n_tok, CALL_AB);
#undef CALL_AB
        } else {
#define CALL_AB(NT) gdn_ab_lora_epilogue_sk_kernel<NT, 1, false><<<1, 64, 0, cs>>>(alpha_base, beta_base, tmp_part, tmp_ld, r0_a, r0_b, bt_a, bt_b, rank_a, rank_b, 1.0f, dt, ssm_a, gate_out, beta_out, hv)
            LOOP_DISPATCH_NT(n_tok, CALL_AB);
#undef CALL_AB
        }
    }
}

#undef LOOP_DISPATCH_NT

}  // namespace strata::kernels::loop_sm60
