// tools/loop_adapter_sm60_check.cu - Parity + speed microbenchmark for Tesla P100 (sm_60) loop adapter kernels
// using real weights from /mnt/models/strata-data/looped-qwen38/ckpt_final.safetensors.
#include "src/kernels/cuda/loop_adapter_sm60.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels::loop_sm60;

// ---- Reference FP32 kernels (identical to alesha-pro loop_adapter.cu) ----
__global__ void ref_grouped_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                                    float* __restrict__ out, float* __restrict__ rms_out, int n_embd, int hc,
                                    float eps) {
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const size_t base = ((size_t) t * hc + c) * n_embd;
    const float* xr = x + base;
    const float* wr = w + (size_t) c * n_embd;
    float* yr = out + base;
    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) sum += xr[i] * xr[i];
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
            if (rms_out) rms_out[(size_t) t * hc + c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n_embd; i += blockDim.x) yr[i] = xr[i] * inv * wr[i];
}

__global__ void ref_proj_a(const float* __restrict__ x, int x_ld, const float* __restrict__ a,
                           float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* xr = x + (size_t) t * x_ld;
    const float* ar = a + (size_t) r * in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) sum += xr[k] * ar[k];
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f32(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f32(tot);
        if (tid == 0) tmp[(size_t) t * rank + r] = tot;
    }
}

__global__ void ref_proj_b_add(const float* __restrict__ tmp, const float* __restrict__ b_eff,
                               float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * rank;
    const float* br = b_eff + (size_t) o * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * y_ld + o] += acc;
}

__global__ void ref_mixer_combine(const float* __restrict__ x, const float* __restrict__ tmp,
                                  const float* __restrict__ mix_b, const float* __restrict__ g_eff,
                                  const float* __restrict__ dk_eff, float* __restrict__ R_out, int hc_dim, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * hc_dim + j;
    const float xv = x[idx];
    const float* tr = tmp + (size_t) t * rank;
    const float* br = mix_b + (size_t) j * rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}

// Variant C: Warp-split-R mixer_combine_f16: 1 warp (32 threads) covers 64 cols (half2 = 128B warp load),
// W warps per block split rank=128 -> 160 blocks x W warps = 4x-6x higher occupancy on GP100!
template <int NT, int W>
__global__ void mixer_combine_f16_wsplit_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                                const uint16_t* __restrict__ mix_b_t_f16,
                                                const float* __restrict__ g_eff, const float* __restrict__ dk1_eff,
                                                float* __restrict__ R_out, int hc_dim, int rank, float b_inv_scale) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int idx2 = blockIdx.x * 32 + lane;
    const int out2 = hc_dim >> 1;

    __shared__ float s_buf[NT * 128 > (W * 32 * 2) ? (NT * 128) : (W * 32 * 2)];
    const int tot_tmp = NT * rank;
    for (int i = threadIdx.x; i < tot_tmp; i += blockDim.x) s_buf[i] = tmp[i] * b_inv_scale;
    __syncthreads();
    if (idx2 >= out2) return;

    float a0[NT], a1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    const __half2* bt2 = reinterpret_cast<const __half2*>(mix_b_t_f16);
    const int r_per_w = rank / W;
    const int r_beg = wid * r_per_w;
    const int r_end = (wid == W - 1) ? rank : (r_beg + r_per_w);
    for (int r = r_beg; r < r_end; ++r) {
        const float2 w = __half22float2(bt2[(size_t) r * (size_t) out2 + (size_t) idx2]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float tv = s_buf[t * rank + r];
            a0[t] = fmaf(tv, w.x, a0[t]);
            a1[t] = fmaf(tv, w.y, a1[t]);
        }
    }
    __syncthreads();

    // Reduce across W warps one token at a time using s_buf (reused)
    const float2 g2 = (wid == 0) ? reinterpret_cast<const float2*>(g_eff)[idx2] : make_float2(0.0f, 0.0f);
    const float2 k2 = (wid == 0) ? reinterpret_cast<const float2*>(dk1_eff)[idx2] : make_float2(0.0f, 0.0f);
    const float2* x2 = reinterpret_cast<const float2*>(x);
    float2* o2 = reinterpret_cast<float2*>(R_out);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        s_buf[(wid * 32 + lane) * 2 + 0] = a0[t];
        s_buf[(wid * 32 + lane) * 2 + 1] = a1[t];
        __syncthreads();
        if (wid == 0) {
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

// Variant D: 2 rows of A per block (reads x[0..NT-1] ONCE for 2 rows -> halves L2 reads of x!)
// Launch: grid(rank / 2, split_k), block(128). Writes partial[(sk * NT + t) * rank + r].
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
                    acc[rr][t] = fmaf(xa[t].x, w0.x, acc[rr][t]); acc[rr][t] = fmaf(xa[t].y, w0.y, acc[rr][t]);
                    acc[rr][t] = fmaf(xa[t].z, w1.x, acc[rr][t]); acc[rr][t] = fmaf(xa[t].w, w1.y, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].x, w2.x, acc[rr][t]); acc[rr][t] = fmaf(xb[t].y, w2.y, acc[rr][t]);
                    acc[rr][t] = fmaf(xb[t].z, w3.x, acc[rr][t]); acc[rr][t] = fmaf(xb[t].w, w3.y, acc[rr][t]);
                }
            } else {
                const float4* ar4 = reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(a_ptr) + (size_t) r * (size_t) in_dim);
                const float4 wa = ar4[k4];
                const float4 wb = ar4[k4 + 1];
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

    __shared__ float smem[RPB][NT][8];
    const int lane = tid & 31, warp = tid >> 5;
    const int nw = blockDim.x >> 5;
#pragma unroll
    for (int rr = 0; rr < RPB; ++rr) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float s = warp_sum_f32(acc[rr][t]);
            if (lane == 0) smem[rr][t][warp] = s;
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int rr = 0; rr < RPB; ++rr) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float tot = (tid < nw) ? smem[rr][t][tid] : 0.0f;
                tot = warp_sum_f32(tot);
                if (tid == 0) {
                    tmp_part[((size_t) sk * (size_t) NT + (size_t) t) * (size_t) rank + (size_t) (r0 + rr)] =
                        tot * out_scale;
                }
            }
        }
    }
}

// Variant E: proj_b_add_f16 with split_k partial reduction folded into s_tmp load (0 extra launches!)
template <int NT, int SK>
__global__ void proj_b_add_f16_sk_kernel(const float* __restrict__ tmp_part, int tmp_ld, int tmp_r0,
                                         const uint16_t* __restrict__ b_t_f16, float* __restrict__ y, int y_ld,
                                         int out_dim, int rank, float b_inv_scale) {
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
    const __half2* bt2 = reinterpret_cast<const __half2*>(b_t_f16);
    for (int r = 0; r < rank; ++r) {
        const float2 w = __half22float2(bt2[(size_t) r * (size_t) out2 + (size_t) idx2]);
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
        cur.x += a0[t]; cur.y += a1[t];
        y2[(size_t) t * (size_t) y_ld2 + (size_t) idx2] = cur;
    }
}

// Variant B: 4 columns per thread (uint2 = 4 halfs = 64-bit LDG) for mixer_combine to compare vs half2 (2 cols/thread)
template <int NT>
__global__ void mixer_combine_f16_v4_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                            const uint16_t* __restrict__ mix_b_t_f16,
                                            const float* __restrict__ g_eff, const float* __restrict__ dk1_eff,
                                            float* __restrict__ R_out, int hc_dim, int rank, float b_inv_scale) {
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int out4 = hc_dim >> 2;
    __shared__ float s_tmp[NT * 128];
    const int tot_tmp = NT * rank;
    for (int i = threadIdx.x; i < tot_tmp; i += blockDim.x) s_tmp[i] = tmp[i] * b_inv_scale;
    __syncthreads();
    if (idx4 >= out4) return;

    float a0[NT], a1[NT], a2[NT], a3[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) a0[t] = a1[t] = a2[t] = a3[t] = 0.0f;

    const uint2* bt4 = reinterpret_cast<const uint2*>(mix_b_t_f16);
    for (int r = 0; r < rank; ++r) {
        const uint2 w = bt4[(size_t) r * (size_t) out4 + (size_t) idx4];
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float tv = s_tmp[t * rank + r];
            a0[t] = fmaf(tv, w0.x, a0[t]); a1[t] = fmaf(tv, w0.y, a1[t]);
            a2[t] = fmaf(tv, w1.x, a2[t]); a3[t] = fmaf(tv, w1.y, a3[t]);
        }
    }

    const float4 g4 = reinterpret_cast<const float4*>(g_eff)[idx4];
    const float4 k4 = reinterpret_cast<const float4*>(dk1_eff)[idx4];
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* o4 = reinterpret_cast<float4*>(R_out);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float4 xv = x4[(size_t) t * (size_t) out4 + (size_t) idx4];
        o4[(size_t) t * (size_t) out4 + (size_t) idx4] = make_float4(
            fmaf(g4.x, a0[t], k4.x * xv.x), fmaf(g4.y, a1[t], k4.y * xv.y),
            fmaf(g4.z, a2[t], k4.z * xv.z), fmaf(g4.w, a3[t], k4.w * xv.w));
    }
}

template <typename Fn>
double bench_us(Fn&& fn, int warmup = 10, int iters = 100) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return (double) ms * 1000.0 / iters;
}

void check_err(const char* name, const std::vector<float>& ref, const std::vector<float>& got) {
    double e2 = 0, r2 = 0, emax = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = (double) got[i] - ref[i];
        e2 += d * d; r2 += (double) ref[i] * ref[i];
        emax = std::max(emax, std::fabs(d));
    }
    std::printf("  parity %-28s max_abs=%.3e  rel_rms=%.3e\n", name, emax, std::sqrt(e2 / std::max(r2, 1e-30)));
}

int main() {
    cudaSetDevice(0);
    cudaDeviceProp p{}; cudaGetDeviceProperties(&p, 0);
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n\n", p.name, p.major, p.minor, p.multiProcessorCount);

    std::mt19937 rng(42);
    auto fill_rand = [&](std::vector<float>& v, float sd) {
        std::normal_distribution<float> nd(0.0f, sd);
        for (float& x : v) x = nd(rng);
    };

    const int hc = 4, n_embd = 2560, hc_dim = 10240, mrank = 128;
    std::vector<float> h_x(8 * hc_dim), h_mp(8 * hc_dim), h_nw(hc_dim), h_g(hc_dim), h_dk(hc_dim), h_dk1(hc_dim);
    std::vector<float> h_ma(mrank * hc_dim), h_ma_eff(mrank * hc_dim), h_mb(hc_dim * mrank), h_mbt(mrank * hc_dim);
    fill_rand(h_x, 1.5f); fill_rand(h_mp, 1.5f);
    for (float& v : h_nw) v = 1.0f + 0.02f * std::normal_distribution<float>(0, 1)(rng);
    fill_rand(h_g, 0.0036f); fill_rand(h_dk, 0.0047f);
    for (int j = 0; j < hc_dim; ++j) h_dk1[j] = 1.0f + h_dk[j];
    fill_rand(h_ma, 0.011f); fill_rand(h_mb, 0.0048f);
    for (int r = 0; r < mrank; ++r)
        for (int j = 0; j < hc_dim; ++j) {
            h_ma_eff[r * hc_dim + j] = h_ma[r * hc_dim + j] * h_nw[j];
            h_mbt[r * hc_dim + j] = h_mb[j * mrank + r];
        }
    std::vector<uint16_t> h_ma16(mrank * hc_dim), h_mbt16(mrank * hc_dim);
    for (size_t i = 0; i < h_ma_eff.size(); ++i) {
        __half h = __float2half_rn(h_ma_eff[i] * kF16Scale);
        h_ma16[i] = *reinterpret_cast<uint16_t*>(&h);
    }
    for (size_t i = 0; i < h_mbt.size(); ++i) {
        __half h = __float2half_rn(h_mbt[i] * kF16Scale);
        h_mbt16[i] = *reinterpret_cast<uint16_t*>(&h);
    }

    float *d_x, *d_mp, *d_nw, *d_g, *d_dk, *d_dk1, *d_ma, *d_ma_eff, *d_mb, *d_mbt, *d_ns, *d_unit, *d_tmp, *d_out;
    uint16_t *d_ma16, *d_mbt16;
    cudaMalloc(&d_x, h_x.size()*4); cudaMalloc(&d_mp, h_mp.size()*4); cudaMalloc(&d_nw, hc_dim*4);
    cudaMalloc(&d_g, hc_dim*4); cudaMalloc(&d_dk, hc_dim*4); cudaMalloc(&d_dk1, hc_dim*4);
    cudaMalloc(&d_ma, h_ma.size()*4); cudaMalloc(&d_ma_eff, h_ma_eff.size()*4);
    cudaMalloc(&d_mb, h_mb.size()*4); cudaMalloc(&d_mbt, h_mbt.size()*4);
    cudaMalloc(&d_ma16, h_ma16.size()*2); cudaMalloc(&d_mbt16, h_mbt16.size()*2);
    cudaMalloc(&d_ns, 8*hc_dim*4); cudaMalloc(&d_unit, 8*hc_dim*4);
    cudaMalloc(&d_tmp, 8*mrank*4); cudaMalloc(&d_out, 8*hc_dim*4);

    cudaMemcpy(d_x, h_x.data(), h_x.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mp, h_mp.data(), h_mp.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, h_nw.data(), hc_dim*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, h_g.data(), hc_dim*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dk, h_dk.data(), hc_dim*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dk1, h_dk1.data(), hc_dim*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ma, h_ma.data(), h_ma.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ma_eff, h_ma_eff.data(), h_ma_eff.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mb, h_mb.data(), h_mb.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mbt, h_mbt.data(), h_mbt.size()*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ma16, h_ma16.data(), h_ma16.size()*2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mbt16, h_mbt16.data(), h_mbt16.size()*2, cudaMemcpyHostToDevice);

    std::printf("=== CrossPassMixer (1 layer: 10240 -> 128 -> 10240; x16 per decode window) ===\n");
    for (int nt : {1, 2, 4, 6, 7}) {
        // Compute reference output
        ref_grouped_rmsnorm<<<dim3(hc, nt), 256>>>(d_mp, d_nw, d_ns, nullptr, n_embd, hc, 1e-6f);
        ref_proj_a<<<dim3(mrank, nt), 256>>>(d_ns, hc_dim, d_ma, d_tmp, hc_dim, mrank);
        ref_mixer_combine<<<dim3((hc_dim+255)/256, nt), 256>>>(d_x, d_tmp, d_mb, d_g, d_dk, d_out, hc_dim, mrank);
        std::vector<float> ref_o(nt * hc_dim), got_o(nt * hc_dim);
        cudaMemcpy(ref_o.data(), d_out, ref_o.size()*4, cudaMemcpyDeviceToHost);

        double us_ref = bench_us([&] {
            ref_grouped_rmsnorm<<<dim3(hc, nt), 256>>>(d_mp, d_nw, d_ns, nullptr, n_embd, hc, 1e-6f);
            ref_proj_a<<<dim3(mrank, nt), 256>>>(d_ns, hc_dim, d_ma, d_tmp, hc_dim, mrank);
            ref_mixer_combine<<<dim3((hc_dim+255)/256, nt), 256>>>(d_x, d_tmp, d_mb, d_g, d_dk, d_out, hc_dim, mrank);
        });

        // Precompute unit norm once (cached across all 16 core steps!)
        grouped_unit_rmsnorm_f4_kernel<<<dim3(hc, nt), 256>>>(d_mp, d_unit, nullptr, n_embd, hc, 1e-6f);

        // SM60 FP32
        launch_proj_a_f32_mt(d_unit, hc_dim, d_ma_eff, d_tmp, hc_dim, mrank, nt, 0);
        launch_mixer_combine_f32_mt(d_x, d_tmp, d_mbt, d_g, d_dk1, d_out, hc_dim, mrank, nt, 0);
        cudaMemcpy(got_o.data(), d_out, got_o.size()*4, cudaMemcpyDeviceToHost);
        if (nt == 7) check_err("mixer sm60_fp32 (T=7)", ref_o, got_o);
        double us_f32 = bench_us([&] {
            launch_proj_a_f32_mt(d_unit, hc_dim, d_ma_eff, d_tmp, hc_dim, mrank, nt, 0);
            launch_mixer_combine_f32_mt(d_x, d_tmp, d_mbt, d_g, d_dk1, d_out, hc_dim, mrank, nt, 0);
        });

        // SM60 FP16 (half2, 2 cols/thread)
        launch_proj_a_f16_mt(d_unit, hc_dim, d_ma16, d_tmp, hc_dim, mrank, kF16InvScale, nt, 0);
        launch_mixer_combine_f16_mt(d_x, d_tmp, d_mbt16, d_g, d_dk1, d_out, hc_dim, mrank, kF16InvScale, nt, 0);
        cudaMemcpy(got_o.data(), d_out, got_o.size()*4, cudaMemcpyDeviceToHost);
        if (nt == 7) check_err("mixer sm60_fp16 (T=7)", ref_o, got_o);
        double us_f16 = bench_us([&] {
            launch_proj_a_f16_mt(d_unit, hc_dim, d_ma16, d_tmp, hc_dim, mrank, kF16InvScale, nt, 0);
            launch_mixer_combine_f16_mt(d_x, d_tmp, d_mbt16, d_g, d_dk1, d_out, hc_dim, mrank, kF16InvScale, nt, 0);
        });

        // SM60 FP16 v4 + breakdown + wsplit + rpb2 at T=7
        double us_f16_v4 = 0.0;
        if (nt == 7) {
            double pa_f32 = bench_us([&] { launch_proj_a_f32_mt(d_unit, hc_dim, d_ma_eff, d_tmp, hc_dim, mrank, 7, 0); });
            double mc_f32 = bench_us([&] { launch_mixer_combine_f32_mt(d_x, d_tmp, d_mbt, d_g, d_dk1, d_out, hc_dim, mrank, 7, 0); });
            double pa_f16 = bench_us([&] { launch_proj_a_f16_mt(d_unit, hc_dim, d_ma16, d_tmp, hc_dim, mrank, kF16InvScale, 7, 0); });
            double mc_f16 = bench_us([&] { launch_mixer_combine_f16_mt(d_x, d_tmp, d_mbt16, d_g, d_dk1, d_out, hc_dim, mrank, kF16InvScale, 7, 0); });
            double pa_r2_16 = bench_us([&] { proj_a_rpb_sk_kernel<7, 2, true><<<dim3(mrank/2, 1), 256>>>(d_unit, hc_dim, d_ma16, d_tmp, hc_dim, mrank, 1, kF16InvScale); });
            double pa_r4_16 = bench_us([&] { proj_a_rpb_sk_kernel<7, 4, true><<<dim3(mrank/4, 2), 128>>>(d_unit, hc_dim, d_ma16, d_ns, hc_dim, mrank, 2, kF16InvScale); });
            double mc_w2 = bench_us([&] { mixer_combine_f16_wsplit_kernel<7, 2><<<(hc_dim/2 + 31)/32, 64>>>(d_x, d_tmp, d_mbt16, d_g, d_dk1, d_out, hc_dim, mrank, kF16InvScale); });
            double mc_w4 = bench_us([&] { mixer_combine_f16_wsplit_kernel<7, 4><<<(hc_dim/2 + 31)/32, 128>>>(d_x, d_tmp, d_mbt16, d_g, d_dk1, d_out, hc_dim, mrank, kF16InvScale); });
            // Verify wsplit4 parity
            launch_proj_a_f16_mt(d_unit, hc_dim, d_ma16, d_tmp, hc_dim, mrank, kF16InvScale, 7, 0);
            mixer_combine_f16_wsplit_kernel<7, 4><<<(hc_dim/2 + 31)/32, 128>>>(d_x, d_tmp, d_mbt16, d_g, d_dk1, d_out, hc_dim, mrank, kF16InvScale);
            cudaMemcpy(got_o.data(), d_out, got_o.size()*4, cudaMemcpyDeviceToHost);
            check_err("mixer wsplit4_f16 (T=7)", ref_o, got_o);
            std::printf("  T=7 breakdown: pa_f32=%.1f mc_f32=%.1f | pa_f16=%.1f pa_r2_16=%.1f pa_r4sk2_16=%.1f | mc_f16=%.1f mc_w2=%.1f mc_w4=%.1f\n",
                        pa_f32, mc_f32, pa_f16, pa_r2_16, pa_r4_16, mc_f16, mc_w2, mc_w4);
            us_f16_v4 = pa_r2_16 + mc_w4;
        }
        std::printf("  T=%d: ref=%7.1f us (x16=%5.2f ms) | sm60_f32=%6.1f us (x16=%4.2f ms, %.1fx) | sm60_f16=%6.1f us (x16=%4.2f ms, %.1fx)",
                    nt, us_ref, us_ref*16/1000.0, us_f32, us_f32*16/1000.0, us_ref/us_f32, us_f16, us_f16*16/1000.0, us_ref/us_f16);
        if (nt == 7) std::printf(" | r2+w4=%6.1f us (%.1fx)", us_f16_v4, us_ref/us_f16_v4);
        std::printf("\n");
    }

    // ---- Test GDN LoRA suite (QKV 2560->10240, Z 2560->6144, A 2560->48, B 2560->48, all rank 16) ----
    std::printf("\n=== GDN Input LoRAs (QKV+Z+A+B, 2560 -> 10240+6144+48+48, rank 16; x18 GDN layers) ===\n");
    const int r16 = 16;
    const int outs[4] = {10240, 6144, 48, 48};
    std::vector<float> h_in(8 * 2560); fill_rand(h_in, 1.5f);
    std::vector<float> h_a_cat(64 * 2560); fill_rand(h_a_cat, 0.013f);
    std::vector<uint16_t> h_a_cat16(64 * 2560);
    for (size_t i = 0; i < h_a_cat.size(); ++i) { __half h = __float2half_rn(h_a_cat[i] * kF16Scale); h_a_cat16[i] = *reinterpret_cast<uint16_t*>(&h); }
    float *d_in, *d_a_cat, *d_b[4], *d_bt[4], *d_y[4], *d_yref[4];
    uint16_t *d_a_cat16, *d_bt16[4];
    cudaMalloc(&d_in, h_in.size()*4); cudaMemcpy(d_in, h_in.data(), h_in.size()*4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_a_cat, h_a_cat.size()*4); cudaMemcpy(d_a_cat, h_a_cat.data(), h_a_cat.size()*4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_a_cat16, h_a_cat16.size()*2); cudaMemcpy(d_a_cat16, h_a_cat16.data(), h_a_cat16.size()*2, cudaMemcpyHostToDevice);
    for (int i = 0; i < 4; ++i) {
        std::vector<float> hb(outs[i]*r16), hbt(r16*outs[i]); fill_rand(hb, 0.0022f);
        for (int o = 0; o < outs[i]; ++o) for (int r = 0; r < r16; ++r) hbt[r*outs[i]+o] = hb[o*r16+r];
        std::vector<uint16_t> hbt16(r16*outs[i]);
        for (size_t j = 0; j < hbt.size(); ++j) { __half h = __float2half_rn(hbt[j] * kF16Scale); hbt16[j] = *reinterpret_cast<uint16_t*>(&h); }
        cudaMalloc(&d_b[i], hb.size()*4); cudaMemcpy(d_b[i], hb.data(), hb.size()*4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_bt[i], hbt.size()*4); cudaMemcpy(d_bt[i], hbt.data(), hbt.size()*4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_bt16[i], hbt16.size()*2); cudaMemcpy(d_bt16[i], hbt16.data(), hbt16.size()*2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_y[i], 8*outs[i]*4); cudaMalloc(&d_yref[i], 8*outs[i]*4);
    }

    for (int nt : {1, 2, 4, 6, 7}) {
        double us_ref = bench_us([&] {
            for (int i = 0; i < 4; ++i) {
                ref_proj_a<<<dim3(r16, nt), 256>>>(d_in, 2560, d_a_cat + i*r16*2560, d_tmp, 2560, r16);
                ref_proj_b_add<<<dim3((outs[i]+255)/256, nt), 256>>>(d_tmp, d_b[i], d_yref[i], outs[i], outs[i], r16);
            }
        });
        double us_f32 = bench_us([&] {
            launch_proj_a_f32_mt(d_in, 2560, d_a_cat, d_tmp, 2560, 64, nt, 0);
            for (int i = 0; i < 4; ++i)
                launch_proj_b_add_f32_mt(d_tmp, 64, i*r16, d_bt[i], d_y[i], outs[i], outs[i], r16, nt, 0);
        });
        double us_f16 = bench_us([&] {
            launch_proj_a_f16_mt(d_in, 2560, d_a_cat16, d_tmp, 2560, 64, kF16InvScale, nt, 0);
            for (int i = 0; i < 4; ++i)
                launch_proj_b_add_f16_mt(d_tmp, 64, i*r16, d_bt16[i], d_y[i], outs[i], outs[i], r16, kF16InvScale, nt, 0);
        });
        if (nt == 7) {
            cudaMemset(d_yref[0], 0, nt*outs[0]*4); cudaMemset(d_y[0], 0, nt*outs[0]*4);
            ref_proj_a<<<dim3(r16, nt), 256>>>(d_in, 2560, d_a_cat, d_tmp, 2560, r16);
            ref_proj_b_add<<<dim3((outs[0]+255)/256, nt), 256>>>(d_tmp, d_b[0], d_yref[0], outs[0], outs[0], r16);
            launch_proj_a_f16_mt(d_in, 2560, d_a_cat16, d_tmp, 2560, 64, kF16InvScale, nt, 0);
            launch_proj_b_add_f16_mt(d_tmp, 64, 0, d_bt16[0], d_y[0], outs[0], outs[0], r16, kF16InvScale, nt, 0);
            std::vector<float> r0(nt*outs[0]), g0(nt*outs[0]);
            cudaMemcpy(r0.data(), d_yref[0], r0.size()*4, cudaMemcpyDeviceToHost);
            cudaMemcpy(g0.data(), d_y[0], g0.size()*4, cudaMemcpyDeviceToHost);
            check_err("lora_qkv sm60_fp16 (T=7)", r0, g0);
        }
        std::printf("  T=%d: ref=%6.1f us (x18=%4.2f ms) | sm60_f32=%5.1f us (x18=%4.2f ms, %.1fx) | sm60_f16=%5.1f us (x18=%4.2f ms, %.1fx)\n",
                    nt, us_ref, us_ref*18/1000.0, us_f32, us_f32*18/1000.0, us_ref/us_f32, us_f16, us_f16*18/1000.0, us_ref/us_f16);
    }

    // ---- Standalone rank=16 LoRA (e.g. kGdnOut / kQsaO: 6144 -> 16 -> 2560, x24 layers) ----
    std::printf("\n=== Standalone rank=16 LoRA (6144 -> 16 -> 2560; x24 layers) ===\n");
    {
        float *d_x6, *d_a6, *d_b6, *d_bt6, *d_y6, *d_tp;
        uint16_t *d_a6_16, *d_bt6_16;
        cudaMalloc(&d_x6, 8*6144*4); cudaMalloc(&d_a6, 16*6144*4); cudaMalloc(&d_a6_16, 16*6144*2);
        cudaMalloc(&d_b6, 2560*16*4); cudaMalloc(&d_bt6, 16*2560*4); cudaMalloc(&d_bt6_16, 16*2560*2);
        cudaMalloc(&d_y6, 8*2560*4); cudaMalloc(&d_tp, 4*8*16*4);
        double u_ref = bench_us([&] {
            ref_proj_a<<<dim3(16, 7), 256>>>(d_x6, 6144, d_a6, d_tmp, 6144, 16);
            ref_proj_b_add<<<dim3((2560+255)/256, 7), 256>>>(d_tmp, d_b6, d_y6, 2560, 2560, 16);
        });
        double u_sk1 = bench_us([&] {
            launch_proj_a_f16_mt(d_x6, 6144, d_a6_16, d_tmp, 6144, 16, kF16InvScale, 7, 0);
            launch_proj_b_add_f16_mt(d_tmp, 16, 0, d_bt6_16, d_y6, 2560, 2560, 16, kF16InvScale, 7, 0);
        });
        double u_sk4 = bench_us([&] {
            proj_a_rpb_sk_kernel<7, 1, true><<<dim3(16, 4), 128>>>(d_x6, 6144, d_a6_16, d_tp, 6144, 16, 4, kF16InvScale);
            proj_b_add_f16_sk_kernel<7, 4><<<(2560/2+63)/64, 64>>>(d_tp, 16, 0, d_bt6_16, d_y6, 2560, 2560, 16, kF16InvScale);
        });
        double u_r2sk4 = bench_us([&] {
            proj_a_rpb_sk_kernel<7, 2, true><<<dim3(8, 4), 128>>>(d_x6, 6144, d_a6_16, d_tp, 6144, 16, 4, kF16InvScale);
            proj_b_add_f16_sk_kernel<7, 4><<<(2560/2+63)/64, 64>>>(d_tp, 16, 0, d_bt6_16, d_y6, 2560, 2560, 16, kF16InvScale);
        });
        std::printf("  T=7: ref=%.1f us (x24=%.2f ms) | sk1=%.1f us | r1sk4=%.1f us (%.1fx) | r2sk4=%.1f us (%.1fx)\n",
                    u_ref, u_ref*24/1000.0, u_sk1, u_sk4, u_ref/u_sk4, u_r2sk4, u_ref/u_r2sk4);
    }

    // ---- Test Prefill cuBLAS GEMMs: Sgemm vs GemmEx(F16, C32F) vs Hgemm (T=256 chunk) ----
    std::printf("\n=== Prefill CrossPassMixer GEMM (T=256, 10240 -> 128 -> 10240; x16 layers per 256-tok chunk) ===\n");
    cublasHandle_t blas; cublasCreate(&blas);
    const int PT = 256;
    float *d_px, *d_ptmp, *d_pout_ref, *d_pout_ex, *d_pout_h;
    __half *d_px16, *d_ptmp16, *d_pout16;
    cudaMalloc(&d_px, PT*hc_dim*4); cudaMalloc(&d_ptmp, PT*mrank*4);
    cudaMalloc(&d_pout_ref, PT*hc_dim*4); cudaMalloc(&d_pout_ex, PT*hc_dim*4); cudaMalloc(&d_pout_h, PT*hc_dim*4);
    cudaMalloc(&d_px16, PT*hc_dim*2); cudaMalloc(&d_ptmp16, PT*mrank*2); cudaMalloc(&d_pout16, PT*hc_dim*2);
    std::vector<float> h_px(PT*hc_dim); fill_rand(h_px, 1.0f);
    cudaMemcpy(d_px, h_px.data(), h_px.size()*4, cudaMemcpyHostToDevice);
    f32_to_f16_rows_f4_kernel<<<(PT*(hc_dim/4)+255)/256, 256>>>(d_px, hc_dim, d_px16, hc_dim, PT);

    const float one = 1.0f, zero = 0.0f, invs = kF16InvScale;
    const __half h_zero = __float2half(0.0f), h_invs = __float2half(kF16InvScale);
    double us_sg = bench_us([&] {
        cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, mrank, PT, hc_dim, &one, d_ma_eff, hc_dim, d_px, hc_dim, &zero, d_ptmp, mrank);
        cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, hc_dim, PT, mrank, &one, d_mbt, hc_dim, d_ptmp, mrank, &zero, d_pout_ref, hc_dim);
    }, 5, 40);
    // GemmEx assuming d_px16 is already cached (unit_f16 computed once in workspace_entry) and tmp directly F16!
    double us_ex = bench_us([&] {
        cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, mrank, PT, hc_dim, &invs, d_ma16, CUDA_R_16F, hc_dim, d_px16, CUDA_R_16F, hc_dim, &zero, d_ptmp16, CUDA_R_16F, mrank, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, hc_dim, PT, mrank, &invs, d_mbt16, CUDA_R_16F, hc_dim, d_ptmp16, CUDA_R_16F, mrank, &zero, d_pout_ex, CUDA_R_32F, hc_dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }, 5, 40);
    double us_hg = bench_us([&] {
        cublasHgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, mrank, PT, hc_dim, &h_invs, reinterpret_cast<const __half*>(d_ma16), hc_dim, d_px16, hc_dim, &h_zero, d_ptmp16, mrank);
        cublasHgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, hc_dim, PT, mrank, &h_invs, reinterpret_cast<const __half*>(d_mbt16), hc_dim, d_ptmp16, mrank, &h_zero, d_pout16, hc_dim);
    }, 5, 40);
    // Check GemmEx parity vs Sgemm
    std::vector<float> pr(PT*hc_dim), pe(PT*hc_dim), ph(PT*hc_dim);
    std::vector<uint16_t> ph16(PT*hc_dim);
    cudaMemcpy(pr.data(), d_pout_ref, pr.size()*4, cudaMemcpyDeviceToHost);
    cudaMemcpy(pe.data(), d_pout_ex, pe.size()*4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ph16.data(), d_pout16, ph16.size()*2, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < ph.size(); ++i) ph[i] = __half2float(*reinterpret_cast<__half*>(&ph16[i]));
    check_err("prefill GemmEx(F16,C32F)", pr, pe);
    check_err("prefill cublasHgemm(F16)", pr, ph);
    std::printf("  T=256: Sgemm=%6.1f us | GemmEx(F16,C32F)=%6.1f us (%.2fx) | Hgemm(HFMA2)=%6.1f us (%.2fx)\n",
                us_sg, us_ex, us_sg/us_ex, us_hg, us_sg/us_hg);

    cublasDestroy(blas);
    return 0;
}
