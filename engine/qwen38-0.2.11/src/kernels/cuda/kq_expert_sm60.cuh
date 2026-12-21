// src/kernels/cuda/kq_expert_sm60.cuh - Pascal GP100 (sm_60) routed expert gate/up (Q5_K, Q6_K, Q4_K)
// and down (Q8_0) kernels using full-rate 16-bit XMAD (mad.wide.s16) and zero-bank-conflict XOR-swizzled
// s16x2 shared-memory staging.  Opt-in with STRATA_KQ_EXPERT_SM60=1.
//
// Targets Unsloth UD-Q5_K_XL (47x Q5_K/Q8_0 + 1x Q6_K/Q8_0) and UD-Q4_K_XL on Tesla P100:
// - Gate/up: fused gate + up + SwiGLU + q8_1 quantize in one launch (em0 == 8 contract).
//   * Zero-padding XOR-swizzled s16x2 activation staging + fp16 scales + exact int16 activation sums:
//     for Q5_K/Q4_K at n_embd=2560, NCM=4 fits in 21,760 B -> 3 blocks/SM (768 threads/SM) on GP100 64 KB SM!
//   * 16B vectorized LDG.128 weight loads for Q5_K/Q4_K, branchless funnel-shift loads for Q6_K.
//   * Reuses decoded weights across up to NCM entries sharing an expert in a verify window.
// - Down (Q8_0): padded s16x2 staging (6.7 KB -> 6-8 blocks/SM) + DTPR=4 (5 blocks/lane for n_ff=640) + XMAD.
// - Integer dot products and min/offset sums match the stock CUDA reference bit-for-bit; only FP32 block
//   accumulation order differs (< 1e-6 rel L2).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace kqexp60 {

constexpr int THREADS = 256;
constexpr int RH = 32;          // 32 gate + 32 up rows per block (= 1 block_q8_1 output per entry)
constexpr int TPR = 8;          // 8 lanes per row -> 32 row-groups per block (matches RH = 32!)
constexpr int DTPR = 4;         // 4 lanes per row for Q8_0 down (n_ff=640 -> 20 blocks -> 5 blocks/lane)
constexpr int DRB = 128;        // 128 output rows per down CTA (2 passes of 64 rows, zero reg spill at 4 blks/SM)
constexpr int D_U32_STRIDE = 80; // 32 int16 (64 B) + 16 B pad -> 20 banks -> 0 bank conflicts on uint4 LDS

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
        "}"
        : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ int xmad4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint4 xv, int c) {
    c = xmad2(w0, xv.x, c);
    c = xmad2(w1, xv.y, c);
    c = xmad2(w2, xv.z, c);
    c = xmad2(w3, xv.w, c);
    return c;
}

__device__ __forceinline__ uint32_t s8_even_to_s16x2(uint32_t v) { return prmt(v, 0u, 0xA280u); }
__device__ __forceinline__ uint32_t s8_odd_to_s16x2(uint32_t v)  { return prmt(v, 0u, 0xB391u); }

__device__ __forceinline__ void load32_a16(const uint8_t* p, uint32_t (&w)[8]) {
    const uint4 a = __ldg(reinterpret_cast<const uint4*>(p));
    const uint4 b = __ldg(reinterpret_cast<const uint4*>(p + 16));
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
    w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
}

__device__ __forceinline__ void load32_q6(const uint8_t* p, uint32_t (&w)[8]) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    const uint32_t sh = (uint32_t(a) & 2u) * 8u;
    uint32_t prev = __ldg(q);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t next = __ldg(q + i + 1);
        w[i] = __funnelshift_r(prev, next, sh);
        prev = next;
    }
}

__device__ __forceinline__ uint32_t byte_of(const uint32_t (&w)[3], int i) {
    return (w[i >> 2] >> (8 * (i & 3))) & 0xFFu;
}
__device__ __forceinline__ void scale_min(const uint32_t (&q)[3], int j, int& d, int& m) {
    if (j < 4) {
        d = int(byte_of(q, j) & 63u);
        m = int(byte_of(q, j + 4) & 63u);
    } else {
        d = int((byte_of(q, j + 4) & 0xFu) | ((byte_of(q, j - 4) >> 6) << 4));
        m = int((byte_of(q, j + 4) >> 4) | ((byte_of(q, j) >> 6) << 4));
    }
}

// XOR-swizzled uint4 slot index for activation block lb32 (0..nb32-1) and chunk i (0..3):
// - TG == 12 / 13 (Q4_K / Q5_K): within each 2-block (128 B = 8 uint4) quarter lu = lb32>>1, XOR by (lu & 7) ->
//   lanes 0..7 reading lu = li + 8*k hit all 8 disjoint 4-bank groups -> 0 bank conflicts, 0 padding bytes!
// - TG == 14 (Q6_K): within each 4-block (256 B = 16 uint4) half-superblock h = lb32>>2, XOR by (h & 7) ->
//   lanes 0..7 reading lb32 = {0,1,4,5,8,9,12,13} (+2) hit all 8 disjoint 4-bank groups -> 0 bank conflicts!
template<int TG>
__device__ __forceinline__ int swz_u4_idx(int lb32, int i) {
    if constexpr (TG == 14) {
        const int grp4 = lb32 >> 2;
        return grp4 * 16 + (((lb32 & 3) * 4 + i) ^ (grp4 & 7));
    } else {
        const int lu = lb32 >> 1;
        return lu * 8 + (((lb32 & 1) * 4 + i) ^ (lu & 7));
    }
}

inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_KQ_EXPERT_SM60");
        const bool yes = e && e[0] == '1' && e[1] == '\0';
        if (yes) std::fprintf(stderr, "strata kq expert sm60: Q5_K/Q6_K/Q4_K gate+up & Q8_0 down on Pascal XMAD kernels (STRATA_KQ_EXPERT_SM60=1)\n");
        return yes;
    }();
    return v;
}

template<int TG> struct GuCfg;
template<> struct GuCfg<12> { static constexpr int BYTES = 144, NCM = 4, MIN_BLKS = 3; }; // Q4_K: 21,760 B -> 3 blks/SM
template<> struct GuCfg<13> { static constexpr int BYTES = 176, NCM = 4, MIN_BLKS = 3; }; // Q5_K: 21,760 B -> 3 blks/SM
template<> struct GuCfg<14> { static constexpr int BYTES = 210, NCM = 3, MIN_BLKS = 3; }; // Q6_K: 16,800 B -> 3 blks/SM

inline bool takes_gu(const NativeExpertLayout& L) {
    if (L.had_block > 0 || L.tail_off != 0 || L.n_embd % 256 != 0 || L.n_embd > 4096 || L.n_ff % RH != 0) return false;
    if (L.gu_type == 13 || L.gu_type == 12) return L.up_off % 16 == 0 && L.gu_row % 16 == 0;
    if (L.gu_type == 14) return L.up_off % 2 == 0 && L.gu_row % 2 == 0;
    return false;
}

inline bool takes_down(const NativeExpertLayout& L) {
    return L.d_type == 8 && L.had_block <= 0 && L.tail_off == 0 && L.n_ff % 32 == 0 && L.n_ff <= 4096 &&
           L.d_row % 2 == 0 && L.down_off % 2 == 0;
}

inline bool use_gu(const NativeExpertLayout& L) { return on() && takes_gu(L); }
inline bool use_down(const NativeExpertLayout& L) { return on() && takes_down(L); }

inline std::size_t gu_smem_bytes(int64_t n_embd, int gu_type) {
    const std::size_t nb32 = (std::size_t) (n_embd / 32);
    const std::size_t ncm = (gu_type == 14) ? 3u : 4u;
    const std::size_t act_b = ncm * nb32 * 64u;                  // 32 int16 = 64 B per q8_1 block (0 padding)
    const std::size_t sd_b  = ncm * nb32 * sizeof(__half);       // lossless fp16 scales from block_q8_1::ds.x
    const std::size_t ss_b  = ncm * (gu_type == 14 ? 2u * nb32 : nb32) * sizeof(int16_t);
    const std::size_t tot   = act_b + sd_b + ss_b;
    // Ensure buffer is also large enough to hold res[ncm][2*RH] after dot passes complete
    const std::size_t min_res = ncm * (2u * RH) * sizeof(float);
    return tot > min_res ? tot : min_res;
}

inline std::size_t down_smem_bytes(int64_t n_ff) {
    const std::size_t hb = (std::size_t) (n_ff / 32);
    return 4u * (hb * D_U32_STRIDE + hb * sizeof(float));
}

// Single-row multi-entry dot helper (avoids nested generic lambdas in __global__ templates for cudafe++).
template<int TG, int NC, int NCM>
__device__ __forceinline__ void eval_gu_row(const uint8_t* row, const uint4* sx_u4, const __half* sd_h,
                                            const int16_t* ss16, int nb32, int nu, std::size_t col_u4,
                                            int ss_stride, int li, float (&out_acc)[NCM]) {
    constexpr int BYTES = GuCfg<TG>::BYTES;
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;

    for (int lu = li; lu < nu; lu += TPR) {
        const int lb = lu >> 2, q = lu & 3;
        const uint8_t* blk = row + std::size_t(lb) * BYTES;
        if constexpr (TG == 14) {   // Q6_K
            const int h = q >> 1, p = q & 1;
            uint32_t ql[8], qh[8];
            load32_q6(blk + 64 * h + 32 * p, ql);
            load32_q6(blk + 128 + 32 * h, qh);
            const int lb32a = 8 * lb + 4 * h + p, lb32b = lb32a + 2;
            const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * h + 2 * p);
            const float dsa0 = d * float(__ldg(sc)),     dsa1 = d * float(__ldg(sc + 1));
            const float dsb0 = d * float(__ldg(sc + 4)), dsb1 = d * float(__ldg(sc + 5));
            const int sh_a = 2 * p, sh_b = 2 * p + 4;
            int s0[NC], s1[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) { s0[j] = 0; s1[j] = 0; }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t l0 = ql[2 * i],     h0 = qh[2 * i];
                const uint32_t l1 = ql[2 * i + 1], h1 = qh[2 * i + 1];
                const uint32_t w0 = (l0 & 0x000F000Fu)        | (((h0 >> sh_a)       & 0x00030003u) << 4);
                const uint32_t w1 = ((l0 >> 8) & 0x000F000Fu) | (((h0 >> (sh_a + 8)) & 0x00030003u) << 4);
                const uint32_t w2 = (l1 & 0x000F000Fu)        | (((h1 >> sh_a)       & 0x00030003u) << 4);
                const uint32_t w3 = ((l1 >> 8) & 0x000F000Fu) | (((h1 >> (sh_a + 8)) & 0x00030003u) << 4);
                const int slot = swz_u4_idx<14>(lb32a, i);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const uint4 xv = sx_u4[std::size_t(j) * col_u4 + slot];
                    if (i < 2) s0[j] = xmad4(w0, w1, w2, w3, xv, s0[j]);
                    else       s1[j] = xmad4(w0, w1, w2, w3, xv, s1[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int16_t* sj = ss16 + j * ss_stride + 2 * lb32a;
                const float va = fmaf(dsa0, float(s0[j] - 32 * int(sj[0])), dsa1 * float(s1[j] - 32 * int(sj[1])));
                acc[j] = fmaf(__half2float(sd_h[j * nb32 + lb32a]), va, acc[j]);
                s0[j] = 0; s1[j] = 0;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t l0 = ql[2 * i],     h0 = qh[2 * i];
                const uint32_t l1 = ql[2 * i + 1], h1 = qh[2 * i + 1];
                const uint32_t w0 = ((l0 >> 4) & 0x000F000Fu)  | (((h0 >> sh_b)       & 0x00030003u) << 4);
                const uint32_t w1 = ((l0 >> 12) & 0x000F000Fu) | (((h0 >> (sh_b + 8)) & 0x00030003u) << 4);
                const uint32_t w2 = ((l1 >> 4) & 0x000F000Fu)  | (((h1 >> sh_b)       & 0x00030003u) << 4);
                const uint32_t w3 = ((l1 >> 12) & 0x000F000Fu) | (((h1 >> (sh_b + 8)) & 0x00030003u) << 4);
                const int slot = swz_u4_idx<14>(lb32b, i);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const uint4 xv = sx_u4[std::size_t(j) * col_u4 + slot];
                    if (i < 2) s0[j] = xmad4(w0, w1, w2, w3, xv, s0[j]);
                    else       s1[j] = xmad4(w0, w1, w2, w3, xv, s1[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int16_t* sj = ss16 + j * ss_stride + 2 * lb32b;
                const float vb = fmaf(dsb0, float(s0[j] - 32 * int(sj[0])), dsb1 * float(s1[j] - 32 * int(sj[1])));
                acc[j] = fmaf(__half2float(sd_h[j * nb32 + lb32b]), vb, acc[j]);
            }
        } else {   // Q5_K (13) or Q4_K (12)
            const int4 hd = __ldg(reinterpret_cast<const int4*>(blk));
            uint32_t qs[8];
            load32_a16(blk + (TG == 13 ? 48 : 16) + 32 * q, qs);
            uint32_t qh[8];
            if constexpr (TG == 13) load32_a16(blk + 16, qh);
            const int lb32a = 8 * lb + 2 * q, lb32b = lb32a + 1;
            const int sh_a = 2 * q, sh_b = 2 * q + 1;
            const uint32_t sc3[3] = {uint32_t(hd.y), uint32_t(hd.z), uint32_t(hd.w)};
            int sca, ma, scb, mb;
            scale_min(sc3, 2 * q, sca, ma);
            scale_min(sc3, 2 * q + 1, scb, mb);
            const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hd.x));
            const float da = dm.x * float(sca), mma = dm.y * float(ma);
            const float db = dm.x * float(scb), mmb = dm.y * float(mb);

            int sa[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) sa[j] = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t w0, w1, w2, w3;
                if constexpr (TG == 13) {
                    w0 = (qs[2 * i] & 0x000F000Fu)        | (((qh[2 * i] >> sh_a)       & 0x00010001u) << 4);
                    w1 = ((qs[2 * i] >> 8) & 0x000F000Fu) | (((qh[2 * i] >> (sh_a + 8)) & 0x00010001u) << 4);
                    w2 = (qs[2 * i + 1] & 0x000F000Fu)        | (((qh[2 * i + 1] >> sh_a)       & 0x00010001u) << 4);
                    w3 = ((qs[2 * i + 1] >> 8) & 0x000F000Fu) | (((qh[2 * i + 1] >> (sh_a + 8)) & 0x00010001u) << 4);
                } else {
                    w0 = qs[2 * i] & 0x000F000Fu;
                    w1 = (qs[2 * i] >> 8) & 0x000F000Fu;
                    w2 = qs[2 * i + 1] & 0x000F000Fu;
                    w3 = (qs[2 * i + 1] >> 8) & 0x000F000Fu;
                }
                const int slot = swz_u4_idx<TG>(lb32a, i);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const uint4 xv = sx_u4[std::size_t(j) * col_u4 + slot];
                    sa[j] = xmad4(w0, w1, w2, w3, xv, sa[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float va = fmaf(da, float(sa[j]), -mma * float(ss16[j * ss_stride + lb32a]));
                acc[j] = fmaf(__half2float(sd_h[j * nb32 + lb32a]), va, acc[j]);
                sa[j] = 0;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t w0, w1, w2, w3;
                if constexpr (TG == 13) {
                    w0 = ((qs[2 * i] >> 4) & 0x000F000Fu)  | (((qh[2 * i] >> sh_b)       & 0x00010001u) << 4);
                    w1 = ((qs[2 * i] >> 12) & 0x000F000Fu) | (((qh[2 * i] >> (sh_b + 8)) & 0x00010001u) << 4);
                    w2 = ((qs[2 * i + 1] >> 4) & 0x000F000Fu)  | (((qh[2 * i + 1] >> sh_b)       & 0x00010001u) << 4);
                    w3 = ((qs[2 * i + 1] >> 12) & 0x000F000Fu) | (((qh[2 * i + 1] >> (sh_b + 8)) & 0x00010001u) << 4);
                } else {
                    w0 = (qs[2 * i] >> 4) & 0x000F000Fu;
                    w1 = (qs[2 * i] >> 12) & 0x000F000Fu;
                    w2 = (qs[2 * i + 1] >> 4) & 0x000F000Fu;
                    w3 = (qs[2 * i + 1] >> 12) & 0x000F000Fu;
                }
                const int slot = swz_u4_idx<TG>(lb32b, i);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const uint4 xv = sx_u4[std::size_t(j) * col_u4 + slot];
                    sa[j] = xmad4(w0, w1, w2, w3, xv, sa[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float vb = fmaf(db, float(sa[j]), -mmb * float(ss16[j * ss_stride + lb32b]));
                acc[j] = fmaf(__half2float(sd_h[j * nb32 + lb32b]), vb, acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
        out_acc[j] = v;
    }
}

// Fused gate + up + SwiGLU + q8_1 kernel for Q5_K (13), Q6_K (14), Q4_K (12).
// Each CTA owns RH=32 rows (one q8_1 block of SwiGLU output) for one expert group g = blockIdx.y.
template<int TG, bool FUSED>
__global__ void __launch_bounds__(THREADS, GuCfg<TG>::MIN_BLKS)
gu_kernel_xmad(const unsigned long long* __restrict__ grp_ptr,
               const int32_t* __restrict__ grp_start,
               const int32_t* __restrict__ n_groups,
               const int32_t* __restrict__ ent_tok,
               const block_q8_1* __restrict__ xq, NativeExpertLayout L,
               block_q8_1* __restrict__ hq, float* __restrict__ gate,
               float* __restrict__ up) {
    constexpr int NCM = GuCfg<TG>::NCM;
    extern __shared__ uint4 kqe_smem[];

    const int g = int(blockIdx.y);
    if (g >= *n_groups) return;

    const int tid = int(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int li = tid & (TPR - 1), rl = tid / TPR;   // rl in 0..31 (= RH), li in 0..7 (= TPR)
    const int n_embd = int(L.n_embd), nb32 = n_embd / 32, nu = n_embd / 64;
    const int hb = int(L.n_ff / 32);
    const int r0 = int(blockIdx.x) * RH;

    uint4* sx_u4 = kqe_smem;
    const std::size_t col_u4 = std::size_t(nb32) * 4u;
    __half* sd_h = reinterpret_cast<__half*>(sx_u4 + std::size_t(NCM) * col_u4);
    int16_t* ss16 = reinterpret_cast<int16_t*>(sd_h + std::size_t(NCM) * nb32);
    const int ss_stride = (TG == 14) ? (2 * nb32) : nb32;

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint8_t* row_gate = blob + std::size_t(r0 + rl) * L.gu_row;
    const uint8_t* row_up   = blob + L.up_off + std::size_t(r0 + rl) * L.gu_row;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];

    for (int c0 = e0; c0 < e1; c0 += NCM) {
        const int cn = min(NCM, e1 - c0);
        __syncthreads();
        // Stage cn entries' activations as XOR-swizzled s16x2 + fp16 scales + exact int16 sums
        for (int idx = tid; idx < cn * nb32; idx += THREADS) {
            const int j = idx / nb32, lb32 = idx % nb32;
            const block_q8_1* xb = xq + std::size_t(ent_tok[c0 + j]) * nb32 + lb32;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
            uint4* dst_col = sx_u4 + std::size_t(j) * col_u4;
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v0 = src[2 * i], v1 = src[2 * i + 1];
                const uint32_t e0s = s8_even_to_s16x2(v0), o0s = s8_odd_to_s16x2(v0);
                const uint32_t e1s = s8_even_to_s16x2(v1), o1s = s8_odd_to_s16x2(v1);
                dst_col[swz_u4_idx<TG>(lb32, i)] = make_uint4(e0s, o0s, e1s, o1s);
                const int s8 = xmad2(0x00010001u, e0s, xmad2(0x00010001u, o0s,
                               xmad2(0x00010001u, e1s, xmad2(0x00010001u, o1s, 0))));
                if (i < 2) s0 += s8; else s1 += s8;
            }
            sd_h[j * nb32 + lb32] = __low2half(xb->ds);
            if constexpr (TG == 14) {
                ss16[j * ss_stride + 2 * lb32]     = int16_t(s0);
                ss16[j * ss_stride + 2 * lb32 + 1] = int16_t(s1);
            } else {
                ss16[j * ss_stride + lb32] = int16_t(s0 + s1);
            }
        }
        __syncthreads();

        float g_res[NCM], u_res[NCM];
        switch (cn) {
            case 1:
                eval_gu_row<TG, 1, NCM>(row_gate, sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, g_res);
                eval_gu_row<TG, 1, NCM>(row_up,   sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, u_res);
                break;
            case 2:
                eval_gu_row<TG, 2, NCM>(row_gate, sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, g_res);
                eval_gu_row<TG, 2, NCM>(row_up,   sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, u_res);
                break;
            case 3:
                eval_gu_row<TG, 3, NCM>(row_gate, sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, g_res);
                eval_gu_row<TG, 3, NCM>(row_up,   sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, u_res);
                break;
            default:
                if constexpr (NCM >= 4) {
                    eval_gu_row<TG, 4, NCM>(row_gate, sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, g_res);
                    eval_gu_row<TG, 4, NCM>(row_up,   sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, u_res);
                }
                break;
        }

        // All dot reads of kqe_smem are done: reuse kqe_smem for res[cn][2*RH] (saves 1 KB smem -> 3 blocks/SM!)
        __syncthreads();
        float* res = reinterpret_cast<float*>(kqe_smem);
        if (li == 0) {
            for (int j = 0; j < cn; ++j) {
                res[j * (2 * RH) + rl]      = g_res[j];
                res[j * (2 * RH) + RH + rl] = u_res[j];
            }
        }
        __syncthreads();
        if (warp < cn) {
            const float gg = res[warp * (2 * RH) + lane];
            const float uu = res[warp * (2 * RH) + RH + lane];
            if constexpr (FUSED) {
                const float xi = (gg / (1.0f + __expf(-gg))) * uu;
                float amax = fabsf(xi), sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                }
                const float dq = q8_1_finite(amax / 127.0f);
                const int8_t q = q8_1_quant(xi, dq, amax);
                block_q8_1* y = hq + std::size_t(c0 + warp) * hb + blockIdx.x;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(dq, sum);
            } else {
                gate[std::size_t(c0 + warp) * L.n_ff + r0 + lane] = gg;
                up[std::size_t(c0 + warp) * L.n_ff + r0 + lane]   = uu;
            }
        }
    }
}

template<bool FUSED>
inline void launch_gu(const NativeExpertLayout& L, long long cap_groups, cudaStream_t s,
                      const unsigned long long* grp_ptr, const int32_t* grp_start,
                      const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* xq,
                      block_q8_1* hq, float* gate = nullptr, float* up = nullptr) {
    const dim3 grid(unsigned(L.n_ff / RH), unsigned(cap_groups));
    const std::size_t sh = gu_smem_bytes(L.n_embd, L.gu_type);
    switch (L.gu_type) {
        case 13: gu_kernel_xmad<13, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up); break;
        case 14: gu_kernel_xmad<14, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up); break;
        default: gu_kernel_xmad<12, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up); break;
    }
}

// Q8_0 down projection: padded s16x2 staging (6.7 KB -> 4+ blocks/SM, 0 reg spill) + full-rate XMAD, DTPR=4.
__global__ void __launch_bounds__(THREADS, 4)
down_q8_kernel_xmad(const unsigned long long* __restrict__ grp_ptr,
                    const int32_t* __restrict__ grp_start,
                    const int32_t* __restrict__ n_groups,
                    const int32_t* __restrict__ ent_dst,
                    const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                    float* __restrict__ out) {
    constexpr int NCMAX = 4;
    constexpr int RPP = THREADS / DTPR;   // 64 rows per pass, 2 passes = DRB = 128 rows
    extern __shared__ int4 kqe_down_smem[];
    uint8_t* sx_base = reinterpret_cast<uint8_t*>(kqe_down_smem);

    const int g = int(blockIdx.y);
    if (g >= *n_groups) return;

    const int tid = int(threadIdx.x);
    const int n_ff = int(L.n_ff), hb = n_ff / 32, nrow = int(L.n_embd);
    const std::size_t col_stride = std::size_t(hb) * D_U32_STRIDE;
    float* sd = reinterpret_cast<float*>(sx_base + std::size_t(NCMAX) * col_stride);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int li = tid & (DTPR - 1), rl = tid / DTPR;

    for (int c0 = e0; c0 < e1; c0 += NCMAX) {
        const int cn = min(NCMAX, e1 - c0);
        __syncthreads();
        for (int idx = tid; idx < cn * hb; idx += THREADS) {
            const int j = idx / hb, b = idx % hb;
            const block_q8_1* hx = hq + std::size_t(c0 + j) * hb + b;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(hx->qs);
            uint4* dst4 = reinterpret_cast<uint4*>(sx_base + std::size_t(j) * col_stride + std::size_t(b) * D_U32_STRIDE);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v0 = src[2 * i], v1 = src[2 * i + 1];
                dst4[i] = make_uint4(s8_even_to_s16x2(v0), s8_odd_to_s16x2(v0),
                                     s8_even_to_s16x2(v1), s8_odd_to_s16x2(v1));
            }
            sd[j * hb + b] = __low2float(hx->ds);
        }
        __syncthreads();

        auto pass = [&](auto ntc) {
            constexpr int NC = decltype(ntc)::value;
#pragma unroll 1
            for (int p = 0; p < DRB / RPP; ++p) {
                const int r = int(blockIdx.x) * DRB + p * RPP + rl;
                const bool live = r < nrow;
                const uint8_t* row = blob + std::size_t(live ? r : 0) * L.d_row;
                float acc[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[j] = 0.0f;

                for (int u = li; u < hb; u += DTPR) {
                    const uint8_t* blk = row + std::size_t(u) * 34;
                    const uintptr_t pa = reinterpret_cast<uintptr_t>(blk + 2);
                    const uint32_t* pq = reinterpret_cast<const uint32_t*>(pa & ~uintptr_t(3));
                    const uint32_t sh = (uint32_t(pa) & 2u) * 8u;   // 0 or 16
                    uint32_t prev = __ldg(pq);
                    const uint16_t d_bits = sh ? uint16_t(prev & 0xFFFFu) : __ldg(reinterpret_cast<const uint16_t*>(blk));
                    const float d = __half2float(__ushort_as_half(d_bits));
                    const int u_off = u * D_U32_STRIDE;
                    int s[NC];
#pragma unroll
                    for (int j = 0; j < NC; ++j) s[j] = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t n0 = __ldg(pq + 2 * i + 1);
                        const uint32_t v0 = __funnelshift_r(prev, n0, sh);
                        const uint32_t n1 = (i < 3) ? __ldg(pq + 2 * i + 2)
                                                    : (sh ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(blk + 32))) : 0u);
                        const uint32_t v1 = __funnelshift_r(n0, n1, sh);
                        prev = n1;
                        const uint32_t w0 = s8_even_to_s16x2(v0), w1 = s8_odd_to_s16x2(v0);
                        const uint32_t w2 = s8_even_to_s16x2(v1), w3 = s8_odd_to_s16x2(v1);
                        const int off = u_off + i * 16;
#pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(sx_base + std::size_t(j) * col_stride + off);
                            s[j] = xmad4(w0, w1, w2, w3, xv, s[j]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NC; ++j) acc[j] = fmaf(d * sd[j * hb + u], float(s[j]), acc[j]);
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    float v = acc[j];
#pragma unroll
                    for (int o = DTPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, DTPR);
                    if (li == 0 && live) out[std::size_t(ent_dst[c0 + j]) * L.n_embd + r] = v;
                }
            }
        };
        switch (cn) {
            case 1: pass(std::integral_constant<int, 1>{}); break;
            case 2: pass(std::integral_constant<int, 2>{}); break;
            case 3: pass(std::integral_constant<int, 3>{}); break;
            default: pass(std::integral_constant<int, 4>{}); break;
        }
    }
}

inline void launch_down(const NativeExpertLayout& L, long long cap_groups, cudaStream_t s,
                        const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_dst,
                        const block_q8_1* hq, float* out) {
    const dim3 grid(unsigned((L.n_embd + DRB - 1) / DRB), unsigned(cap_groups));
    down_q8_kernel_xmad<<<grid, THREADS, down_smem_bytes(L.n_ff), s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}

}  // namespace kqexp60
