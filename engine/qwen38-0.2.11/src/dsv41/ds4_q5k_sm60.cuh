// src/dsv41/ds4_q5k_sm60.cuh - a Pascal (sm_60) one-token GEMV for DeepSeek's Q5_K dense matrices (attn_q_b, attn_output_a/b,
// the shared expert, the output head: ~4.9 GB a decoded token), opt-in with DS4_Q5K_SM60=1.
//
// mv_kernel<Q5_K, 1> gives each lane a whole 32-value sub-block: the 8 lanes of a super-block each read its 16-byte header
// and all 32 bytes of qh, and two lanes read the same 32 qs bytes - ~180 GB/s on a P100.  Here 8 lanes share a row and lane
// t takes the row's 64-value quarters t, t + 8, ... (quarter p of a super-block: sub-blocks 2p and 2p + 1, whose codes are
// the low and high nibbles of the same 32 qs bytes): neighbouring lanes read neighbouring bytes, the header and qh are one
// broadcast a super-block, and every lane group keeps two rows' loads in flight.  The activation (int8 per 32 values and
// its scales, as mv_kernel reads them) and each 32 values' sum are staged in shared memory once a block.
//
// The same integer dots as sub_dot<Q5_K>; the float sums in another order (the min term as dmin m (sum) instead of the
// two halves', the lanes' partial sums by a shuffle tree): rounding-level differences, not the same bits.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cuda_fp16.h>

namespace strata::ds4::gguf::iq::q5ksm60 {

constexpr int kThreadsQ = 256;   // (the defaults below: 8 lanes a row, 2 rows a lane group - 32 groups, 64 rows a block)
constexpr int kMaxK = 8192;                             // the staged activation's room (the longest row: attn_output_b)

inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("DS4_Q5K_SM60");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

__device__ __forceinline__ uint32_t byte_of(const uint32_t (&w)[3], int i) { return (w[i >> 2] >> (8 * (i & 3))) & 0xFFu; }
// ggml's get_scale_min_k4 on the 12 scale bytes held as three words
__device__ __forceinline__ void scale_min(const uint32_t (&q)[3], int j, int& d, int& m) {
    if (j < 4) {
        d = (int) (byte_of(q, j) & 63u);
        m = (int) (byte_of(q, j + 4) & 63u);
    } else {
        d = (int) ((byte_of(q, j + 4) & 0xFu) | ((byte_of(q, j - 4) >> 6) << 4));
        m = (int) ((byte_of(q, j + 4) >> 4) | ((byte_of(q, j) >> 6) << 4));
    }
}

template <typename JobsT, int kLanes, int kRpg>
__global__ void __launch_bounds__(kThreadsQ) q5k_mv1_kernel(const JobsT J) {
    __shared__ int4 sx[kMaxK / 16];          // the int8 activation
    __shared__ float sd[kMaxK / 32];         // its scale a 32 values
    __shared__ int ss[kMaxK / 32];           // its sum a 32 values (the min term)
    const auto& b = J.j[blockIdx.y];
    const int k = b.k, nsb = k / 32;
    for (int i = (int) threadIdx.x; i < k / 16; i += kThreadsQ) sx[i] = __ldg((const int4*) b.xq + i);
    for (int i = (int) threadIdx.x; i < nsb; i += kThreadsQ) {
        sd[i] = __ldg(b.xd + i);
        const int4* p = (const int4*) b.xq + 2 * i;
        const int4 xa = __ldg(p), xb = __ldg(p + 1);
        int s = STRATA_DP4A(0x01010101, xa.x, 0);
        s = STRATA_DP4A(0x01010101, xa.y, s);
        s = STRATA_DP4A(0x01010101, xa.z, s);
        s = STRATA_DP4A(0x01010101, xa.w, s);
        s = STRATA_DP4A(0x01010101, xb.x, s);
        s = STRATA_DP4A(0x01010101, xb.y, s);
        s = STRATA_DP4A(0x01010101, xb.z, s);
        s = STRATA_DP4A(0x01010101, xb.w, s);
        ss[i] = s;
    }
    __syncthreads();
    const int t = (int) threadIdx.x & (kLanes - 1), grp = (int) threadIdx.x / kLanes;
    const int row0 = ((int) blockIdx.x * (kThreadsQ / kLanes) + grp) * kRpg;
    // (a group past the last row skips the work but stays for the shuffles: they take the whole warp)
    const int nq = row0 < b.n ? k / 64 : 0;   // quarters a row
    float acc[kRpg];
#pragma unroll
    for (int rr = 0; rr < kRpg; ++rr) acc[rr] = 0.0f;
    for (int P = t; P < nq; P += kLanes) {
        const int sb = P >> 2, p = P & 3;
        const int kb = 8 * sb + 2 * p;   // the quarter's first 32-value block
        const int4 x0 = sx[2 * kb], x1 = sx[2 * kb + 1], x2 = sx[2 * kb + 2], x3 = sx[2 * kb + 3];
        const int xl[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        const int xh[8] = {x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
        const float da = sd[kb], db = sd[kb + 1];
        const int sa = ss[kb], sbm = ss[kb + 1];
#pragma unroll
        for (int rr = 0; rr < kRpg; ++rr) {
            const int row = min(row0 + rr, b.n - 1);   // (a last odd row computes twice, writes once)
            const uint8_t* s = b.w + (size_t) row * b.ld + (size_t) sb * 176;
            const int4 hd = __ldg((const int4*) s);              // d, dmin, scales[12]
            const int4 h0 = __ldg((const int4*) (s + 16));       // qh[32]
            const int4 h1 = __ldg((const int4*) (s + 32));
            const int4 q0 = __ldg((const int4*) (s + 48 + 32 * p));   // the quarter's qs[32]
            const int4 q1 = __ldg((const int4*) (s + 64 + 32 * p));
            const uint32_t sc[3] = {(uint32_t) hd.y, (uint32_t) hd.z, (uint32_t) hd.w};
            const uint32_t qh[8] = {(uint32_t) h0.x, (uint32_t) h0.y, (uint32_t) h0.z, (uint32_t) h0.w,
                                    (uint32_t) h1.x, (uint32_t) h1.y, (uint32_t) h1.z, (uint32_t) h1.w};
            const uint32_t qs[8] = {(uint32_t) q0.x, (uint32_t) q0.y, (uint32_t) q0.z, (uint32_t) q0.w,
                                    (uint32_t) q1.x, (uint32_t) q1.y, (uint32_t) q1.z, (uint32_t) q1.w};
            int ia = 0, ib = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int lo = (int) ((qs[w] & 0x0F0F0F0Fu) | (((qh[w] >> (2 * p)) & 0x01010101u) << 4));
                const int hi = (int) (((qs[w] >> 4) & 0x0F0F0F0Fu) | (((qh[w] >> (2 * p + 1)) & 0x01010101u) << 4));
                ia = STRATA_DP4A(lo, xl[w], ia);
                ib = STRATA_DP4A(hi, xh[w], ib);
            }
            int sca, ma, scb, mb;
            scale_min(sc, 2 * p, sca, ma);
            scale_min(sc, 2 * p + 1, scb, mb);
            const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hd.x));
            const float va = dm.x * (float) (sca * ia) - dm.y * (float) ma * (float) sa;
            const float vb = dm.x * (float) (scb * ib) - dm.y * (float) mb * (float) sbm;
            acc[rr] = fmaf(da, va, fmaf(db, vb, acc[rr]));
        }
    }
#pragma unroll
    for (int rr = 0; rr < kRpg; ++rr) {
        float v = acc[rr];
#pragma unroll
        for (int o = kLanes / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, kLanes);
        const int row = row0 + rr;
        if (t == 0 && row < b.n) b.y[row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
    }
}

// the jobs this kernel takes: one column, a row within the staged room, 16-byte aligned rows (the int4 loads)
template <typename JobT>
inline bool takes(const JobT& j) {
    return j.ncol == 1 && j.k % 256 == 0 && j.k <= kMaxK && j.ld % 16 == 0 && ((uintptr_t) j.w & 15) == 0 &&
           ((uintptr_t) j.xq & 15) == 0;
}

template <typename JobsT, int kLanes = 8, int kRpg = 2>
inline void launch(const JobsT& J, int nj, int max_n, cudaStream_t s) {
    const int rows_per_block = (kThreadsQ / kLanes) * kRpg;
    const dim3 grid((unsigned) ((max_n + rows_per_block - 1) / rows_per_block), (unsigned) nj);
    q5k_mv1_kernel<JobsT, kLanes, kRpg><<<grid, kThreadsQ, 0, s>>>(J);
}

// the layout by the shortest row of the launch, from tools/ds4_q5k_sm60_check.cu on the P100 (GB/s of weights, the
// default 8 x 2 -> this): rows under 2048 values 4 lanes x 2 rows (attn_q_b, k 1280: 327 -> 377), longer ones 16 x 2
// (attn_output_a 330 -> 378, attn_output_b 314 -> 410, the shared expert 241-262 -> 274-350, the head 430 -> 448)
template <typename JobsT>
inline void launch_auto(const JobsT& J, int nj, int max_n, int min_k, cudaStream_t s) {
    if (min_k < 2048) launch<JobsT, 4, 2>(J, nj, max_n, s);
    else launch<JobsT, 16, 2>(J, nj, max_n, s);
}

}  // namespace strata::ds4::gguf::iq::q5ksm60
