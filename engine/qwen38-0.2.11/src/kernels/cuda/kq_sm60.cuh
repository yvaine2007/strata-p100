// src/kernels/cuda/kq_sm60.cuh - the routed experts of Qwen3.6-35B-A3B (n_embd 2048, n_ff 512; Q4_K / Q5_K gate+up,
// Q5_K down) for Pascal GP100 (compute capability 6.0), opt-in with STRATA_KQ_SM60=1.  Included by iq_kernels.cu,
// and by tools/kq_sm60_check.cu, so both run this code.
//
// Why the grouped kernels are slow on a P100: a warp per row decodes the K-quant blocks one int at a time and reads
// the token's q8_1 activations again for every row (Tesla P100 16 GB, UD-Q4_K_XL, decode: gate/up ~133 GB/s, down
// ~95 GB/s of the card's ~730).  Here, as in q8_sm60.cuh:
//   * a lane owns the same positions of every row (64 for gate/up, a whole warp per row; 32 for down, a half warp
//     per row): it loads the token's int8 activations for them once per entry into registers and keeps them for the
//     RPW rows it computes;
//   * the weights come 16 bytes at a time through the read-only cache (down: the RPW rows' all requested before
//     any is decoded, so a row's loads do not wait for the one before it; gate/up measured faster row by row);
//   * the int8 dots are STRATA_DP4A (vmad on sm_60, exact); a shuffle sum per row, no shared memory, no barrier.
// The int sums are the exact kernels'; their per-32 float products are added in another order, so the outputs are
// not bitwise theirs (float rounding only).
#pragma once

namespace kqsm60 {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_KQ_SM60");
        const bool yes = e && e[0] == '1' && e[1] == '\0';
        if (yes) std::fprintf(stderr, "strata kq sm60: MoE experts on the Pascal K-quant kernels (Qwen3.6 2048/512, Qwen3.8 2560/640) (STRATA_KQ_SM60=1)\n");
        return yes;
    }();
    return v;
}

// rows per lane group (STRATA_KQ_SM60_RPW, 1, 2 (default), 4 or 8; the activations a lane holds are reused for that many rows)
inline int rpw() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_KQ_SM60_RPW");
        const int n = e ? std::atoi(e) : 0;
        return n == 1 || n == 2 || n == 4 || n == 8 ? n : 2;
    }();
    return v;
}

// the six-bit scale and min of sub-block j (ggml's get_scale_min_k4) from the 12 scale bytes
__device__ __forceinline__ void scale_min(int j, const uint8_t* s, int& sc, int& m) {
    if (j < 4) {
        sc = s[j] & 63;
        m = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

template<int W>
__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, W);
    return v;
}

// d * (sc0 dx0 s0 + sc1 dx1 s1) - dmin * (m0 sx0 + m1 sx1): sub-blocks j0 and j0 + 1 of one super-block's head
__device__ __forceinline__ float kq_combine(const int4& hd, int j0, int s0, int s1, float dx0, float dx1, float sx0,
                                            float sx1) {
    int sc0, m0, sc1, m1;
    const uint8_t* scl = reinterpret_cast<const uint8_t*>(&hd) + 4;
    scale_min(j0, scl, sc0, m0);
    scale_min(j0 + 1, scl, sc1, m1);
    const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&hd.x));
    return dm.x * (float(sc0) * dx0 * float(s0) + float(sc1) * dx1 * float(s1)) - dm.y * (float(m0) * sx0 + float(m1) * sx1);
}

// gate / up: TG 12 (Q4_K, 144-byte super-blocks) or 13 (Q5_K, 176).  A warp per row; lane l: super-block l / 4, its
// 64 values [64 p, 64 p + 64) with p = l % 4 - sub-block 2p from the low nibbles of qs[32 p .. 32 p + 32), 2p + 1
// from the high.
template<int TG, int RPW>
__global__ void __launch_bounds__(THREADS) gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                     const int32_t* __restrict__ grp_start,
                                                     const int32_t* __restrict__ n_groups,
                                                     const int32_t* __restrict__ ent_tok,
                                                     const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                     float* __restrict__ gate, float* __restrict__ up) {
    constexpr int SB = TG == 12 ? 144 : 176;            // bytes per 256-value super-block
    constexpr int QS = TG == 12 ? 16 : 48;              // where its qs start (Q5_K: qh[32] before them)
    const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
    const int sb = lane >> 2, p = lane & 3;
    const int row0 = (int(blockIdx.x) * WARPS + warp) * RPW;   // RPW consecutive rows, all gate or all up (n_ff % RPW == 0)
    const int n_ff = int(L.n_ff);
    if (row0 >= 2 * n_ff) return;
    const bool is_up = row0 >= n_ff;
    const int r0 = is_up ? row0 - n_ff : row0;
    float* const dst = is_up ? up : gate;
    const int xb = int(L.n_embd / 32);
    const int k0 = sb * 8 + 2 * p;                       // the lane's two q8_1 blocks
    const int ng = *n_groups;
    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* base = blob + (is_up ? L.up_off : 0) + size_t(r0) * L.gu_row + size_t(sb) * SB;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const block_q8_1* xt = xq + size_t(ent_tok[e]) * xb;
            int xa[8], xbv[8];
            const int* pa = reinterpret_cast<const int*>(xt[k0].qs);
            const int* pb = reinterpret_cast<const int*>(xt[k0 + 1].qs);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                xa[k] = pa[k];
                xbv[k] = pb[k];
            }
            const float2 da = __half22float2(xt[k0].ds), db = __half22float2(xt[k0 + 1].ds);
#pragma unroll
            for (int rr = 0; rr < RPW; ++rr) {
                const uint8_t* s = base + size_t(rr) * L.gu_row;
                const int4 hd = __ldg(reinterpret_cast<const int4*>(s));             // d, dmin, scales[12]
                const int4 q0 = __ldg(reinterpret_cast<const int4*>(s + QS + 32 * p));
                const int4 q1 = __ldg(reinterpret_cast<const int4*>(s + QS + 32 * p + 16));
                const int w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                int s0 = 0, s1 = 0;
                if constexpr (TG == 12) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        s0 = STRATA_DP4A(w[k] & 0x0F0F0F0F, xa[k], s0);
                        s1 = STRATA_DP4A((w[k] >> 4) & 0x0F0F0F0F, xbv[k], s1);
                    }
                } else {
                    const int4 h0 = __ldg(reinterpret_cast<const int4*>(s + 16));
                    const int4 h1 = __ldg(reinterpret_cast<const int4*>(s + 32));
                    const int qh[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        s0 = STRATA_DP4A((w[k] & 0x0F0F0F0F) | (((qh[k] >> (2 * p)) & 0x01010101) << 4), xa[k], s0);
                        s1 = STRATA_DP4A(((w[k] >> 4) & 0x0F0F0F0F) | (((qh[k] >> (2 * p + 1)) & 0x01010101) << 4), xbv[k], s1);
                    }
                }
                const float v = group_sum<32>(kq_combine(hd, 2 * p, s0, s1, da.x, db.x, da.y, db.y));
                if (lane == 0) dst[size_t(e) * n_ff + r0 + rr] = v;
            }
        }
    }
}

// down, Q4_K (TD 12, 144-byte super-blocks) or Q5_K (TD 13, 176-byte super-blocks) (n_ff 512: two super-blocks per row).
// A half warp per row; lane t = l % 16: super-block t / 8, p = (t / 2) % 4, q = t % 2 - the 16 values
// [64 p + 16 q, + 16) of sub-block 2p (low nibbles of qs[32 p + 16 q, + 16)) and the 16 at + 32 of sub-block 2p + 1
// (their high nibbles); for Q5_K, qh[16 q, + 16) holds both's fifth bits.  Half warp h of a warp takes rows
// row0 + h, row0 + 2 + h, ...
template<int TD, int RPW>
__global__ void __launch_bounds__(THREADS) down_q5k_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_dst,
                                                           const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                           float* __restrict__ out) {
    constexpr int SB = TD == 12 ? 144 : 176;
    constexpr int QS = TD == 12 ? 16 : 48;
    const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
    const int half = lane >> 4, t = lane & 15;
    const int sb = t >> 3, p = (t >> 1) & 3, q = t & 1;
    const int row0 = (int(blockIdx.x) * WARPS + warp) * 2 * RPW;   // the warp's 2 RPW rows
    const int n_embd = int(L.n_embd);
    if (row0 >= n_embd) return;
    const int hb = int(L.n_ff / 32);
    const int k0 = sb * 8 + 2 * p;                       // the q8_1 blocks of sub-blocks 2p and 2p + 1
    const int ng = *n_groups;
    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* base = blob + L.down_off + size_t(row0 + half) * L.d_row + size_t(sb) * SB;
        int4 hd[RPW], w[RPW], h[RPW];
#pragma unroll
        for (int rr = 0; rr < RPW; ++rr) {
            const uint8_t* s = base + size_t(2 * rr) * L.d_row;
            hd[rr] = __ldg(reinterpret_cast<const int4*>(s));
            w[rr] = __ldg(reinterpret_cast<const int4*>(s + QS + 32 * p + 16 * q));
            if constexpr (TD == 13) h[rr] = __ldg(reinterpret_cast<const int4*>(s + 16 + 16 * q));
        }
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const block_q8_1* xt = hq + size_t(e) * hb;
            // (4-byte loads: a q8_1 block is 36 bytes, its values start at byte 4)
            const int* pa = reinterpret_cast<const int*>(xt[k0].qs + 16 * q);
            const int* pb = reinterpret_cast<const int*>(xt[k0 + 1].qs + 16 * q);
            const int4 xa = make_int4(pa[0], pa[1], pa[2], pa[3]);
            const int4 xbv = make_int4(pb[0], pb[1], pb[2], pb[3]);
            const float da = __low2float(xt[k0].ds), db = __low2float(xt[k0 + 1].ds);
            // the min term's sums over this lane's 16 values only (the q8_1 block sums cover 32)
            int ca = STRATA_DP4A(0x01010101, xa.x, 0);
            ca = STRATA_DP4A(0x01010101, xa.y, ca);
            ca = STRATA_DP4A(0x01010101, xa.z, ca);
            ca = STRATA_DP4A(0x01010101, xa.w, ca);
            int cb = STRATA_DP4A(0x01010101, xbv.x, 0);
            cb = STRATA_DP4A(0x01010101, xbv.y, cb);
            cb = STRATA_DP4A(0x01010101, xbv.z, cb);
            cb = STRATA_DP4A(0x01010101, xbv.w, cb);
            const float sa = da * float(ca), sbx = db * float(cb);
            float v[RPW];
#pragma unroll
            for (int rr = 0; rr < RPW; ++rr) {
                const int wv[4] = {w[rr].x, w[rr].y, w[rr].z, w[rr].w};
                const int xav[4] = {xa.x, xa.y, xa.z, xa.w}, xbw[4] = {xbv.x, xbv.y, xbv.z, xbv.w};
                int s0 = 0, s1 = 0;
                if constexpr (TD == 12) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        s0 = STRATA_DP4A(wv[k] & 0x0F0F0F0F, xav[k], s0);
                        s1 = STRATA_DP4A((wv[k] >> 4) & 0x0F0F0F0F, xbw[k], s1);
                    }
                } else {
                    const int hv[4] = {h[rr].x, h[rr].y, h[rr].z, h[rr].w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        s0 = STRATA_DP4A((wv[k] & 0x0F0F0F0F) | (((hv[k] >> (2 * p)) & 0x01010101) << 4), xav[k], s0);
                        s1 = STRATA_DP4A(((wv[k] >> 4) & 0x0F0F0F0F) | (((hv[k] >> (2 * p + 1)) & 0x01010101) << 4), xbw[k], s1);
                    }
                }
                v[rr] = kq_combine(hd[rr], 2 * p, s0, s1, da, db, sa, sbx);
            }
#pragma unroll
            for (int rr = 0; rr < RPW; ++rr) v[rr] = group_sum<16>(v[rr]);
            if (t < RPW) {
                float o = v[0];
#pragma unroll
                for (int rr = 1; rr < RPW; ++rr) o = t == rr ? v[rr] : o;
                out[size_t(ent_dst[e]) * n_embd + row0 + half + 2 * t] = o;
            }
        }
    }
}

// STRATA_KQ_SM60_Q6D=1 (opt-in, with STRATA_KQ_SM60=1): the Q6_K down layers too (Q5_K_M files of Qwen3.6 fine-tunes
// have them in half the layers; the grouped kernel ran them)
inline bool q6d_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_KQ_SM60_Q6D");
        const bool yes = e && e[0] == '1' && e[1] == '\0';
        if (yes) std::fprintf(stderr, "strata kq sm60: Q6_K expert down on the Pascal kernel (STRATA_KQ_SM60_Q6D=1)\n");
        return yes;
    }();
    return v;
}

// 4 bytes at a 2-byte aligned address (Q6_K's 210-byte super-blocks), through the read-only cache
__device__ __forceinline__ uint32_t ld4u(const uint8_t* p) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(p) & ~uintptr_t(3));
    const uint32_t sh = (uint32_t(reinterpret_cast<uintptr_t>(p)) & 2u) * 8u;
    return __funnelshift_r(__ldg(q), __ldg(q + (sh ? 1 : 0)), sh);
}

// down, Q6_K (n_ff 512: two super-blocks of 210 bytes per row, only 2-byte aligned).  A half warp per row; lane
// t = l % 16: super-block t / 8, half n = (t / 4) % 2, group g = t % 4 - the 32 values [128 n + 32 g, + 32) of the
// super-block, which are exactly q8_1 block 8 sb + 4 n + g: four bits from ql[64 n + 32 (g & 1), + 32) (low nibbles for
// g < 2, high for g >= 2), two from qh[32 n, + 32) at shift 2 g, scales sc[8 n + 2 g] (values 0-15) and the next (16-31),
// as ggml's dequantize_row_q6_K.  The int dot of the 0..63 codes, less 32 times the activations' sum, is exact.
template<int RPW>
__global__ void __launch_bounds__(THREADS) down_q6k_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_dst,
                                                           const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                           float* __restrict__ out) {
    const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
    const int half = lane >> 4, t = lane & 15;
    const int sb = t >> 3, n = (t >> 2) & 1, g = t & 3;
    const int row0 = (int(blockIdx.x) * WARPS + warp) * 2 * RPW;   // the warp's 2 RPW rows
    const int n_embd = int(L.n_embd);
    if (row0 >= n_embd) return;
    const int hb = int(L.n_ff / 32);
    const int k = sb * 8 + n * 4 + g;                    // the lane's q8_1 block
    const int nib = 4 * (g >> 1), hsh = 2 * g;
    const int ng = *n_groups;
    for (int gr = int(blockIdx.y); gr < ng; gr += int(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[gr]);
        const uint8_t* base = blob + L.down_off + size_t(row0 + half) * L.d_row + size_t(sb) * 210;
        uint32_t ql[RPW][8], qh[RPW][8];
        int sc0[RPW], sc1[RPW];
        float dd[RPW];
#pragma unroll
        for (int rr = 0; rr < RPW; ++rr) {
            const uint8_t* s = base + size_t(2 * rr) * L.d_row;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ql[rr][j] = ld4u(s + 64 * n + 32 * (g & 1) + 4 * j);
                qh[rr][j] = ld4u(s + 128 + 32 * n + 4 * j);
            }
            sc0[rr] = int(int8_t(__ldg(s + 192 + 8 * n + 2 * g)));
            sc1[rr] = int(int8_t(__ldg(s + 193 + 8 * n + 2 * g)));
            dd[rr] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(s + 208))));
        }
        const int e0 = grp_start[gr], e1 = grp_start[gr + 1];
        for (int e = e0; e < e1; ++e) {
            const block_q8_1* xt = hq + size_t(e) * hb;
            const int* pa = reinterpret_cast<const int*>(xt[k].qs);
            int xa[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) xa[j] = pa[j];
            const float dx = __low2float(xt[k].ds);
            int c0 = 0, c1 = 0;   // the activations' sums over values 0-15 and 16-31
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                c0 = STRATA_DP4A(0x01010101, xa[j], c0);
                c1 = STRATA_DP4A(0x01010101, xa[4 + j], c1);
            }
            float v[RPW];
#pragma unroll
            for (int rr = 0; rr < RPW; ++rr) {
                int s0 = 0, s1 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int w0 = int(((ql[rr][j] >> nib) & 0x0F0F0F0Fu) | (((qh[rr][j] >> hsh) & 0x03030303u) << 4));
                    const int w1 = int(((ql[rr][4 + j] >> nib) & 0x0F0F0F0Fu) | (((qh[rr][4 + j] >> hsh) & 0x03030303u) << 4));
                    s0 = STRATA_DP4A(w0, xa[j], s0);
                    s1 = STRATA_DP4A(w1, xa[4 + j], s1);
                }
                v[rr] = dd[rr] * dx * (float(sc0[rr] * (s0 - 32 * c0)) + float(sc1[rr] * (s1 - 32 * c1)));
            }
#pragma unroll
            for (int rr = 0; rr < RPW; ++rr) v[rr] = group_sum<16>(v[rr]);
            if (t < RPW) {
                float o = v[0];
#pragma unroll
                for (int rr = 1; rr < RPW; ++rr) o = t == rr ? v[rr] : o;
                out[size_t(ent_dst[e]) * n_embd + row0 + half + 2 * t] = o;
            }
        }
    }
}

// ---- Qwen3.8-Flash-Next (n_embd 2560 = 10 super-blocks, n_ff 640; Q4_K gate+up, Q5_1 down), whose experts run in
// verify windows of up to 5 tokens: an expert's weights are read once per window and dotted with every entry the group
// has.  The group's entries' int8 activations and their q8_1 scales go to shared memory first (at most W_MAXE at a time).
constexpr int W_MAXE = 8;

// gate / up, Q4_K: 8 lanes per row, lane t of a row takes the super-block quarters P = t + 8 j (j < 5; quarter P = 64
// values of super-block P / 4); RPG rows per 8-lane group, 32 groups a block
template<int RPG>
__global__ void __launch_bounds__(THREADS) gu_w_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_tok,
                                                       const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                       float* __restrict__ gate, float* __restrict__ up) {
    constexpr int N = 2560, NB = N / 32, Q = 5;
    __shared__ int4 sx[W_MAXE][N / 16];
    __shared__ float2 sd[W_MAXE][NB];
    const int t = int(threadIdx.x) & 7, grp8 = int(threadIdx.x) >> 3;
    const int row0 = (int(blockIdx.x) * (THREADS / 8) + grp8) * RPG;
    const int n_ff = int(L.n_ff);
    const bool live = row0 < 2 * n_ff;
    const bool is_up = row0 >= n_ff;
    const int r0 = is_up ? row0 - n_ff : row0;
    float* const dst = is_up ? up : gate;
    const int ng = *n_groups;
    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* base = blob + (is_up ? L.up_off : 0) + size_t(r0) * L.gu_row;
        for (int ea = grp_start[g], e1 = grp_start[g + 1]; ea < e1; ea += W_MAXE) {
            const int ne = min(W_MAXE, e1 - ea);
            __syncthreads();
            for (int i = int(threadIdx.x); i < ne * NB; i += THREADS) {   // entry i / NB, block i % NB
                const block_q8_1* b = xq + size_t(ent_tok[ea + i / NB]) * NB + i % NB;
                const int* src = reinterpret_cast<const int*>(b->qs);
                int* d = reinterpret_cast<int*>(&sx[i / NB][0]) + 8 * (i % NB);
#pragma unroll
                for (int k = 0; k < 8; ++k) d[k] = src[k];
                sd[i / NB][i % NB] = __half22float2(b->ds);
            }
            __syncthreads();
            if (!live) continue;
#pragma unroll
            for (int rr = 0; rr < RPG; ++rr) {
                float acc[W_MAXE];
#pragma unroll
                for (int e = 0; e < W_MAXE; ++e) acc[e] = 0.0f;
                const uint8_t* rowp = base + size_t(rr) * L.gu_row;
#pragma unroll
                for (int j = 0; j < Q; ++j) {
                    const int P = t + 8 * j, sb = P >> 2, p = P & 3;
                    const uint8_t* s = rowp + size_t(sb) * 144;
                    const int4 hd = __ldg(reinterpret_cast<const int4*>(s));
                    const int4 q0 = __ldg(reinterpret_cast<const int4*>(s + 16 + 32 * p));
                    const int4 q1 = __ldg(reinterpret_cast<const int4*>(s + 16 + 32 * p + 16));
                    const int w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                    const int k0 = sb * 8 + 2 * p;   // the quarter's two q8_1 blocks
#pragma unroll
                    for (int e = 0; e < W_MAXE; ++e) {
                        if (e >= ne) break;
                        const int4 xa0 = sx[e][2 * k0], xa1 = sx[e][2 * k0 + 1], xb0 = sx[e][2 * k0 + 2], xb1 = sx[e][2 * k0 + 3];
                        const int xa[8] = {xa0.x, xa0.y, xa0.z, xa0.w, xa1.x, xa1.y, xa1.z, xa1.w};
                        const int xb[8] = {xb0.x, xb0.y, xb0.z, xb0.w, xb1.x, xb1.y, xb1.z, xb1.w};
                        int s0 = 0, s1 = 0;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            s0 = STRATA_DP4A(w[k] & 0x0F0F0F0F, xa[k], s0);
                            s1 = STRATA_DP4A((w[k] >> 4) & 0x0F0F0F0F, xb[k], s1);
                        }
                        const float2 da = sd[e][k0], db = sd[e][k0 + 1];
                        acc[e] += kq_combine(hd, 2 * p, s0, s1, da.x, db.x, da.y, db.y);
                    }
                }
#pragma unroll
                for (int e = 0; e < W_MAXE; ++e) {
                    if (e >= ne) break;
                    const float v = group_sum<8>(acc[e]);
                    if (t == 0) dst[size_t(ea + e) * n_ff + r0 + rr] = v;
                }
            }
        }
    }
}

// the four bits of b spread to bit 4 of each byte of an int (Q5_1's fifth bits)
__device__ __forceinline__ int q51_hi(uint32_t b) {
    return int(((b & 1u) << 4) | ((b & 2u) << 11) | ((b & 4u) << 18) | ((b & 8u) << 25));
}

// down, Q5_1 (n_ff 640 = 20 blocks of 24 bytes a row): 4 lanes per row, lane t takes blocks t + 4 j (j < 5); RPG rows
// per 4-lane group, 64 groups a block
template<int RPG>
__global__ void __launch_bounds__(THREADS) down_q51_w_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                             const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups,
                                                             const int32_t* __restrict__ ent_dst,
                                                             const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                             float* __restrict__ out) {
    constexpr int FF = 640, HB = FF / 32, J = 5;
    __shared__ int4 sx[W_MAXE][FF / 16];
    __shared__ float2 sd[W_MAXE][HB];
    const int t = int(threadIdx.x) & 3, grp4 = int(threadIdx.x) >> 2;
    const int row0 = (int(blockIdx.x) * (THREADS / 4) + grp4) * RPG;
    const int n_embd = int(L.n_embd);
    const bool live = row0 < n_embd;
    const int ng = *n_groups;
    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* base = blob + L.down_off + size_t(row0) * L.d_row;
        for (int ea = grp_start[g], e1 = grp_start[g + 1]; ea < e1; ea += W_MAXE) {
            const int ne = min(W_MAXE, e1 - ea);
            __syncthreads();
            for (int i = int(threadIdx.x); i < ne * HB; i += THREADS) {
                const block_q8_1* b = hq + size_t(ea + i / HB) * HB + i % HB;
                const int* src = reinterpret_cast<const int*>(b->qs);
                int* d = reinterpret_cast<int*>(&sx[i / HB][0]) + 8 * (i % HB);
#pragma unroll
                for (int k = 0; k < 8; ++k) d[k] = src[k];
                sd[i / HB][i % HB] = __half22float2(b->ds);
            }
            __syncthreads();
            if (!live) continue;
#pragma unroll
            for (int rr = 0; rr < RPG; ++rr) {
                float acc[W_MAXE];
#pragma unroll
                for (int e = 0; e < W_MAXE; ++e) acc[e] = 0.0f;
                const uint8_t* rowp = base + size_t(rr) * L.d_row;
#pragma unroll
                for (int j = 0; j < J; ++j) {
                    const int b = t + 4 * j;
                    const uint8_t* s = rowp + size_t(b) * 24;
                    const uint2 h = __ldg(reinterpret_cast<const uint2*>(s));          // d, m, qh
                    const uint2 qa = __ldg(reinterpret_cast<const uint2*>(s + 8));
                    const uint2 qb = __ldg(reinterpret_cast<const uint2*>(s + 16));
                    const int q[4] = {int(qa.x), int(qa.y), int(qb.x), int(qb.y)};
                    const uint32_t qh = h.y;
                    int lo[4], hi[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        lo[k] = (q[k] & 0x0F0F0F0F) | q51_hi((qh >> (4 * k)) & 0xFu);
                        hi[k] = ((q[k] >> 4) & 0x0F0F0F0F) | q51_hi((qh >> (16 + 4 * k)) & 0xFu);
                    }
                    const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&h.x));
#pragma unroll
                    for (int e = 0; e < W_MAXE; ++e) {
                        if (e >= ne) break;
                        const int4 x0 = sx[e][2 * b], x1 = sx[e][2 * b + 1];
                        int si = STRATA_DP4A(lo[0], x0.x, 0);
                        si = STRATA_DP4A(lo[1], x0.y, si);
                        si = STRATA_DP4A(lo[2], x0.z, si);
                        si = STRATA_DP4A(lo[3], x0.w, si);
                        si = STRATA_DP4A(hi[0], x1.x, si);
                        si = STRATA_DP4A(hi[1], x1.y, si);
                        si = STRATA_DP4A(hi[2], x1.z, si);
                        si = STRATA_DP4A(hi[3], x1.w, si);
                        const float2 xd = sd[e][b];
                        acc[e] += dm.x * xd.x * float(si) + dm.y * xd.y;
                    }
                }
#pragma unroll
                for (int e = 0; e < W_MAXE; ++e) {
                    if (e >= ne) break;
                    const float v = group_sum<4>(acc[e]);
                    if (t == 0) out[size_t(ent_dst[ea + e]) * n_embd + row0 + rr] = v;
                }
            }
        }
    }
}

// Qwen3.8-Flash-Next's layers these take: Q4_K gate+up at 2560 / 640 (a Q5_K layer keeps the grouped kernels)
inline bool takes_w(const NativeExpertLayout& L) {
    return L.gu_type == 12 && L.n_embd == 2560 && L.n_ff == 640 && L.had_block == 0 && L.tail_off == 0 &&
           L.gu_row == 1440 && L.up_off % 16 == 0;
}
inline bool takes_w_down(const NativeExpertLayout& L) { return L.d_type == 7 && L.d_row == 480 && L.down_off % 8 == 0; }

inline void launch_gu_w(const NativeExpertLayout& L, long long gy, cudaStream_t s, const unsigned long long* grp_ptr,
                        const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* xq,
                        float* gate, float* up) {
    constexpr int RPG = 2;
    const dim3 grid(unsigned((2 * L.n_ff + (THREADS / 8) * RPG - 1) / ((THREADS / 8) * RPG)), unsigned(gy));
    gu_w_kernel<RPG><<<grid, THREADS, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, gate, up);
}

inline void launch_down_q51_w(const NativeExpertLayout& L, long long gy, cudaStream_t s, const unsigned long long* grp_ptr,
                              const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                              const block_q8_1* hq, float* out) {
    constexpr int RPG = 2;
    const dim3 grid(unsigned((L.n_embd + (THREADS / 4) * RPG - 1) / ((THREADS / 4) * RPG)), unsigned(gy));
    down_q51_w_kernel<RPG><<<grid, THREADS, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}

// the layers these kernels take: Qwen3.6's geometry, Q4_K / Q5_K gate+up, no Hadamard fold, no NVFP4 tail (the down
// may be any type: a non-Q5_K one keeps its grouped kernel)
inline bool takes(const NativeExpertLayout& L) {
    return (L.gu_type == 12 || L.gu_type == 13) && L.n_embd == 2048 && L.n_ff == 512 && L.had_block == 0 &&
           L.tail_off == 0 && L.gu_row % 16 == 0 && L.up_off % 16 == 0;
}
inline bool takes_down(const NativeExpertLayout& L) {
    return ((L.d_type == 12 && L.d_row == 288) || (L.d_type == 13 && L.d_row == 352)) && L.down_off % 16 == 0;
}
inline bool takes_down6(const NativeExpertLayout& L) {
    return q6d_on() && L.d_type == 14 && L.n_ff == 512 && L.d_row == 420 && L.down_off % 4 == 0;
}

template<int RPW>
void launch_gu_rpw(const NativeExpertLayout& L, long long gy, cudaStream_t s, const unsigned long long* grp_ptr,
                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* xq,
                   float* gate, float* up) {
    const dim3 grid(unsigned((2 * L.n_ff + WARPS * RPW - 1) / (WARPS * RPW)), unsigned(gy));
    if (L.gu_type == 12) gu_kernel<12, RPW><<<grid, THREADS, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, gate, up);
    else gu_kernel<13, RPW><<<grid, THREADS, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, gate, up);
}

inline void launch_gu(const NativeExpertLayout& L, long long gy, cudaStream_t s, const unsigned long long* grp_ptr,
                      const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* xq,
                      float* gate, float* up) {
    switch (rpw()) {
        case 1: launch_gu_rpw<1>(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, xq, gate, up); break;
        default: launch_gu_rpw<2>(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, xq, gate, up); break;
        case 8: launch_gu_rpw<8>(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, xq, gate, up); break;
        case 4: launch_gu_rpw<4>(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, xq, gate, up); break;
    }
}

template<int RPW>
void launch_down_rpw(const NativeExpertLayout& L, long long gy, cudaStream_t s, const unsigned long long* grp_ptr,
                     const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq,
                     float* out) {
    const dim3 grid(unsigned((L.n_embd + WARPS * 2 * RPW - 1) / (WARPS * 2 * RPW)), unsigned(gy));
    if (L.d_type == 12) down_q5k_kernel<12, RPW><<<grid, THREADS, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else down_q5k_kernel<13, RPW><<<grid, THREADS, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}

inline void launch_down_q5k(const NativeExpertLayout& L, long long gy, cudaStream_t s, const unsigned long long* grp_ptr,
                            const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                            const block_q8_1* hq, float* out) {
    switch (rpw()) {
        case 1: launch_down_rpw<1>(L, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out); break;
        default: launch_down_rpw<2>(L, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out); break;
        case 8: launch_down_rpw<8>(L, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out); break;
        case 4: launch_down_rpw<4>(L, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out); break;
    }
}

template<int RPW>
void launch_down6_rpw(const NativeExpertLayout& L, long long gy, cudaStream_t s, const unsigned long long* grp_ptr,
                      const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq,
                      float* out) {
    const dim3 grid(unsigned((L.n_embd + WARPS * 2 * RPW - 1) / (WARPS * 2 * RPW)), unsigned(gy));
    down_q6k_kernel<RPW><<<grid, THREADS, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}

inline void launch_down_q6k(const NativeExpertLayout& L, long long gy, cudaStream_t s, const unsigned long long* grp_ptr,
                            const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                            const block_q8_1* hq, float* out) {
    switch (rpw()) {
        case 1: launch_down6_rpw<1>(L, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out); break;
        default: launch_down6_rpw<2>(L, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out); break;
        case 4: launch_down6_rpw<4>(L, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out); break;
    }
}

} // namespace kqsm60
