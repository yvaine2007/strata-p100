// src/kernels/cuda/iq_gu_sm60.cuh - Pascal GP100 (sm_60) routed expert gate/up and down kernels.
// Hybrid best-per-format exact integer kernels (bit-exact dot products, < 2e-7 rel err vs FP64):
//   * IQ2_S (22), IQ3_S (21), IQ4_XS (23) gate/up: padded s16x2 staging (0 smem bank conflicts) + full-rate XMAD.S16.S16,
//     with sgrid in smem (NCM=3 for IQ2_S to hold 2 blocks/SM, NCM=4 for IQ3_S/IQ4_XS).
//   * IQ3_XXS (18) and Q2_0 (42) gate/up: compact int8 staging (4 blocks/SM) + STRATA_DP4A (fastest at T=1-2).
//   * IQ4_NL (20) and Q2_0 (42) down: padded s16x2 staging (6.4 KB -> 6-8 blocks/SM) + full-rate XMAD.S16.S16 (DTPR=4),
//     reusing weight decode across up to 4 entries per group (cuts IQ4_NL down by 12-33% across 39 layers).
#pragma once

namespace iqgu60 {

constexpr int THREADS = 256;
constexpr int RH = 32;         // h rows per block: 64 weight rows (gate r0.., up r0..)
constexpr int NCMAX = 4;       // max entries staged at once
constexpr int U32_STRIDE = 80; // 32 int16 (64 B) + 16 B pad -> 20 banks -> 0 bank conflicts on int4 LDS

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

__device__ __forceinline__ void iq4nl_raw(uint32_t q4, uint32_t& t0_out, uint32_t& t1_out) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t qx = q4 ^ 0x88888888u;
    t0_out = prmt(prmt(t0, t1, q4), prmt(t2, t3, qx), sel);
    t1_out = prmt(prmt(t0, t1, q4 >> 16), prmt(t2, t3, qx >> 16), sel >> 16);
}

inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_IQ_GU_SM60");
        const bool yes = e && e[0] == '1' && e[1] == '\0';
        if (yes) std::fprintf(stderr, "strata iq gu sm60: IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS expert gate/up on the Pascal kernel (STRATA_IQ_GU_SM60=1)\n");
        return yes;
    }();
    return v;
}

inline bool nl_down_cuda() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_IQ_DOWN_SM60");
        const bool yes = e && e[0] == '1' && e[1] == '\0';
        if (yes) std::fprintf(stderr, "strata iq down sm60: IQ4_NL expert down on the Pascal XMAD staged kernel (STRATA_IQ_DOWN_SM60=1)\n");
        return yes;
    }();
    return v;
}

inline bool q2_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_Q2_GU_SM60");
        const bool yes = e && e[0] == '1' && e[1] == '\0';
        if (yes) std::fprintf(stderr, "strata q2 gu sm60: Q2_0 expert gate/up on the Pascal kernel (STRATA_Q2_GU_SM60=1)\n");
        return yes;
    }();
    return v;
}

inline int tpr() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_IQ_GU_SM60_TPR");
        return e && std::atoi(e) == 16 ? 16 : 8;
    }();
    return v;
}

inline bool q2_h2() { return false; }

template<int TG> struct F60;
template<> struct F60<18> { static constexpr int bytes = 98, ngrid = 256; };
template<> struct F60<21> { static constexpr int bytes = 110, ngrid = 512; };
template<> struct F60<22> { static constexpr int bytes = 82, ngrid = 1024; };
template<> struct F60<23> { static constexpr int bytes = 136, ngrid = 0; };
template<> struct F60<42> { static constexpr int bytes = 18, ngrid = 0; };

inline bool iq3xxs_xmad_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_IQ3XXS_XMAD");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

template<int TG> struct UPB { static constexpr int v = TG == 42 ? 2 : 8; };
template<int TG> struct UseXmad { static constexpr bool v = (TG == 18 || TG == 21 || TG == 22 || TG == 23); };

inline bool takes(const NativeExpertLayout& L) {
    if (L.gu_type == 42)
        return L.n_embd % 64 == 0 && L.n_embd <= 8192 && L.n_ff % RH == 0 && L.up_off % 2 == 0 && L.gu_row % 2 == 0 &&
               L.had_block <= 0;
    if (L.gu_type != 18 && L.gu_type != 21 && L.gu_type != 22 && L.gu_type != 23) return false;
    const int max_embd = (L.gu_type == 18 && !iq3xxs_xmad_on()) ? 8192 : 4096;
    return L.n_embd % 256 == 0 && L.n_embd <= max_embd && L.n_ff % RH == 0 && L.up_off % 4 == 0 && L.gu_row % 4 == 0;
}

inline bool use(const NativeExpertLayout& L) { return takes(L) && (L.gu_type == 42 ? q2_on() : on()); }

inline std::size_t smem_bytes_for(int64_t n_embd, int gu_type) {
    const std::size_t nu = (std::size_t) (n_embd / 32);
    if (gu_type == 21 || gu_type == 22 || gu_type == 23 || (gu_type == 18 && iq3xxs_xmad_on())) {
        const int ncm = (gu_type == 22) ? 3 : NCMAX;
        return (std::size_t) ncm * (nu * U32_STRIDE + nu * sizeof(float));
    }
    return (std::size_t) NCMAX * ((std::size_t) n_embd + 4 * nu);
}
// Keep 2-arg signature for tools/iq_gu_sm60_check.cu compatibility if called directly
inline std::size_t smem_bytes(int64_t n_embd, int es = 1) {
    return (std::size_t) NCMAX * ((std::size_t) es * n_embd + 4 * (std::size_t) (n_embd / 32));
}

__device__ __forceinline__ uint32_t ld4(const uint8_t* p) {
    const uint32_t* q = (const uint32_t*) ((uintptr_t) p & ~(uintptr_t) 3);
    const uint32_t sh = ((uint32_t) (uintptr_t) p & 2u) * 8u;
    return __funnelshift_r(__ldg(q), __ldg(q + (sh ? 1 : 0)), sh);
}
__device__ __forceinline__ void ld8(const uint8_t* p, uint32_t& w0, uint32_t& w1) {
    const uint32_t* q = (const uint32_t*) ((uintptr_t) p & ~(uintptr_t) 3);
    const uint32_t sh = ((uint32_t) (uintptr_t) p & 2u) * 8u;
    const uint32_t a = __ldg(q), b = __ldg(q + 1), c = __ldg(q + (sh ? 2 : 1));
    w0 = __funnelshift_r(a, b, sh);
    w1 = __funnelshift_r(b, c, sh);
}
__device__ __forceinline__ float ld_d(const uint8_t* p) {
    return __half2float(__ushort_as_half(__ldg((const unsigned short*) p)));
}
__device__ __forceinline__ uint32_t ld1(const uint8_t* p) { return __ldg(p); }
__device__ __forceinline__ uint32_t sgn_u32(uint32_t g, uint32_t m) { return (g ^ m) + (m & 0x01010101u); }
__device__ __forceinline__ int sgn(uint32_t g, uint32_t m) { return (int) sgn_u32(g, m); }

template<int TG> __device__ __forceinline__ const uint32_t* grid_src();
template<> __device__ __forceinline__ const uint32_t* grid_src<18>() { return (const uint32_t*) iq3xxs_grid; }
template<> __device__ __forceinline__ const uint32_t* grid_src<21>() { return (const uint32_t*) iq3s_grid; }
template<> __device__ __forceinline__ const uint32_t* grid_src<22>() { return (const uint32_t*) iq2s_grid; }
template<> __device__ __forceinline__ const uint32_t* grid_src<23>() { return nullptr; }
template<> __device__ __forceinline__ const uint32_t* grid_src<42>() { return nullptr; }

// Compact int8 decode for IQ3_XXS (18) and Q2_0 (42) (4 blocks/SM)
template<int TG>
__device__ __forceinline__ void decode_i8(const uint8_t* B, int ib, const uint32_t* sgrid, const uint2* smask,
                                          int (&w)[8], int& ls0, int& ls1, float& d) {
    if constexpr (TG == 42) {
        d = ld_d(B);
        ls0 = ls1 = 1;
        uint32_t q[2];
        ld8(B + 2 + 8 * ib, q[0], q[1]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t h = (q[j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, h);
            const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, h >> 2);
            w[2 * j] = (int) __byte_perm(qe, qo, 0x5140);
            w[2 * j + 1] = (int) __byte_perm(qe, qo, 0x7362);
        }
    } else {   // IQ3_XXS (18)
        d = 0.25f * ld_d(B);
        uint32_t q[2];
        ld8(B + 2 + 8 * ib, q[0], q[1]);
        const uint32_t aux = ld4(B + 66 + 4 * ib);
        ls0 = ls1 = 2 * (int) (aux >> 28) + 1;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 m = smask[(aux >> (7 * l)) & 127u];
            const uint32_t i0 = (q[l >> 1] >> (16 * (l & 1))) & 255u, i1 = (q[l >> 1] >> (16 * (l & 1) + 8)) & 255u;
            w[2 * l] = sgn(sgrid[i0], m.x);
            w[2 * l + 1] = sgn(sgrid[i1], m.y);
        }
    }
}

// High-occupancy int8 kernel (for IQ3_XXS and Q2_0)
template<int TG, int TPR, bool FUSED>
__global__ void __launch_bounds__(THREADS) kernel_i8(const unsigned long long* __restrict__ grp_ptr,
                                                     const int32_t* __restrict__ grp_start,
                                                     const int32_t* __restrict__ n_groups,
                                                     const int32_t* __restrict__ ent_tok,
                                                     const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                     block_q8_1* __restrict__ hq, float* __restrict__ gate,
                                                     float* __restrict__ up) {
    constexpr bool TAB = TG != 42;
    constexpr int GW = TAB ? F60<TG>::ngrid : 1;
    constexpr int RPP = THREADS / TPR;
    __shared__ uint32_t sgrid[GW];
    __shared__ uint2 smask[TAB ? 256 : 1];
    __shared__ float res[NCMAX][2 * RH];
    extern __shared__ int4 iqgu60_sx_i8[];
    int* sx_raw = (int*) iqgu60_sx_i8;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (TAB) {
        const uint32_t* gs = grid_src<TG>();
        for (int i = tid; i < GW; i += THREADS) sgrid[i] = gs[i];
        uint32_t s = (uint32_t) tid;
        if (TG == 18) s = (s & 127u) | ((uint32_t) (__popc(s & 127u) & 1) << 7);
        uint32_t mx = 0, my = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mx |= ((s >> k) & 1u) * (0xFFu << (8 * k));
            my |= ((s >> (k + 4)) & 1u) * (0xFFu << (8 * k));
        }
        smask[tid] = make_uint2(mx, my);
    }
    const int n_embd = (int) L.n_embd, xb = n_embd / 32, nu = xb, hb = (int) (L.n_ff / 32);
    int8_t* sx = (int8_t*) sx_raw;
    float* sd = (float*) (sx_raw + NCMAX * (n_embd / 4));
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int r0 = blockIdx.x * RH;
    const int li = tid % TPR, rl = tid / TPR;
    for (int c0 = e0; c0 < e1; c0 += NCMAX) {
        const int cn = min(NCMAX, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = (const int*) (xq + (std::size_t) ent_tok[c0 + j] * xb);
            int* dst = sx_raw + j * (n_embd / 4);
            for (int i = tid; i < xb * 8; i += THREADS) dst[i] = src[(i >> 3) * 9 + 1 + (i & 7)];
            for (int i = tid; i < xb; i += THREADS) sd[j * xb + i] = __low2float(xq[(std::size_t) ent_tok[c0 + j] * xb + i].ds);
        }
        __syncthreads();
        auto pass = [&](auto ntc) {
            constexpr int NC = decltype(ntc)::value;
#pragma unroll 1
            for (int p = 0; p < 2 * RH / RPP; ++p) {
                const int i = p * RPP + rl;
                const uint8_t* row = blob + (i < RH ? (std::size_t) 0 : L.up_off) + (std::size_t) (r0 + (i & (RH - 1))) * L.gu_row;
                float acc[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
#pragma unroll 2
                for (int u = li; u < nu; u += TPR) {
                    int w[8], ls0, ls1;
                    float d;
                    decode_i8<TG>(row + (std::size_t) (u / UPB<TG>::v) * F60<TG>::bytes, u % UPB<TG>::v, sgrid, smask, w, ls0, ls1, d);
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const int4* a = (const int4*) (sx + j * n_embd + 32 * u);
                        const int4 a0 = a[0], a1 = a[1];
                        int s0 = STRATA_DP4A(w[0], a0.x, 0);
                        s0 = STRATA_DP4A(w[1], a0.y, s0);
                        s0 = STRATA_DP4A(w[2], a0.z, s0);
                        s0 = STRATA_DP4A(w[3], a0.w, s0);
                        int s1 = STRATA_DP4A(w[4], a1.x, 0);
                        s1 = STRATA_DP4A(w[5], a1.y, s1);
                        s1 = STRATA_DP4A(w[6], a1.z, s1);
                        s1 = STRATA_DP4A(w[7], a1.w, s1);
                        acc[j] += (float) (s0 * ls0 + s1 * ls1) * (d * sd[j * xb + u]);
                    }
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    float v = acc[j];
#pragma unroll
                    for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
                    if (li == 0) res[j][i] = v;
                }
            }
        };
        switch (cn) {
            case 1: pass(std::integral_constant<int, 1>{}); break;
            case 2: pass(std::integral_constant<int, 2>{}); break;
            case 3: pass(std::integral_constant<int, 3>{}); break;
            default: pass(std::integral_constant<int, 4>{}); break;
        }
        __syncthreads();
        if (warp < cn) {
            const float gg = res[warp][lane], uu = res[warp][RH + lane];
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
                block_q8_1* y = hq + (std::size_t) (c0 + warp) * hb + blockIdx.x;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(dq, sum);
            } else {
                gate[(std::size_t) (c0 + warp) * L.n_ff + r0 + lane] = gg;
                up[(std::size_t) (c0 + warp) * L.n_ff + r0 + lane] = uu;
            }
        }
    }
}

// Padded s16x2 + full-rate XMAD kernel (for IQ3_XXS, IQ2_S, IQ3_S, IQ4_XS)
template<int TG, int TPR, bool FUSED>
__global__ void __launch_bounds__(THREADS, 2) kernel_xmad(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ ent_tok,
                                                          const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                          block_q8_1* __restrict__ hq, float* __restrict__ gate,
                                                          float* __restrict__ up) {
    constexpr bool HAS_MASK = (TG == 18 || TG == 21 || TG == 22);
    constexpr int GW = HAS_MASK ? F60<TG>::ngrid * (TG == 22 ? 2 : 1) : 1;
    constexpr int NCM = (TG == 22) ? 3 : NCMAX;
    constexpr int RPP = THREADS / TPR;
    __shared__ uint32_t sgrid[GW];
    __shared__ uint2 smask[HAS_MASK ? 256 : 1];
    __shared__ float res[NCM][2 * RH];
    extern __shared__ int4 iqgu60_sx_xmad[];
    uint8_t* sx_base = reinterpret_cast<uint8_t*>(iqgu60_sx_xmad);

    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (HAS_MASK) {
        const uint32_t* gs = grid_src<TG>();
        for (int i = tid; i < GW; i += THREADS) sgrid[i] = gs[i];
        uint32_t s = (uint32_t) tid;
        if constexpr (TG == 18) s = (s & 127u) | ((uint32_t) (__popc(s & 127u) & 1) << 7);
        uint32_t mx = 0, my = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mx |= ((s >> k) & 1u) * (0xFFu << (8 * k));
            my |= ((s >> (k + 4)) & 1u) * (0xFFu << (8 * k));
        }
        smask[tid] = make_uint2(mx, my);
    }
    const int n_embd = (int) L.n_embd, xb = n_embd / 32, nu = xb, hb = (int) (L.n_ff / 32);
    const std::size_t col_stride = (std::size_t) nu * U32_STRIDE;
    float* sd = reinterpret_cast<float*>(sx_base + (std::size_t) NCM * col_stride);
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int r0 = blockIdx.x * RH;
    const int li = tid % TPR, rl = tid / TPR;

    for (int c0 = e0; c0 < e1; c0 += NCM) {
        const int cn = min(NCM, e1 - c0);
        __syncthreads();
        for (int idx = tid; idx < cn * xb; idx += THREADS) {
            const int j = idx / xb, b = idx % xb;
            const block_q8_1* src_b = xq + (std::size_t) ent_tok[c0 + j] * xb + b;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(src_b->qs);
            uint4* dst4 = reinterpret_cast<uint4*>(sx_base + (std::size_t) j * col_stride + (std::size_t) b * U32_STRIDE);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v0 = src[2 * i], v1 = src[2 * i + 1];
                dst4[i] = make_uint4(s8_even_to_s16x2(v0), s8_odd_to_s16x2(v0),
                                     s8_even_to_s16x2(v1), s8_odd_to_s16x2(v1));
            }
            sd[j * xb + b] = __low2float(src_b->ds);
        }
        __syncthreads();

        auto pass = [&](auto ntc) {
            constexpr int NC = decltype(ntc)::value;
#pragma unroll 1
            for (int p = 0; p < 2 * RH / RPP; ++p) {
                const int i = p * RPP + rl;
                const uint8_t* row = blob + (i < RH ? (std::size_t) 0 : L.up_off) + (std::size_t) (r0 + (i & (RH - 1))) * L.gu_row;
                float acc[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
                for (int u = li; u < nu; u += TPR) {
                    const uint8_t* B = row + (std::size_t) (u / 8) * F60<TG>::bytes;
                    const int ib = u & 7;
                    const int u_off = u * U32_STRIDE;
                    if constexpr (TG == 22) {   // IQ2_S
                        const float d = 0.125f * ld_d(B);
                        const uint32_t qs = ld4(B + 2 + 4 * ib), sg = ld4(B + 34 + 4 * ib);
                        const uint32_t qh = ld1(B + 66 + ib), sc = ld1(B + 74 + ib);
                        const int ls0 = 2 * int(sc & 15u) + 1, ls1 = 2 * int(sc >> 4) + 1;
                        const uint2* g2 = reinterpret_cast<const uint2*>(sgrid);
                        int s0[NC], s1[NC];
#pragma unroll
                        for (int j = 0; j < NC; ++j) { s0[j] = 0; s1[j] = 0; }
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint2 m = smask[(sg >> (8 * l)) & 255u];
                            const uint2 g = g2[((qs >> (8 * l)) & 255u) | (((qh >> (2 * l)) & 3u) << 8)];
                            const uint32_t v0 = sgn_u32(g.x, m.x), v1 = sgn_u32(g.y, m.y);
                            const uint32_t w0 = s8_even_to_s16x2(v0), w1 = s8_odd_to_s16x2(v0);
                            const uint32_t w2 = s8_even_to_s16x2(v1), w3 = s8_odd_to_s16x2(v1);
                            const int off = u_off + l * 16;
#pragma unroll
                            for (int j = 0; j < NC; ++j) {
                                const uint4 xv = *reinterpret_cast<const uint4*>(sx_base + (std::size_t) j * col_stride + off);
                                if (l < 2) s0[j] = xmad4(w0, w1, w2, w3, xv, s0[j]);
                                else       s1[j] = xmad4(w0, w1, w2, w3, xv, s1[j]);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NC; ++j)
                            acc[j] = fmaf(d * sd[j * xb + u], float(s0[j] * ls0 + s1[j] * ls1), acc[j]);
                    } else if constexpr (TG == 18) {   // IQ3_XXS
                        const float d = 0.25f * ld_d(B);
                        uint32_t q[2];
                        ld8(B + 2 + 8 * ib, q[0], q[1]);
                        const uint32_t aux = ld4(B + 66 + 4 * ib);
                        const float dls = d * float(2 * int(aux >> 28) + 1);
                        int s[NC];
#pragma unroll
                        for (int j = 0; j < NC; ++j) s[j] = 0;
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint2 m = smask[(aux >> (7 * l)) & 127u];
                            const uint32_t i0 = (q[l >> 1] >> (16 * (l & 1))) & 255u;
                            const uint32_t i1 = (q[l >> 1] >> (16 * (l & 1) + 8)) & 255u;
                            const uint32_t v0 = sgn_u32(sgrid[i0], m.x), v1 = sgn_u32(sgrid[i1], m.y);
                            const uint32_t w0 = s8_even_to_s16x2(v0), w1 = s8_odd_to_s16x2(v0);
                            const uint32_t w2 = s8_even_to_s16x2(v1), w3 = s8_odd_to_s16x2(v1);
                            const int off = u_off + l * 16;
#pragma unroll
                            for (int j = 0; j < NC; ++j) {
                                const uint4 xv = *reinterpret_cast<const uint4*>(sx_base + (std::size_t) j * col_stride + off);
                                s[j] = xmad4(w0, w1, w2, w3, xv, s[j]);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NC; ++j) acc[j] = fmaf(dls * sd[j * xb + u], float(s[j]), acc[j]);
                    } else if constexpr (TG == 21) {   // IQ3_S
                        const float d = ld_d(B);
                        uint32_t q[2];
                        ld8(B + 2 + 8 * ib, q[0], q[1]);
                        const uint32_t qh = ld1(B + 66 + ib), sg = ld4(B + 74 + 4 * ib), sc = ld1(B + 106 + (ib >> 1));
                        const float dls = d * float(1 + 2 * int((sc >> (4 * (ib & 1))) & 15u));
                        int s[NC];
#pragma unroll
                        for (int j = 0; j < NC; ++j) s[j] = 0;
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint2 m = smask[(sg >> (8 * l)) & 255u];
                            const uint32_t i0 = ((q[l >> 1] >> (16 * (l & 1))) & 255u) | (((qh >> (2 * l)) & 1u) << 8);
                            const uint32_t i1 = ((q[l >> 1] >> (16 * (l & 1) + 8)) & 255u) | (((qh >> (2 * l + 1)) & 1u) << 8);
                            const uint32_t v0 = sgn_u32(sgrid[i0], m.x), v1 = sgn_u32(sgrid[i1], m.y);
                            const uint32_t w0 = s8_even_to_s16x2(v0), w1 = s8_odd_to_s16x2(v0);
                            const uint32_t w2 = s8_even_to_s16x2(v1), w3 = s8_odd_to_s16x2(v1);
                            const int off = u_off + l * 16;
#pragma unroll
                            for (int j = 0; j < NC; ++j) {
                                const uint4 xv = *reinterpret_cast<const uint4*>(sx_base + (std::size_t) j * col_stride + off);
                                s[j] = xmad4(w0, w1, w2, w3, xv, s[j]);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NC; ++j) acc[j] = fmaf(dls * sd[j * xb + u], float(s[j]), acc[j]);
                    } else {   // TG == 23: IQ4_XS
                        const uint2 hdr = __ldg(reinterpret_cast<const uint2*>(B));
                        const float d = __half2float(__ushort_as_half(uint16_t(hdr.x & 0xFFFFu)));
                        const uint32_t sh = hdr.x >> 16;
                        const int ls = int(((hdr.y >> (8 * (ib >> 1) + 4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
                        const float dls = d * float(ls);
                        const uint2 q0 = __ldg(reinterpret_cast<const uint2*>(B + 8 + 16 * ib));
                        const uint2 q1 = __ldg(reinterpret_cast<const uint2*>(B + 8 + 16 * ib + 8));
                        const uint32_t qs[4] = {q0.x, q0.y, q1.x, q1.y};
                        int s[NC];
#pragma unroll
                        for (int j = 0; j < NC; ++j) s[j] = 0;
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            uint32_t t0, t1;
                            iq4nl_raw(qs[l], t0, t1);
                            const uint32_t a0 = prmt(t0, t1, 0xC480u), a1 = prmt(t0, t1, 0xE6A2u);
                            const uint32_t b0 = prmt(t0, t1, 0xD591u), b1 = prmt(t0, t1, 0xF7B3u);
                            const int off0 = u_off + l * 8, off1 = off0 + 32;
#pragma unroll
                            for (int j = 0; j < NC; ++j) {
                                const uint8_t* col_p = sx_base + (std::size_t) j * col_stride;
                                const uint2 x0 = *reinterpret_cast<const uint2*>(col_p + off0);
                                const uint2 x1 = *reinterpret_cast<const uint2*>(col_p + off1);
                                s[j] = xmad2(a0, x0.x, s[j]);
                                s[j] = xmad2(a1, x0.y, s[j]);
                                s[j] = xmad2(b0, x1.x, s[j]);
                                s[j] = xmad2(b1, x1.y, s[j]);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NC; ++j) acc[j] = fmaf(dls * sd[j * xb + u], float(s[j]), acc[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    float v = acc[j];
#pragma unroll
                    for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
                    if (li == 0) res[j][i] = v;
                }
            }
        };
        switch (cn) {
            case 1: pass(std::integral_constant<int, 1>{}); break;
            case 2: pass(std::integral_constant<int, 2>{}); break;
            case 3: pass(std::integral_constant<int, 3>{}); break;
            default: if constexpr (NCM >= 4) pass(std::integral_constant<int, 4>{}); break;
        }
        __syncthreads();
        if (warp < cn) {
            const float gg = res[warp][lane], uu = res[warp][RH + lane];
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
                block_q8_1* y = hq + (std::size_t) (c0 + warp) * hb + blockIdx.x;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(dq, sum);
            } else {
                gate[(std::size_t) (c0 + warp) * L.n_ff + r0 + lane] = gg;
                up[(std::size_t) (c0 + warp) * L.n_ff + r0 + lane] = uu;
            }
        }
    }
}

template<bool FUSED>
inline void launch(const NativeExpertLayout& L, long long cap_groups, cudaStream_t s, const unsigned long long* grp_ptr,
                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* xq,
                   block_q8_1* hq, float* gate = nullptr, float* up = nullptr) {
    const dim3 grid((unsigned) (L.n_ff / RH), (unsigned) cap_groups);
    const std::size_t sh = smem_bytes_for(L.n_embd, L.gu_type);
    const bool t16 = tpr() == 16;
    switch (L.gu_type) {
        case 18:
            if (iq3xxs_xmad_on()) {
                if (t16) kernel_xmad<18, 16, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
                else     kernel_xmad<18, 8, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            } else {
                if (t16) kernel_i8<18, 16, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
                else     kernel_i8<18, 8, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            }
            break;
        case 42:
            if (t16) kernel_i8<42, 16, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            else     kernel_i8<42, 8, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            break;
        case 21:
            if (t16) kernel_xmad<21, 16, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            else     kernel_xmad<21, 8, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            break;
        case 23:
            if (t16) kernel_xmad<23, 16, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            else     kernel_xmad<23, 8, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            break;
        default:
            if (t16) kernel_xmad<22, 16, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            else     kernel_xmad<22, 8, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            break;
    }
}

// ---- Routed Expert Down Projection (padded s16x2 + XMAD, DTPR=4 -> 5 units/lane for n_ff=640):
// Covers BOTH Q2_0 (type 42, 9 layers) AND IQ4_NL (type 20, 39 layers)!
constexpr int DTPR = 4;
constexpr int DRB = 128;

inline bool q2_down_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_Q2_DOWN_SM60");
        const bool yes = e && e[0] == '1' && e[1] == '\0';
        if (yes) std::fprintf(stderr, "strata q2 down sm60: Q2_0 expert down on the Pascal XMAD kernel (STRATA_Q2_DOWN_SM60=1)\n");
        return yes;
    }();
    return v;
}

inline bool down_takes(const NativeExpertLayout& L) {
    if (L.had_block > 0 || L.n_ff > 4096 || L.d_row % 2 != 0 || L.down_off % 2 != 0) return false;
    if (L.d_type == 42) return L.n_ff % 64 == 0;
    if (L.d_type == 20) return L.n_ff % 32 == 0;
    return false;
}
inline bool down_use(const NativeExpertLayout& L) {
    if (!down_takes(L)) return false;
    return L.d_type == 42 ? q2_down_on() : nl_down_cuda();
}

inline std::size_t down_smem_bytes(int64_t n_ff) {
    const std::size_t nu = (std::size_t) (n_ff / 32);
    return (std::size_t) NCMAX * (nu * U32_STRIDE + nu * sizeof(float));
}

template<int TD>
__global__ void __launch_bounds__(THREADS, 4) down_kernel_xmad(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_dst,
                                                               const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                               float* __restrict__ out) {
    constexpr int RPP = THREADS / DTPR;
    extern __shared__ int4 q2d60_sx[];
    uint8_t* sx_base = reinterpret_cast<uint8_t*>(q2d60_sx);
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int tid = threadIdx.x;
    const int n_ff = (int) L.n_ff, hb = n_ff / 32, nrow = (int) L.n_embd;
    const std::size_t col_stride = (std::size_t) hb * U32_STRIDE;
    float* sd = reinterpret_cast<float*>(sx_base + (std::size_t) NCMAX * col_stride);
    const uint8_t* blob = (const uint8_t*) grp_ptr[g] + L.down_off;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int li = tid % DTPR, rl = tid / DTPR;

    for (int c0 = e0; c0 < e1; c0 += NCMAX) {
        const int cn = min(NCMAX, e1 - c0);
        __syncthreads();
        for (int idx = tid; idx < cn * hb; idx += THREADS) {
            const int j = idx / hb, b = idx % hb;
            const block_q8_1* hx = hq + (std::size_t) (c0 + j) * hb + b;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(hx->qs);
            uint4* dst4 = reinterpret_cast<uint4*>(sx_base + (std::size_t) j * col_stride + (std::size_t) b * U32_STRIDE);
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
                const int r = blockIdx.x * DRB + p * RPP + rl;
                const bool live = r < nrow;
                const uint8_t* row = blob + (std::size_t) (live ? r : 0) * L.d_row;
                float acc[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
                for (int u = li; u < hb; u += DTPR) {
                    const int u_off = u * U32_STRIDE;
                    int s[NC];
#pragma unroll
                    for (int j = 0; j < NC; ++j) s[j] = 0;
                    float d;
                    if constexpr (TD == 42) {
                        const uint8_t* B = row + (std::size_t) (u >> 1) * 18;
                        d = ld_d(B);
                        uint32_t q[2];
                        ld8(B + 2 + 8 * (u & 1), q[0], q[1]);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t h = (q[l >> 1] >> (16 * (l & 1))) & 0xFFFFu;
                            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, h);
                            const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, h >> 2);
                            const uint32_t w0 = prmt(qe, 0u, 0x9180u);
                            const uint32_t w1 = prmt(qo, 0u, 0x9180u);
                            const uint32_t w2 = prmt(qe, 0u, 0xB3A2u);
                            const uint32_t w3 = prmt(qo, 0u, 0xB3A2u);
                            const int off = u_off + l * 16;
#pragma unroll
                            for (int j = 0; j < NC; ++j) {
                                const uint4 xv = *reinterpret_cast<const uint4*>(sx_base + (std::size_t) j * col_stride + off);
                                s[j] = xmad4(w0, w1, w2, w3, xv, s[j]);
                            }
                        }
                    } else {   // TD == 20: IQ4_NL
                        const uint8_t* B = row + (std::size_t) u * 18;
                        d = ld_d(B);
                        uint32_t q[4];
                        ld8(B + 2, q[0], q[1]);
                        ld8(B + 10, q[2], q[3]);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            uint32_t t0, t1;
                            iq4nl_raw(q[l], t0, t1);
                            const uint32_t a0 = prmt(t0, t1, 0xC480u), a1 = prmt(t0, t1, 0xE6A2u);
                            const uint32_t b0 = prmt(t0, t1, 0xD591u), b1 = prmt(t0, t1, 0xF7B3u);
                            const int off0 = u_off + l * 8, off1 = off0 + 32;
#pragma unroll
                            for (int j = 0; j < NC; ++j) {
                                const uint8_t* col_p = sx_base + (std::size_t) j * col_stride;
                                const uint2 x0 = *reinterpret_cast<const uint2*>(col_p + off0);
                                const uint2 x1 = *reinterpret_cast<const uint2*>(col_p + off1);
                                s[j] = xmad2(a0, x0.x, s[j]);
                                s[j] = xmad2(a1, x0.y, s[j]);
                                s[j] = xmad2(b0, x1.x, s[j]);
                                s[j] = xmad2(b1, x1.y, s[j]);
                            }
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
                    if (li == 0 && live) out[(std::size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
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
                        const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                        const int32_t* ent_dst, const block_q8_1* hq, float* out) {
    const dim3 grid((unsigned) ((L.n_embd + DRB - 1) / DRB), (unsigned) cap_groups);
    if (L.d_type == 42)
        down_kernel_xmad<42><<<grid, THREADS, down_smem_bytes(L.n_ff), s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else
        down_kernel_xmad<20><<<grid, THREADS, down_smem_bytes(L.n_ff), s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}

}  // namespace iqgu60
