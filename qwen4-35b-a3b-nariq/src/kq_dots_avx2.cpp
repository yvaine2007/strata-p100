// kq_dots_avx2.cpp - see kq_dots_avx2.hpp.  Written from FORMAT-SPEC (Q4_K, Q5_1, Q8_0, Q8_K, Q8_1 layouts) and the float composition measured on the
// single-token Avx2 dots of the quant layer (tests/clean_p2/probe_*.cpp, model_*.cpp):
//   * the integer part of a block is exact, in 8 int32 lanes (lane l = elements 4l .. 4l+3 of each 32-element group, scales applied inside the lane);
//   * acc[l] += fma(D, float(lane l)) per block with D = float(d_w) * d_a, blocks in order; the 8 lanes are added as ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7));
//   * Q4_K: min lanes (sub-block pairs) accumulated the same way with dm = float(dmin) * d_a, and the result is the sum minus their tree (k0+k2)+(k1+k3);
//   * Q5_1: the min part sum_b m_w * s_a (sequential float), added to the lane sum; Q8_0: the sign of a weight moves onto the activation (-128 wraps).
#include "kq_dots_avx2.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::kernels::cpu::kqd {

static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q6_K) == 210 && sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34 && sizeof(block_q8_K) == 292 && sizeof(block_q8_1) == 36,
              "block layouts of the format spec");

namespace {

#if defined(_MSC_VER)
inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h))); }
#else
inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
#endif

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t ld16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline float ldf(const uint8_t* p) { float v; std::memcpy(&v, p, 4); return v; }
inline __m256i ld256(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}
// the four min lanes sit in the even lanes: (k0 + k2) + (k1 + k3)
inline float tree4_even(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehl_ps(a, a)));
}
inline __m256i madd_group(__m256i u8, __m256i s8, __m256i scale16) { return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), scale16); }
inline __m256 acc_step(__m256 acc, float D, __m256i lanes) { return _mm256_fmadd_ps(_mm256_set1_ps(D), _mm256_cvtepi32_ps(lanes), acc); }

}  // namespace

// ============================================================================================================================================
// Q4_K x Q8_K
// ============================================================================================================================================
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    __m256 acc[8], accm[8];
    for (int t = 0; t < nt; ++t) acc[t] = accm[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 144;
        // 6-bit scales and mins (12 bytes): sc32[j] = scale j in both halves of a 32-bit word, mm = the mins as 32-bit words
        const uint32_t u0 = ld32(xb + 4), u1 = ld32(xb + 8), u2 = ld32(xb + 12);
        const uint32_t sc_lo = u0 & 0x3f3f3f3fu, m_lo = u1 & 0x3f3f3f3fu;
        const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
        const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
        const __m256i scd = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
        alignas(32) uint32_t sc32[8];
        _mm256_store_si256((__m256i*)sc32, _mm256_or_si256(scd, _mm256_slli_epi32(scd, 16)));
        const __m256i mm = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32))));
        // the weights' nibbles, unpacked once for all tokens: sub-block 2g from the low and 2g + 1 from the high nibbles of qs[32g .. 32g+31]
        __m256i w[8];
        for (int g = 0; g < 4; ++g) {
            const __m256i q = ld256(xb + 16 + 32 * g);
            w[2 * g] = _mm256_and_si256(q, lowmask);
            w[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);
        }
        const float dw = h2f(ld16(xb)), dmin = h2f(ld16(xb + 2));
        for (int t = 0; t < nt; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 292;
            const float da = ldf(yb);
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            for (int g = 0; g < 4; ++g) {
                s0 = _mm256_add_epi32(s0, madd_group(w[2 * g], ld256(yb + 4 + 64 * g), _mm256_set1_epi32((int)sc32[2 * g])));
                s1 = _mm256_add_epi32(s1, madd_group(w[2 * g + 1], ld256(yb + 4 + 64 * g + 32), _mm256_set1_epi32((int)sc32[2 * g + 1])));
            }
            acc[t] = acc_step(acc[t], dw * da, _mm256_add_epi32(s0, s1));
            // min lanes: m_j * (bsums[2j] + bsums[2j+1]) with the pair added as 16-bit integers; lane k = j = 2k and 2k + 1 added
            const __m256i bs = ld256(yb + 260);
            const __m256i p = _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), mm);
            const __m256i v = _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
            accm[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * da), _mm256_cvtepi32_ps(v), accm[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = tree8(acc[t]) - tree4_even(accm[t]);
}

// ============================================================================================================================================
// Q6_K x Q8_K : 210-byte blocks (ql[128], qh[64], scales[16] int8, d half), bit-identical to dot_q6_K_q8_K_opt
// ============================================================================================================================================
void q6k_dot(const block_q6_K* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2,
                                         1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    __m256 acc[8];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 210;
        if (i + 2 < nb) {
            _mm_prefetch((const char*)(xb + 2 * 210), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 2 * 210 + 64), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 2 * 210 + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 2 * 210 + 192), _MM_HINT_T0);
        }
        const uint8_t* ql = xb;
        const uint8_t* qh = xb + 128;
        const __m256i sc16v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb + 192)));
        __m256i w[8], scv[8];
        for (int h = 0; h < 2; ++h) {
            const __m256i a = ld256(ql + 64 * h);
            const __m256i b = ld256(ql + 64 * h + 32);
            const __m256i hb = ld256(qh + 32 * h);
            w[4 * h + 0] = _mm256_or_si256(_mm256_and_si256(a, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 4), hmask));
            w[4 * h + 1] = _mm256_or_si256(_mm256_and_si256(b, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 2), hmask));
            w[4 * h + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), lowmask), _mm256_and_si256(hb, hmask));
            w[4 * h + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb, 2), hmask));
            const __m128i sh128 = (h == 0) ? _mm256_castsi256_si128(sc16v) : _mm256_extracti128_si256(sc16v, 1);
            scv[4 * h + 0] = _mm256_shuffle_epi8(_mm256_broadcastd_epi32(sh128), pick);
            scv[4 * h + 1] = _mm256_shuffle_epi8(_mm256_broadcastd_epi32(_mm_srli_si128(sh128, 4)), pick);
            scv[4 * h + 2] = _mm256_shuffle_epi8(_mm256_broadcastd_epi32(_mm_srli_si128(sh128, 8)), pick);
            scv[4 * h + 3] = _mm256_shuffle_epi8(_mm256_broadcastd_epi32(_mm_srli_si128(sh128, 12)), pick);
        }
        const float dw = h2f(ld16(xb + 208));
        for (int t = 0; t < nt; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 292;
            const float da = ldf(yb);
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            for (int h = 0; h < 2; ++h) {
                const uint8_t* aq = yb + 4 + 128 * h;
                s0 = _mm256_add_epi32(s0, madd_group(w[4 * h + 0], ld256(aq),      scv[4 * h + 0]));
                s1 = _mm256_add_epi32(s1, madd_group(w[4 * h + 1], ld256(aq + 32), scv[4 * h + 1]));
                s0 = _mm256_add_epi32(s0, madd_group(w[4 * h + 2], ld256(aq + 64), scv[4 * h + 2]));
                s1 = _mm256_add_epi32(s1, madd_group(w[4 * h + 3], ld256(aq + 96), scv[4 * h + 3]));
            }
            const __m256i bias = _mm256_madd_epi16(ld256(yb + 260), sc16v);
            const __m256i lanes = _mm256_sub_epi32(_mm256_add_epi32(s0, s1), _mm256_slli_epi32(bias, 5));
            acc[t] = acc_step(acc[t], dw * da, lanes);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = tree8(acc[t]);
}

// ============================================================================================================================================
// Q5_1 x Q8_1 : 24-byte weight blocks (d, m, qh[4], qs[16]) against 36-byte activation blocks (d, s, qs[32])
// ============================================================================================================================================
void q5_1_dot_nt(const block_q5_1* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i bitsel = _mm256_set1_epi64x((long long)0x8040201008040201ull);   // bit (k mod 8) in byte k
    const __m256i pick = _mm256_set_epi64x(0x0303030303030303ll, 0x0202020202020202ll, 0x0101010101010101ll, 0x0000000000000000ll);   // byte k of the 32-bit mask -> element k
    const __m256i ones = _mm256_set1_epi16(1);
    // the mask expansion needs, per element e, byte e / 8 of qh: lane 0 (elements 0..15) uses qh bytes 0, 1 and lane 1 (elements 16..31) bytes 2, 3
    const __m256i sel = _mm256_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    (void)pick;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int n = (nt - t0) < 4 ? (nt - t0) : 4;
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        float summs[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = xr + (size_t)i * 24;
            // element e (0..31): nibble of qs[e % 16] (low for e < 16, high otherwise) plus 16 * bit e of qh
            const __m128i raw = _mm_loadu_si128((const __m128i*)(xb + 8));
            const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lowmask);
            const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(xb + 4)), sel);
            const __m256i fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, bitsel), bitsel), _mm256_set1_epi8(0x10));
            const __m256i q5 = _mm256_or_si256(nib, fifth);
            const float dw = h2f(ld16(xb)), mw = h2f(ld16(xb + 2));
            for (int t = 0; t < n; ++t) {
                const uint8_t* yb = (const uint8_t*)act[t0 + t] + (size_t)i * 36;
                const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, ld256(yb + 4)), ones);
                acc[t] = acc_step(acc[t], dw * h2f(ld16(yb)), lanes);
                summs[t] += mw * h2f(ld16(yb + 2));
            }
        }
        for (int t = 0; t < n; ++t) res[t0 + t] = tree8(acc[t]) + summs[t];
    }
}

// ============================================================================================================================================
// Q8_0 x Q8_0 (bit-identical to dot_q8_0_q8_0_opt for every nt=1..8)
// ============================================================================================================================================
namespace {

constexpr int kQ8MaxT = 8;
constexpr int kQ8MaxNb = 128;   // up to n = 4096 (Q4-lite: n_embd=2048 -> nb=64, n_ff=512 -> nb=16)

// Interleaved L1-resident activation pack: a_qs[i * NT + t] (32B aligned), a_d[i * DSTR + t] (pre-converted float scales).
template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q8_0_pack_act(int nb, const void* const* act, __m256i* a_qs, float* a_d) {
    for (int i = 0; i < nb; ++i) {
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 34;
            _mm256_store_si256(a_qs + i * NT + t, ld256(yb + 2));
            a_d[i * DSTR + t] = h2f(ld16(yb));
        }
        for (int t = NT; t < DSTR; ++t) a_d[i * DSTR + t] = 0.0f;
    }
}

// Single row x NT tokens (reads weight row once, aligned L1D activations, vectorized scale mul -> memory-broadcast).
template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q8_0_row1_packed(const uint8_t* xr, int nb, const __m256i* a_qs, const float* a_d, float* res) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 34;
        if ((i & 1) == 0 && i + 8 < nb) _mm_prefetch((const char*)(xb + 8 * 34), _MM_HINT_T0);
        const __m256i w = ld256(xb + 2);
        const __m256i aw = _mm256_sign_epi8(w, w);
        const float dw = h2f(ld16(xb));
        const __m256i* y_i = a_qs + i * NT;
        const float* d_i = a_d + i * DSTR;
        if constexpr (NT >= 5) {
            alignas(32) float D[8];
            _mm256_store_ps(D, _mm256_mul_ps(_mm256_set1_ps(dw), _mm256_load_ps(d_i)));
            for (int t = 0; t < NT; ++t) {
                const __m256i sy = _mm256_sign_epi8(_mm256_load_si256(y_i + t), w);
                const __m256 dv = _mm256_broadcast_ss(D + t);
                acc[t] = _mm256_fmadd_ps(dv, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones)), acc[t]);
            }
        } else if constexpr (NT == 4) {
            alignas(16) float D[4];
            _mm_store_ps(D, _mm_mul_ps(_mm_set1_ps(dw), _mm_load_ps(d_i)));
            for (int t = 0; t < 4; ++t) {
                const __m256i sy = _mm256_sign_epi8(_mm256_load_si256(y_i + t), w);
                const __m256 dv = _mm256_broadcast_ss(D + t);
                acc[t] = _mm256_fmadd_ps(dv, _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones)), acc[t]);
            }
        } else {
            for (int t = 0; t < NT; ++t) {
                const __m256i sy = _mm256_sign_epi8(_mm256_load_si256(y_i + t), w);
                acc[t] = acc_step(acc[t], dw * d_i[t], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones));
            }
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]);
}

// Two rows x NT tokens (NT <= 4): shares activation loads y_i[t] and d_i[t] across 2 weight rows & hides 5-cycle Haswell FMA latency!
template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q8_0_row2_packed(const uint8_t* xr0, const uint8_t* xr1, int nb, const __m256i* a_qs, const float* a_d,
                             float* res0, float* res1) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb0 = xr0 + (size_t)i * 34;
        const uint8_t* xb1 = xr1 + (size_t)i * 34;
        if ((i & 1) == 0 && i + 8 < nb) {
            _mm_prefetch((const char*)(xb0 + 8 * 34), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb1 + 8 * 34), _MM_HINT_T0);
        }
        const __m256i w0 = ld256(xb0 + 2);
        const __m256i w1 = ld256(xb1 + 2);
        const __m256i aw0 = _mm256_sign_epi8(w0, w0);
        const __m256i aw1 = _mm256_sign_epi8(w1, w1);
        const float dw0 = h2f(ld16(xb0));
        const float dw1 = h2f(ld16(xb1));
        const __m256i* y_i = a_qs + i * NT;
        const float* d_i = a_d + i * DSTR;
        if constexpr (NT == 4) {
            alignas(16) float D0[4], D1[4];
            const __m128 dv = _mm_load_ps(d_i);
            _mm_store_ps(D0, _mm_mul_ps(_mm_set1_ps(dw0), dv));
            _mm_store_ps(D1, _mm_mul_ps(_mm_set1_ps(dw1), dv));
            for (int t = 0; t < 4; ++t) {
                const __m256i yv = _mm256_load_si256(y_i + t);
                const __m256i sy0 = _mm256_sign_epi8(yv, w0);
                const __m256i sy1 = _mm256_sign_epi8(yv, w1);
                acc0[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(D0 + t), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw0, sy0), ones)), acc0[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(D1 + t), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw1, sy1), ones)), acc1[t]);
            }
        } else {
            for (int t = 0; t < NT; ++t) {
                const __m256i yv = _mm256_load_si256(y_i + t);
                const float dy = d_i[t];
                const __m256i sy0 = _mm256_sign_epi8(yv, w0);
                const __m256i sy1 = _mm256_sign_epi8(yv, w1);
                acc0[t] = acc_step(acc0[t], dw0 * dy, _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, sy0), ones));
                acc1[t] = acc_step(acc1[t], dw1 * dy, _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, sy1), ones));
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = tree8(acc0[t]);
        res1[t] = tree8(acc1[t]);
    }
}

template<int NT>
inline void q8_0_gu_chunk(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, const void* const* act,
                          float* const* ff, int r0, int r1) {
    constexpr int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT));
    alignas(32) __m256i a_qs[kQ8MaxNb * NT];
    alignas(32) float a_d[kQ8MaxNb * DSTR];
    q8_0_pack_act<NT, DSTR>(nb, act, a_qs, a_d);
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t)r * gu_row;
        const uint8_t* ur = blob + up_off + (size_t)r * gu_row;
        if constexpr (NT <= 4) {
            q8_0_row2_packed<NT, DSTR>(gr, ur, nb, a_qs, a_d, g, u);
        } else {
            q8_0_row1_packed<NT, DSTR>(gr, nb, a_qs, a_d, g);
            q8_0_row1_packed<NT, DSTR>(ur, nb, a_qs, a_d, u);
        }
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template<int NT>
inline void q8_0_down_chunk(const uint8_t* w, size_t row_bytes, int nb, const void* const* act,
                            float* const* out, int r0, int r1) {
    constexpr int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT));
    alignas(32) __m256i a_qs[kQ8MaxNb * NT];
    alignas(32) float a_d[kQ8MaxNb * DSTR];
    q8_0_pack_act<NT, DSTR>(nb, act, a_qs, a_d);
    int r = r0;
    if constexpr (NT <= 4) {
        float s0[NT], s1[NT];
        for (; r + 1 < r1; r += 2) {
            const uint8_t* wr0 = w + (size_t)r * row_bytes;
            q8_0_row2_packed<NT, DSTR>(wr0, wr0 + row_bytes, nb, a_qs, a_d, s0, s1);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = s0[t];
                out[t][r + 1] = s1[t];
            }
        }
    }
    float s[NT];
    for (; r < r1; ++r) {
        q8_0_row1_packed<NT, DSTR>(w + (size_t)r * row_bytes, nb, a_qs, a_d, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

template<int NT>
inline void q8_0_dot_direct(const uint8_t* xr, int nb, const void* const* act, float* res) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 34;
        if ((i & 1) == 0 && i + 8 < nb) _mm_prefetch((const char*)(xb + 8 * 34), _MM_HINT_T0);
        const __m256i w = ld256(xb + 2);
        const __m256i aw = _mm256_sign_epi8(w, w);
        const float dw = h2f(ld16(xb));
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 34;
            const __m256i sy = _mm256_sign_epi8(ld256(yb + 2), w);
            acc[t] = acc_step(acc[t], dw * h2f(ld16(yb)), _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones));
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]);
}

}  // namespace

void q8_0_dot_nt(const block_q8_0* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    for (int t0 = 0; t0 < nt; t0 += kQ8MaxT) {
        const int n = (nt - t0) < kQ8MaxT ? (nt - t0) : kQ8MaxT;
        switch (n) {
            case 1: q8_0_dot_direct<1>(xr, nb, act + t0, res + t0); break;
            case 2: q8_0_dot_direct<2>(xr, nb, act + t0, res + t0); break;
            case 3: q8_0_dot_direct<3>(xr, nb, act + t0, res + t0); break;
            case 4: q8_0_dot_direct<4>(xr, nb, act + t0, res + t0); break;
            case 5: q8_0_dot_direct<5>(xr, nb, act + t0, res + t0); break;
            case 6: q8_0_dot_direct<6>(xr, nb, act + t0, res + t0); break;
            case 7: q8_0_dot_direct<7>(xr, nb, act + t0, res + t0); break;
            default: q8_0_dot_direct<8>(xr, nb, act + t0, res + t0); break;
        }
    }
}

void q8_0_gu_rows_avx2(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                       float* const* ff, int r0, int r1) {
    const int nb = n / QK8_0;
    if (nb > kQ8MaxNb) {
        for (int t0 = 0; t0 < nt; t0 += kQ8MaxT) {
            const int m = (nt - t0) < kQ8MaxT ? (nt - t0) : kQ8MaxT;
            float g[kQ8MaxT], u[kQ8MaxT];
            for (int r = r0; r < r1; ++r) {
                q8_0_dot_nt((const block_q8_0*)(blob + (size_t)r * gu_row), nb, act + t0, m, g);
                q8_0_dot_nt((const block_q8_0*)(blob + up_off + (size_t)r * gu_row), nb, act + t0, m, u);
                for (int t = 0; t < m; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += kQ8MaxT) {
        const int m = (nt - t0) < kQ8MaxT ? (nt - t0) : kQ8MaxT;
        switch (m) {
            case 1: q8_0_gu_chunk<1>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 2: q8_0_gu_chunk<2>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 3: q8_0_gu_chunk<3>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 4: q8_0_gu_chunk<4>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 5: q8_0_gu_chunk<5>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 6: q8_0_gu_chunk<6>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 7: q8_0_gu_chunk<7>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            default: q8_0_gu_chunk<8>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
        }
    }
}

void q8_0_rows_avx2(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1) {
    const int nb = n / QK8_0;
    if (nb > kQ8MaxNb) {
        for (int t0 = 0; t0 < nt; t0 += kQ8MaxT) {
            const int m = (nt - t0) < kQ8MaxT ? (nt - t0) : kQ8MaxT;
            float s[kQ8MaxT];
            for (int r = r0; r < r1; ++r) {
                q8_0_dot_nt((const block_q8_0*)(w + (size_t)r * row_bytes), nb, act + t0, m, s);
                for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += kQ8MaxT) {
        const int m = (nt - t0) < kQ8MaxT ? (nt - t0) : kQ8MaxT;
        switch (m) {
            case 1: q8_0_down_chunk<1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 2: q8_0_down_chunk<2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 3: q8_0_down_chunk<3>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 4: q8_0_down_chunk<4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 5: q8_0_down_chunk<5>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 6: q8_0_down_chunk<6>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 7: q8_0_down_chunk<7>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            default: q8_0_down_chunk<8>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
        }
    }
}

namespace {

constexpr int kQ6MaxT = 8;
constexpr int kQ6MaxNb = 16;  // up to n = 4096 (n_embd=2048 -> nb=8, n_ff=512 -> nb=2)

template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q6_k_pack_act(int nb, const void* const* act, __m256i* a_qs, __m256i* a_bsums, float* a_d) {
    for (int i = 0; i < nb; ++i) {
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 292;
            a_d[i * DSTR + t] = ldf(yb);
            for (int g = 0; g < 8; ++g) {
                _mm256_store_si256(a_qs + (i * 8 + g) * NT + t, ld256(yb + 4 + 32 * g));
            }
            _mm256_store_si256(a_bsums + i * NT + t, ld256(yb + 260));
        }
        for (int t = NT; t < DSTR; ++t) a_d[i * DSTR + t] = 0.0f;
    }
}

inline void q6_k_prefetch_row(const uint8_t* row) {
    _mm_prefetch((const char*)(row + 0),   _MM_HINT_T0);
    _mm_prefetch((const char*)(row + 64),  _MM_HINT_T0);
    _mm_prefetch((const char*)(row + 128), _MM_HINT_T0);
    _mm_prefetch((const char*)(row + 192), _MM_HINT_T0);
    _mm_prefetch((const char*)(row + 256), _MM_HINT_T0);
    _mm_prefetch((const char*)(row + 320), _MM_HINT_T0);
    _mm_prefetch((const char*)(row + 384), _MM_HINT_T0);
}

template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q6_k_row1_packed(const uint8_t* xr, int nb, const __m256i* a_qs, const __m256i* a_bsums,
                             const float* a_d, float* res) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2,
                                         1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    alignas(32) __m256 acc_mem[NT];
    for (int t = 0; t < NT; ++t) acc_mem[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 210;
        if (nb >= 4 && i + 2 < nb) {
            _mm_prefetch((const char*)(xb + 2 * 210 + 0),   _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 2 * 210 + 64),  _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 2 * 210 + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 2 * 210 + 192), _MM_HINT_T0);
        }
        const uint8_t* ql = xb;
        const uint8_t* qh = xb + 128;
        const __m256i sc16v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb + 192)));

        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();

        for (int h = 0; h < 2; ++h) {
            const __m256i a = ld256(ql + 64 * h);
            const __m256i b = ld256(ql + 64 * h + 32);
            const __m256i hb = ld256(qh + 32 * h);
            const __m128i sh128 = (h == 0) ? _mm256_castsi256_si128(sc16v) : _mm256_extracti128_si256(sc16v, 1);

            for (int k = 0; k < 4; ++k) {
                __m256i w;
                __m128i sh_k;
                if (k == 0) {
                    w = _mm256_or_si256(_mm256_and_si256(a, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 4), hmask));
                    sh_k = sh128;
                } else if (k == 1) {
                    w = _mm256_or_si256(_mm256_and_si256(b, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 2), hmask));
                    sh_k = _mm_srli_si128(sh128, 4);
                } else if (k == 2) {
                    w = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), lowmask), _mm256_and_si256(hb, hmask));
                    sh_k = _mm_srli_si128(sh128, 8);
                } else {
                    w = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb, 2), hmask));
                    sh_k = _mm_srli_si128(sh128, 12);
                }
                const __m256i scv = _mm256_shuffle_epi8(_mm256_broadcastd_epi32(sh_k), pick);
                const __m256i* q_g = a_qs + (i * 8 + 4 * h + k) * NT;
                for (int t = 0; t < NT; ++t) {
                    s[t] = _mm256_add_epi32(s[t], madd_group(w, _mm256_load_si256(q_g + t), scv));
                }
            }
        }

        const float dw = h2f(ld16(xb + 208));
        const __m256i* bs_i = a_bsums + i * NT;
        const float* d_i = a_d + i * DSTR;
        if constexpr (NT >= 5) {
            alignas(32) float D[8];
            _mm256_store_ps(D, _mm256_mul_ps(_mm256_set1_ps(dw), _mm256_load_ps(d_i)));
            for (int t = 0; t < NT; ++t) {
                const __m256i bias = _mm256_madd_epi16(_mm256_load_si256(bs_i + t), sc16v);
                const __m256i lanes = _mm256_sub_epi32(s[t], _mm256_slli_epi32(bias, 5));
                acc_mem[t] = acc_step(acc_mem[t], D[t], lanes);
            }
        } else if constexpr (NT == 4) {
            alignas(16) float D[4];
            _mm_store_ps(D, _mm_mul_ps(_mm_set1_ps(dw), _mm_load_ps(d_i)));
            for (int t = 0; t < 4; ++t) {
                const __m256i bias = _mm256_madd_epi16(_mm256_load_si256(bs_i + t), sc16v);
                const __m256i lanes = _mm256_sub_epi32(s[t], _mm256_slli_epi32(bias, 5));
                acc_mem[t] = acc_step(acc_mem[t], D[t], lanes);
            }
        } else {
            for (int t = 0; t < NT; ++t) {
                const __m256i bias = _mm256_madd_epi16(_mm256_load_si256(bs_i + t), sc16v);
                const __m256i lanes = _mm256_sub_epi32(s[t], _mm256_slli_epi32(bias, 5));
                acc_mem[t] = acc_step(acc_mem[t], dw * d_i[t], lanes);
            }
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc_mem[t]);
}

template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q6_k_row2_packed(const uint8_t* xr0, const uint8_t* xr1, int nb, const __m256i* a_qs,
                             const __m256i* a_bsums, const float* a_d, float* res0, float* res1) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2,
                                         1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    alignas(32) __m256 acc0_mem[NT], acc1_mem[NT];
    for (int t = 0; t < NT; ++t) {
        acc0_mem[t] = _mm256_setzero_ps();
        acc1_mem[t] = _mm256_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb0 = xr0 + (size_t)i * 210;
        const uint8_t* xb1 = xr1 + (size_t)i * 210;
        if (nb >= 4 && i + 2 < nb) {
            _mm_prefetch((const char*)(xb0 + 2 * 210 + 0),   _MM_HINT_T0);
            _mm_prefetch((const char*)(xb0 + 2 * 210 + 64),  _MM_HINT_T0);
            _mm_prefetch((const char*)(xb0 + 2 * 210 + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb0 + 2 * 210 + 192), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb1 + 2 * 210 + 0),   _MM_HINT_T0);
            _mm_prefetch((const char*)(xb1 + 2 * 210 + 64),  _MM_HINT_T0);
            _mm_prefetch((const char*)(xb1 + 2 * 210 + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb1 + 2 * 210 + 192), _MM_HINT_T0);
        }
        const __m256i sc16v0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb0 + 192)));
        const __m256i sc16v1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb1 + 192)));

        __m256i s0[NT], s1[NT];
        for (int t = 0; t < NT; ++t) {
            s0[t] = _mm256_setzero_si256();
            s1[t] = _mm256_setzero_si256();
        }

        for (int h = 0; h < 2; ++h) {
            const __m256i a0  = ld256(xb0 + 64 * h);
            const __m256i b0  = ld256(xb0 + 64 * h + 32);
            const __m256i hb0 = ld256(xb0 + 128 + 32 * h);
            const __m256i a1  = ld256(xb1 + 64 * h);
            const __m256i b1  = ld256(xb1 + 64 * h + 32);
            const __m256i hb1 = ld256(xb1 + 128 + 32 * h);
            const __m128i sh128_0 = (h == 0) ? _mm256_castsi256_si128(sc16v0) : _mm256_extracti128_si256(sc16v0, 1);
            const __m128i sh128_1 = (h == 0) ? _mm256_castsi256_si128(sc16v1) : _mm256_extracti128_si256(sc16v1, 1);

            for (int k = 0; k < 4; ++k) {
                __m256i w0, w1;
                __m128i sk0, sk1;
                if (k == 0) {
                    w0 = _mm256_or_si256(_mm256_and_si256(a0, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb0, 4), hmask));
                    w1 = _mm256_or_si256(_mm256_and_si256(a1, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb1, 4), hmask));
                    sk0 = sh128_0;
                    sk1 = sh128_1;
                } else if (k == 1) {
                    w0 = _mm256_or_si256(_mm256_and_si256(b0, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb0, 2), hmask));
                    w1 = _mm256_or_si256(_mm256_and_si256(b1, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb1, 2), hmask));
                    sk0 = _mm_srli_si128(sh128_0, 4);
                    sk1 = _mm_srli_si128(sh128_1, 4);
                } else if (k == 2) {
                    w0 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a0, 4), lowmask), _mm256_and_si256(hb0, hmask));
                    w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a1, 4), lowmask), _mm256_and_si256(hb1, hmask));
                    sk0 = _mm_srli_si128(sh128_0, 8);
                    sk1 = _mm_srli_si128(sh128_1, 8);
                } else {
                    w0 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b0, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb0, 2), hmask));
                    w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb1, 2), hmask));
                    sk0 = _mm_srli_si128(sh128_0, 12);
                    sk1 = _mm_srli_si128(sh128_1, 12);
                }
                const __m256i scv0 = _mm256_shuffle_epi8(_mm256_broadcastd_epi32(sk0), pick);
                const __m256i scv1 = _mm256_shuffle_epi8(_mm256_broadcastd_epi32(sk1), pick);
                const __m256i* q_g = a_qs + (i * 8 + 4 * h + k) * NT;
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_load_si256(q_g + t);
                    s0[t] = _mm256_add_epi32(s0[t], madd_group(w0, yv, scv0));
                    s1[t] = _mm256_add_epi32(s1[t], madd_group(w1, yv, scv1));
                }
            }
        }

        const float dw0 = h2f(ld16(xb0 + 208));
        const float dw1 = h2f(ld16(xb1 + 208));
        const __m256i* bs_i = a_bsums + i * NT;
        const float* d_i = a_d + i * DSTR;
        for (int t = 0; t < NT; ++t) {
            const __m256i bs = _mm256_load_si256(bs_i + t);
            const float dy = d_i[t];
            const __m256i bias0 = _mm256_madd_epi16(bs, sc16v0);
            const __m256i bias1 = _mm256_madd_epi16(bs, sc16v1);
            const __m256i lanes0 = _mm256_sub_epi32(s0[t], _mm256_slli_epi32(bias0, 5));
            const __m256i lanes1 = _mm256_sub_epi32(s1[t], _mm256_slli_epi32(bias1, 5));
            acc0_mem[t] = acc_step(acc0_mem[t], dw0 * dy, lanes0);
            acc1_mem[t] = acc_step(acc1_mem[t], dw1 * dy, lanes1);
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = tree8(acc0_mem[t]);
        res1[t] = tree8(acc1_mem[t]);
    }
}

template<int NT>
inline void q6_k_gu_chunk(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, const void* const* act,
                          float* const* ff, int r0, int r1) {
    constexpr int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT));
    alignas(32) __m256i a_qs[kQ6MaxNb * 8 * NT];
    alignas(32) __m256i a_bsums[kQ6MaxNb * NT];
    alignas(32) float a_d[kQ6MaxNb * DSTR];
    q6_k_pack_act<NT, DSTR>(nb, act, a_qs, a_bsums, a_d);
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t)r * gu_row;
        const uint8_t* ur = blob + up_off + (size_t)r * gu_row;
        if constexpr (NT <= 2) {
            q6_k_row2_packed<NT, DSTR>(gr, ur, nb, a_qs, a_bsums, a_d, g, u);
        } else {
            q6_k_row1_packed<NT, DSTR>(gr, nb, a_qs, a_bsums, a_d, g);
            q6_k_row1_packed<NT, DSTR>(ur, nb, a_qs, a_bsums, a_d, u);
        }
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template<int NT>
inline void q6_k_down_chunk(const uint8_t* w, size_t row_bytes, int nb, const void* const* act,
                            float* const* out, int r0, int r1) {
    constexpr int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT));
    alignas(32) __m256i a_qs[kQ6MaxNb * 8 * NT];
    alignas(32) __m256i a_bsums[kQ6MaxNb * NT];
    alignas(32) float a_d[kQ6MaxNb * DSTR];
    q6_k_pack_act<NT, DSTR>(nb, act, a_qs, a_bsums, a_d);
    int r = r0;
    if constexpr (NT <= 2) {
        float s0[NT], s1[NT];
        for (; r + 1 < r1; r += 2) {
            const uint8_t* wr0 = w + (size_t)r * row_bytes;
            if (nb < 4 && r + 2 < r1) q6_k_prefetch_row(w + (size_t)(r + 2) * row_bytes);
            if (nb < 4 && r + 3 < r1) q6_k_prefetch_row(w + (size_t)(r + 3) * row_bytes);
            q6_k_row2_packed<NT, DSTR>(wr0, wr0 + row_bytes, nb, a_qs, a_bsums, a_d, s0, s1);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = s0[t];
                out[t][r + 1] = s1[t];
            }
        }
    }
    float s[NT];
    for (; r < r1; ++r) {
        if (nb < 4 && r + 2 < r1) q6_k_prefetch_row(w + (size_t)(r + 2) * row_bytes);
        q6_k_row1_packed<NT, DSTR>(w + (size_t)r * row_bytes, nb, a_qs, a_bsums, a_d, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

}  // namespace

void q6_k_gu_rows_avx2(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                       float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    if (nb > kQ6MaxNb) {
        for (int t0 = 0; t0 < nt; t0 += kQ6MaxT) {
            const int m = (nt - t0) < kQ6MaxT ? (nt - t0) : kQ6MaxT;
            float g[kQ6MaxT], u[kQ6MaxT];
            for (int r = r0; r < r1; ++r) {
                q6k_dot((const block_q6_K*)(blob + (size_t)r * gu_row), nb, act + t0, m, g);
                q6k_dot((const block_q6_K*)(blob + up_off + (size_t)r * gu_row), nb, act + t0, m, u);
                for (int t = 0; t < m; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += kQ6MaxT) {
        const int m = (nt - t0) < kQ6MaxT ? (nt - t0) : kQ6MaxT;
        switch (m) {
            case 1: q6_k_gu_chunk<1>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 2: q6_k_gu_chunk<2>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 3: q6_k_gu_chunk<3>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 4: q6_k_gu_chunk<4>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 5: q6_k_gu_chunk<5>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 6: q6_k_gu_chunk<6>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 7: q6_k_gu_chunk<7>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            default: q6_k_gu_chunk<8>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
        }
    }
}

void q6_k_rows_avx2(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1) {
    const int nb = n / QK_K;
    if (nb > kQ6MaxNb) {
        for (int t0 = 0; t0 < nt; t0 += kQ6MaxT) {
            const int m = (nt - t0) < kQ6MaxT ? (nt - t0) : kQ6MaxT;
            float s[kQ6MaxT];
            for (int r = r0; r < r1; ++r) {
                q6k_dot((const block_q6_K*)(w + (size_t)r * row_bytes), nb, act + t0, m, s);
                for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += kQ6MaxT) {
        const int m = (nt - t0) < kQ6MaxT ? (nt - t0) : kQ6MaxT;
        switch (m) {
            case 1: q6_k_down_chunk<1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 2: q6_k_down_chunk<2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 3: q6_k_down_chunk<3>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 4: q6_k_down_chunk<4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 5: q6_k_down_chunk<5>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 6: q6_k_down_chunk<6>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 7: q6_k_down_chunk<7>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            default: q6_k_down_chunk<8>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
        }
    }
}

// ============================================================================================================================================
// Pre-packed multi-token Q5_1 x Q8_1 (bit-identical to q5_1_dot_nt for every nt=1..8)
// ============================================================================================================================================
namespace {

constexpr int kQ51MaxT = 8;
constexpr int kQ51MaxNb = 128;  // up to n = 4096 (n_ff=640 -> nb=20)

template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q5_1_pack_act(int nb, const void* const* act, __m256i* a_qs, float* a_d, float* a_s) {
    for (int i = 0; i < nb; ++i) {
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 36;
            _mm256_store_si256(a_qs + i * NT + t, ld256(yb + 4));
            a_d[i * DSTR + t] = h2f(ld16(yb));
            a_s[i * DSTR + t] = h2f(ld16(yb + 2));
        }
        for (int t = NT; t < DSTR; ++t) {
            a_d[i * DSTR + t] = 0.0f;
            a_s[i * DSTR + t] = 0.0f;
        }
    }
}

inline void q5_1_prefetch_row(const uint8_t* row, int nb) {
    const int bytes = nb * 24;
    for (int off = 0; off < bytes; off += 64) {
        _mm_prefetch((const char*)(row + off), _MM_HINT_T0);
    }
}

template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q5_1_row1_packed(const uint8_t* xr, int nb, const __m256i* a_qs, const float* a_d,
                             const float* a_s, float* res) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i bitsel = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i sel = _mm256_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2,
                                        1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i mask10 = _mm256_set1_epi8(0x10);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    __m256 summs8 = _mm256_setzero_ps();
    __m128 summs4 = _mm_setzero_ps();
    float summs[NT];
    for (int t = 0; t < NT; ++t) summs[t] = 0.f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 24;
        if (nb > 32 && (i & 3) == 0 && i + 8 < nb) _mm_prefetch((const char*)(xb + 8 * 24), _MM_HINT_T0);
        const __m128i raw = _mm_loadu_si128((const __m128i*)(xb + 8));
        const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lowmask);
        const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(xb + 4)), sel);
        const __m256i fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, bitsel), bitsel), mask10);
        const __m256i q5 = _mm256_or_si256(nib, fifth);
        const float dw = h2f(ld16(xb));
        const float mw = h2f(ld16(xb + 2));
        const __m256i* y_i = a_qs + i * NT;
        const float* d_i = a_d + i * DSTR;
        const float* s_i = a_s + i * DSTR;

        if constexpr (NT >= 5) {
            alignas(32) float D[8];
            _mm256_store_ps(D, _mm256_mul_ps(_mm256_set1_ps(dw), _mm256_load_ps(d_i)));
            summs8 = _mm256_fmadd_ps(_mm256_set1_ps(mw), _mm256_load_ps(s_i), summs8);
            for (int t = 0; t < NT; ++t) {
                const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, _mm256_load_si256(y_i + t)), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(D + t), _mm256_cvtepi32_ps(lanes), acc[t]);
            }
        } else if constexpr (NT == 4) {
            alignas(16) float D[4];
            _mm_store_ps(D, _mm_mul_ps(_mm_set1_ps(dw), _mm_load_ps(d_i)));
            summs4 = _mm_fmadd_ps(_mm_set1_ps(mw), _mm_load_ps(s_i), summs4);
            for (int t = 0; t < 4; ++t) {
                const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, _mm256_load_si256(y_i + t)), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(D + t), _mm256_cvtepi32_ps(lanes), acc[t]);
            }
        } else {
            for (int t = 0; t < NT; ++t) {
                const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, _mm256_load_si256(y_i + t)), ones);
                acc[t] = acc_step(acc[t], dw * d_i[t], lanes);
                summs[t] += mw * s_i[t];
            }
        }
    }
    if constexpr (NT >= 5) {
        alignas(32) float S[8];
        _mm256_store_ps(S, summs8);
        for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]) + S[t];
    } else if constexpr (NT == 4) {
        alignas(16) float S[4];
        _mm_store_ps(S, summs4);
        for (int t = 0; t < 4; ++t) res[t] = tree8(acc[t]) + S[t];
    } else {
        for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]) + summs[t];
    }
}

template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q5_1_row2_packed(const uint8_t* xr0, const uint8_t* xr1, int nb, const __m256i* a_qs,
                             const float* a_d, const float* a_s, float* res0, float* res1) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i bitsel = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i sel = _mm256_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2,
                                        1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i mask10 = _mm256_set1_epi8(0x10);
    __m256 acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
    }
    __m128 summs4_0 = _mm_setzero_ps(), summs4_1 = _mm_setzero_ps();
    float summs0[NT], summs1[NT];
    for (int t = 0; t < NT; ++t) summs0[t] = summs1[t] = 0.f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb0 = xr0 + (size_t)i * 24;
        const uint8_t* xb1 = xr1 + (size_t)i * 24;
        if (nb > 32 && (i & 3) == 0 && i + 8 < nb) {
            _mm_prefetch((const char*)(xb0 + 8 * 24), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb1 + 8 * 24), _MM_HINT_T0);
        }
        const __m128i raw0 = _mm_loadu_si128((const __m128i*)(xb0 + 8));
        const __m128i raw1 = _mm_loadu_si128((const __m128i*)(xb1 + 8));
        const __m256i nib0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw0, 4), raw0), lowmask);
        const __m256i nib1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw1, 4), raw1), lowmask);
        const __m256i bits0 = _mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(xb0 + 4)), sel);
        const __m256i bits1 = _mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(xb1 + 4)), sel);
        const __m256i q5_0 = _mm256_or_si256(nib0, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits0, bitsel), bitsel), mask10));
        const __m256i q5_1 = _mm256_or_si256(nib1, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits1, bitsel), bitsel), mask10));
        const float dw0 = h2f(ld16(xb0)), mw0 = h2f(ld16(xb0 + 2));
        const float dw1 = h2f(ld16(xb1)), mw1 = h2f(ld16(xb1 + 2));
        const __m256i* y_i = a_qs + i * NT;
        const float* d_i = a_d + i * DSTR;
        const float* s_i = a_s + i * DSTR;

        if constexpr (NT == 4) {
            alignas(16) float D0[4], D1[4];
            const __m128 dv = _mm_load_ps(d_i);
            const __m128 sv = _mm_load_ps(s_i);
            _mm_store_ps(D0, _mm_mul_ps(_mm_set1_ps(dw0), dv));
            _mm_store_ps(D1, _mm_mul_ps(_mm_set1_ps(dw1), dv));
            summs4_0 = _mm_fmadd_ps(_mm_set1_ps(mw0), sv, summs4_0);
            summs4_1 = _mm_fmadd_ps(_mm_set1_ps(mw1), sv, summs4_1);
            for (int t = 0; t < 4; ++t) {
                const __m256i yv = _mm256_load_si256(y_i + t);
                const __m256i l0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q5_0, yv), ones);
                const __m256i l1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q5_1, yv), ones);
                acc0[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(D0 + t), _mm256_cvtepi32_ps(l0), acc0[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(D1 + t), _mm256_cvtepi32_ps(l1), acc1[t]);
            }
        } else {
            for (int t = 0; t < NT; ++t) {
                const __m256i yv = _mm256_load_si256(y_i + t);
                const float dy = d_i[t], sy = s_i[t];
                const __m256i l0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q5_0, yv), ones);
                const __m256i l1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q5_1, yv), ones);
                acc0[t] = acc_step(acc0[t], dw0 * dy, l0);
                acc1[t] = acc_step(acc1[t], dw1 * dy, l1);
                summs0[t] += mw0 * sy;
                summs1[t] += mw1 * sy;
            }
        }
    }
    if constexpr (NT == 4) {
        alignas(16) float S0[4], S1[4];
        _mm_store_ps(S0, summs4_0);
        _mm_store_ps(S1, summs4_1);
        for (int t = 0; t < 4; ++t) {
            res0[t] = tree8(acc0[t]) + S0[t];
            res1[t] = tree8(acc1[t]) + S1[t];
        }
    } else {
        for (int t = 0; t < NT; ++t) {
            res0[t] = tree8(acc0[t]) + summs0[t];
            res1[t] = tree8(acc1[t]) + summs1[t];
        }
    }
}

template<int NT>
inline void q5_1_down_chunk(const uint8_t* w, size_t row_bytes, int nb, const void* const* act,
                            float* const* out, int r0, int r1) {
    constexpr int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT));
    alignas(32) __m256i a_qs[kQ51MaxNb * NT];
    alignas(32) float a_d[kQ51MaxNb * DSTR];
    alignas(32) float a_s[kQ51MaxNb * DSTR];
    q5_1_pack_act<NT, DSTR>(nb, act, a_qs, a_d, a_s);
    int r = r0;
    if constexpr (NT <= 4) {
        float s0[NT], s1[NT];
        for (; r + 1 < r1; r += 2) {
            const uint8_t* wr0 = w + (size_t)r * row_bytes;
            if (nb <= 32 && r + 2 < r1) q5_1_prefetch_row(w + (size_t)(r + 2) * row_bytes, nb);
            if (nb <= 32 && r + 3 < r1) q5_1_prefetch_row(w + (size_t)(r + 3) * row_bytes, nb);
            q5_1_row2_packed<NT, DSTR>(wr0, wr0 + row_bytes, nb, a_qs, a_d, a_s, s0, s1);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = s0[t];
                out[t][r + 1] = s1[t];
            }
        }
    }
    float s[NT];
    for (; r < r1; ++r) {
        if (nb <= 32 && r + 2 < r1) q5_1_prefetch_row(w + (size_t)(r + 2) * row_bytes, nb);
        q5_1_row1_packed<NT, DSTR>(w + (size_t)r * row_bytes, nb, a_qs, a_d, a_s, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

// ============================================================================================================================================
// Pre-packed multi-token Q4_K x Q8_K (bit-identical to q4k_dot for every nt=1..8)
// ============================================================================================================================================
constexpr int kQ4MaxT = 8;
constexpr int kQ4MaxNb = 16;  // up to n = 4096 (n_embd=2560 -> nb=10)

template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q4_k_pack_act(int nb, const void* const* act, __m256i* a_qs, __m256i* a_bsums_pair, float* a_d) {
    for (int i = 0; i < nb; ++i) {
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 292;
            a_d[i * DSTR + t] = ldf(yb);
            for (int s = 0; s < 8; ++s) {
                _mm256_store_si256(a_qs + (i * 8 + s) * NT + t, ld256(yb + 4 + 32 * s));
            }
            const __m256i bs = ld256(yb + 260);
            _mm256_store_si256(a_bsums_pair + i * NT + t, _mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)));
        }
        for (int t = NT; t < DSTR; ++t) a_d[i * DSTR + t] = 0.0f;
    }
}

template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q4_k_row1_packed(const uint8_t* xr, int nb, const __m256i* a_qs, const __m256i* a_bsums_pair,
                             const float* a_d, float* res) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    alignas(32) __m256 acc_mem[NT], accm_mem[NT];
    for (int t = 0; t < NT; ++t) {
        acc_mem[t] = _mm256_setzero_ps();
        accm_mem[t] = _mm256_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 144;
        if (i + 2 < nb) {
            _mm_prefetch((const char*)(xb + 2 * 144 + 0),   _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 2 * 144 + 64),  _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 2 * 144 + 128), _MM_HINT_T0);
        }
        const uint32_t u0 = ld32(xb + 4), u1 = ld32(xb + 8), u2 = ld32(xb + 12);
        const uint32_t sc_lo = u0 & 0x3f3f3f3fu, m_lo = u1 & 0x3f3f3f3fu;
        const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
        const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
        const __m128i sc16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
        const __m256i mm = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32))));

        __m256i s0[NT], s1[NT];
        for (int t = 0; t < NT; ++t) {
            s0[t] = _mm256_setzero_si256();
            s1[t] = _mm256_setzero_si256();
        }
        for (int g = 0; g < 4; ++g) {
            const __m256i q = ld256(xb + 16 + 32 * g);
            const __m256i w_lo = _mm256_and_si256(q, lowmask);
            const __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);
            __m128i s_a, s_b;
            if (g == 0)      { s_a = sc16; s_b = _mm_srli_si128(sc16, 2); }
            else if (g == 1) { s_a = _mm_srli_si128(sc16, 4); s_b = _mm_srli_si128(sc16, 6); }
            else if (g == 2) { s_a = _mm_srli_si128(sc16, 8); s_b = _mm_srli_si128(sc16, 10); }
            else             { s_a = _mm_srli_si128(sc16, 12); s_b = _mm_srli_si128(sc16, 14); }
            const __m256i sc_0 = _mm256_broadcastw_epi16(s_a);
            const __m256i sc_1 = _mm256_broadcastw_epi16(s_b);
            const __m256i* q_lo = a_qs + (i * 8 + 2 * g) * NT;
            const __m256i* q_hi = a_qs + (i * 8 + 2 * g + 1) * NT;
            for (int t = 0; t < NT; ++t) {
                s0[t] = _mm256_add_epi32(s0[t], madd_group(w_lo, _mm256_load_si256(q_lo + t), sc_0));
                s1[t] = _mm256_add_epi32(s1[t], madd_group(w_hi, _mm256_load_si256(q_hi + t), sc_1));
            }
        }
        const float dw = h2f(ld16(xb)), dmin = h2f(ld16(xb + 2));
        const __m256i* bp_i = a_bsums_pair + i * NT;
        const float* d_i = a_d + i * DSTR;
        for (int t = 0; t < NT; ++t) {
            const float da = d_i[t];
            acc_mem[t] = acc_step(acc_mem[t], dw * da, _mm256_add_epi32(s0[t], s1[t]));
            const __m256i p = _mm256_madd_epi16(_mm256_load_si256(bp_i + t), mm);
            const __m256i v = _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
            accm_mem[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * da), _mm256_cvtepi32_ps(v), accm_mem[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc_mem[t]) - tree4_even(accm_mem[t]);
}

template<int NT, int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT))>
inline void q4_k_row2_packed(const uint8_t* xr0, const uint8_t* xr1, int nb, const __m256i* a_qs,
                             const __m256i* a_bsums_pair, const float* a_d, float* res0, float* res1) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    alignas(32) __m256 acc0_mem[NT], acc1_mem[NT], accm0_mem[NT], accm1_mem[NT];
    for (int t = 0; t < NT; ++t) {
        acc0_mem[t] = acc1_mem[t] = _mm256_setzero_ps();
        accm0_mem[t] = accm1_mem[t] = _mm256_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb0 = xr0 + (size_t)i * 144;
        const uint8_t* xb1 = xr1 + (size_t)i * 144;
        if (i + 2 < nb) {
            _mm_prefetch((const char*)(xb0 + 2 * 144 + 0),   _MM_HINT_T0);
            _mm_prefetch((const char*)(xb0 + 2 * 144 + 64),  _MM_HINT_T0);
            _mm_prefetch((const char*)(xb0 + 2 * 144 + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb1 + 2 * 144 + 0),   _MM_HINT_T0);
            _mm_prefetch((const char*)(xb1 + 2 * 144 + 64),  _MM_HINT_T0);
            _mm_prefetch((const char*)(xb1 + 2 * 144 + 128), _MM_HINT_T0);
        }
        const uint32_t u0_0 = ld32(xb0 + 4), u1_0 = ld32(xb0 + 8), u2_0 = ld32(xb0 + 12);
        const uint32_t sc_lo0 = u0_0 & 0x3f3f3f3fu, m_lo0 = u1_0 & 0x3f3f3f3fu;
        const uint32_t sc_hi0 = (u2_0 & 0x0f0f0f0fu) | (((u0_0 >> 6) & 0x03030303u) << 4);
        const uint32_t m_hi0  = ((u2_0 >> 4) & 0x0f0f0f0fu) | (((u1_0 >> 6) & 0x03030303u) << 4);
        const __m128i sc16_0 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo0 | ((uint64_t)sc_hi0 << 32))));
        const __m256i mm0    = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo0  | ((uint64_t)m_hi0  << 32))));

        const uint32_t u0_1 = ld32(xb1 + 4), u1_1 = ld32(xb1 + 8), u2_1 = ld32(xb1 + 12);
        const uint32_t sc_lo1 = u0_1 & 0x3f3f3f3fu, m_lo1 = u1_1 & 0x3f3f3f3fu;
        const uint32_t sc_hi1 = (u2_1 & 0x0f0f0f0fu) | (((u0_1 >> 6) & 0x03030303u) << 4);
        const uint32_t m_hi1  = ((u2_1 >> 4) & 0x0f0f0f0fu) | (((u1_1 >> 6) & 0x03030303u) << 4);
        const __m128i sc16_1 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo1 | ((uint64_t)sc_hi1 << 32))));
        const __m256i mm1    = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo1  | ((uint64_t)m_hi1  << 32))));

        __m256i s0_0[NT], s1_0[NT], s0_1[NT], s1_1[NT];
        for (int t = 0; t < NT; ++t) {
            s0_0[t] = s1_0[t] = _mm256_setzero_si256();
            s0_1[t] = s1_1[t] = _mm256_setzero_si256();
        }
        for (int g = 0; g < 4; ++g) {
            const __m256i q0 = ld256(xb0 + 16 + 32 * g);
            const __m256i q1 = ld256(xb1 + 16 + 32 * g);
            const __m256i w0_lo = _mm256_and_si256(q0, lowmask);
            const __m256i w0_hi = _mm256_and_si256(_mm256_srli_epi16(q0, 4), lowmask);
            const __m256i w1_lo = _mm256_and_si256(q1, lowmask);
            const __m256i w1_hi = _mm256_and_si256(_mm256_srli_epi16(q1, 4), lowmask);
            __m128i s0a, s0b, s1a, s1b;
            if (g == 0)      { s0a = sc16_0; s0b = _mm_srli_si128(sc16_0, 2);  s1a = sc16_1; s1b = _mm_srli_si128(sc16_1, 2); }
            else if (g == 1) { s0a = _mm_srli_si128(sc16_0, 4);  s0b = _mm_srli_si128(sc16_0, 6);  s1a = _mm_srli_si128(sc16_1, 4);  s1b = _mm_srli_si128(sc16_1, 6); }
            else if (g == 2) { s0a = _mm_srli_si128(sc16_0, 8);  s0b = _mm_srli_si128(sc16_0, 10); s1a = _mm_srli_si128(sc16_1, 8);  s1b = _mm_srli_si128(sc16_1, 10); }
            else             { s0a = _mm_srli_si128(sc16_0, 12); s0b = _mm_srli_si128(sc16_0, 14); s1a = _mm_srli_si128(sc16_1, 12); s1b = _mm_srli_si128(sc16_1, 14); }
            const __m256i sc0_0 = _mm256_broadcastw_epi16(s0a);
            const __m256i sc0_1 = _mm256_broadcastw_epi16(s0b);
            const __m256i sc1_0 = _mm256_broadcastw_epi16(s1a);
            const __m256i sc1_1 = _mm256_broadcastw_epi16(s1b);
            const __m256i* q_lo = a_qs + (i * 8 + 2 * g) * NT;
            const __m256i* q_hi = a_qs + (i * 8 + 2 * g + 1) * NT;
            for (int t = 0; t < NT; ++t) {
                const __m256i ylo = _mm256_load_si256(q_lo + t);
                const __m256i yhi = _mm256_load_si256(q_hi + t);
                s0_0[t] = _mm256_add_epi32(s0_0[t], madd_group(w0_lo, ylo, sc0_0));
                s1_0[t] = _mm256_add_epi32(s1_0[t], madd_group(w0_hi, yhi, sc0_1));
                s0_1[t] = _mm256_add_epi32(s0_1[t], madd_group(w1_lo, ylo, sc1_0));
                s1_1[t] = _mm256_add_epi32(s1_1[t], madd_group(w1_hi, yhi, sc1_1));
            }
        }
        const float dw0 = h2f(ld16(xb0)), dmin0 = h2f(ld16(xb0 + 2));
        const float dw1 = h2f(ld16(xb1)), dmin1 = h2f(ld16(xb1 + 2));
        const __m256i* bp_i = a_bsums_pair + i * NT;
        const float* d_i = a_d + i * DSTR;
        for (int t = 0; t < NT; ++t) {
            const float da = d_i[t];
            const __m256i bp = _mm256_load_si256(bp_i + t);
            acc0_mem[t] = acc_step(acc0_mem[t], dw0 * da, _mm256_add_epi32(s0_0[t], s1_0[t]));
            acc1_mem[t] = acc_step(acc1_mem[t], dw1 * da, _mm256_add_epi32(s0_1[t], s1_1[t]));
            const __m256i p0 = _mm256_madd_epi16(bp, mm0);
            const __m256i p1 = _mm256_madd_epi16(bp, mm1);
            const __m256i v0 = _mm256_add_epi32(p0, _mm256_srli_epi64(p0, 32));
            const __m256i v1 = _mm256_add_epi32(p1, _mm256_srli_epi64(p1, 32));
            accm0_mem[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin0 * da), _mm256_cvtepi32_ps(v0), accm0_mem[t]);
            accm1_mem[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin1 * da), _mm256_cvtepi32_ps(v1), accm1_mem[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = tree8(acc0_mem[t]) - tree4_even(accm0_mem[t]);
        res1[t] = tree8(acc1_mem[t]) - tree4_even(accm1_mem[t]);
    }
}

template<int NT>
inline void q4_k_gu_chunk(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, const void* const* act,
                          float* const* ff, int r0, int r1) {
    constexpr int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT));
    alignas(32) __m256i a_qs[kQ4MaxNb * 8 * NT];
    alignas(32) __m256i a_bsums_pair[kQ4MaxNb * NT];
    alignas(32) float a_d[kQ4MaxNb * DSTR];
    q4_k_pack_act<NT, DSTR>(nb, act, a_qs, a_bsums_pair, a_d);
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t)r * gu_row;
        const uint8_t* ur = blob + up_off + (size_t)r * gu_row;
        if constexpr (NT <= 2) {
            q4_k_row2_packed<NT, DSTR>(gr, ur, nb, a_qs, a_bsums_pair, a_d, g, u);
        } else {
            q4_k_row1_packed<NT, DSTR>(gr, nb, a_qs, a_bsums_pair, a_d, g);
            q4_k_row1_packed<NT, DSTR>(ur, nb, a_qs, a_bsums_pair, a_d, u);
        }
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template<int NT>
inline void q4_k_down_chunk(const uint8_t* w, size_t row_bytes, int nb, const void* const* act,
                            float* const* out, int r0, int r1) {
    constexpr int DSTR = (NT >= 5 ? 8 : (NT == 4 ? 4 : NT));
    alignas(32) __m256i a_qs[kQ4MaxNb * 8 * NT];
    alignas(32) __m256i a_bsums_pair[kQ4MaxNb * NT];
    alignas(32) float a_d[kQ4MaxNb * DSTR];
    q4_k_pack_act<NT, DSTR>(nb, act, a_qs, a_bsums_pair, a_d);
    int r = r0;
    if constexpr (NT <= 2) {
        float s0[NT], s1[NT];
        for (; r + 1 < r1; r += 2) {
            const uint8_t* wr0 = w + (size_t)r * row_bytes;
            q4_k_row2_packed<NT, DSTR>(wr0, wr0 + row_bytes, nb, a_qs, a_bsums_pair, a_d, s0, s1);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = s0[t];
                out[t][r + 1] = s1[t];
            }
        }
    }
    float s[NT];
    for (; r < r1; ++r) {
        q4_k_row1_packed<NT, DSTR>(w + (size_t)r * row_bytes, nb, a_qs, a_bsums_pair, a_d, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

}  // namespace

void q5_1_rows_avx2(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1) {
    const int nb = n / QK5_1;
    if (nb > kQ51MaxNb) {
        for (int t0 = 0; t0 < nt; t0 += kQ51MaxT) {
            const int m = (nt - t0) < kQ51MaxT ? (nt - t0) : kQ51MaxT;
            float s[kQ51MaxT];
            for (int r = r0; r < r1; ++r) {
                q5_1_dot_nt((const block_q5_1*)(w + (size_t)r * row_bytes), nb, act + t0, m, s);
                for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += kQ51MaxT) {
        const int m = (nt - t0) < kQ51MaxT ? (nt - t0) : kQ51MaxT;
        switch (m) {
            case 1: q5_1_down_chunk<1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 2: q5_1_down_chunk<2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 3: q5_1_down_chunk<3>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 4: q5_1_down_chunk<4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 5: q5_1_down_chunk<5>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 6: q5_1_down_chunk<6>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 7: q5_1_down_chunk<7>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            default: q5_1_down_chunk<8>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
        }
    }
}

void q4_k_gu_rows_avx2(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                       float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    if (nb > kQ4MaxNb) {
        for (int t0 = 0; t0 < nt; t0 += kQ4MaxT) {
            const int m = (nt - t0) < kQ4MaxT ? (nt - t0) : kQ4MaxT;
            float g[kQ4MaxT], u[kQ4MaxT];
            for (int r = r0; r < r1; ++r) {
                q4k_dot((const block_q4_K*)(blob + (size_t)r * gu_row), nb, act + t0, m, g);
                q4k_dot((const block_q4_K*)(blob + up_off + (size_t)r * gu_row), nb, act + t0, m, u);
                for (int t = 0; t < m; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += kQ4MaxT) {
        const int m = (nt - t0) < kQ4MaxT ? (nt - t0) : kQ4MaxT;
        switch (m) {
            case 1: q4_k_gu_chunk<1>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 2: q4_k_gu_chunk<2>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 3: q4_k_gu_chunk<3>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 4: q4_k_gu_chunk<4>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 5: q4_k_gu_chunk<5>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 6: q4_k_gu_chunk<6>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 7: q4_k_gu_chunk<7>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            default: q4_k_gu_chunk<8>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
        }
    }
}

void q4_k_rows_avx2(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1) {
    const int nb = n / QK_K;
    if (nb > kQ4MaxNb) {
        for (int t0 = 0; t0 < nt; t0 += kQ4MaxT) {
            const int m = (nt - t0) < kQ4MaxT ? (nt - t0) : kQ4MaxT;
            float s[kQ4MaxT];
            for (int r = r0; r < r1; ++r) {
                q4k_dot((const block_q4_K*)(w + (size_t)r * row_bytes), nb, act + t0, m, s);
                for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
            }
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += kQ4MaxT) {
        const int m = (nt - t0) < kQ4MaxT ? (nt - t0) : kQ4MaxT;
        switch (m) {
            case 1: q4_k_down_chunk<1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 2: q4_k_down_chunk<2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 3: q4_k_down_chunk<3>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 4: q4_k_down_chunk<4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 5: q4_k_down_chunk<5>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 6: q4_k_down_chunk<6>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 7: q4_k_down_chunk<7>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            default: q4_k_down_chunk<8>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
        }
    }
}

}  // namespace strata::kernels::cpu::kqd
