// tools/iq_gu_sm60_check.cu - parity and speed of the STRATA_IQ_GU_SM60=1 expert gate/up kernel
// (src/kernels/cuda/iq_gu_sm60.cuh) for IQ3_XXS, IQ3_S and IQ2_S (and Q2_0, STRATA_Q2_GU_SM60=1) at Qwen3.8-Flash-Next's geometry (n_embd 2560, n_ff 640).
//
// It includes the committed header, so the check covers the code the engine compiles.  Parity: random blocks (any
// grid / sign / scale bits, a sane fp16 d) and random q8_1 activations; the gate / up floats against a CPU double
// reference of ggml's dequantize_row_* times q8_1's d * q, for groups of 1..5 entries (5 = two chunks); then the
// fused epilogue (SwiGLU + q8_1) against the CPU's from the kernel's own floats (a q8_1 value may differ by 1 where a
// product rounds the other way).  Speed: 18 groups x 1 and 2 entries and 12 x 3, the experts' rows from DRAM.
// No CMake target; build by hand:
//
//   nvcc -O3 -arch=sm_60 -std=c++17 -Iinclude -Ithird_party/ggml -Isrc/kernels/cuda tools/iq_gu_sm60_check.cu -o iq_gu_sm60_check
//
// Exit status 0 = every output within tolerance and no CUDA error.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/iq_kernels.hpp"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

using strata::kernels::NativeExpertLayout;
using strata::kernels::q8_1_finite;
using strata::kernels::q8_1_quant;
using strata::kernels::q8_1_ds;
#include "iq_gu_sm60.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

static constexpr int N = 2560, FF = 640;
static uint64_t h_iq2s[1024];
static uint32_t h_iq3s[512], h_iq3xxs[256];

static float h2f(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }
static uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }
static int bytes_of(int t) { return t == 42 ? 18 : t == 18 ? 98 : t == 21 ? 110 : 82; }
static int vpb(int t) { return t == 42 ? 64 : 256; }   // values per block
static const char* name_of(int t) { return t == 42 ? "Q2_0" : t == 18 ? "IQ3_XXS" : t == 21 ? "IQ3_S" : "IQ2_S"; }
static int sgn_bit(int s, int j) { return (s >> j) & 1 ? -1 : 1; }
static int ksigns(int i) { return i | ((__builtin_popcount(i) & 1) << 7); }

// one block (256 values; Q2_0: 64), as ggml's dequantize_row_* computes it
static void dequant(int t, const uint8_t* b, double* y) {
    const double d = h2f(b[0] | (b[1] << 8));
    const uint8_t* qs = b + 2;
    if (t == 42) {
        for (int i = 0; i < 64; ++i) y[i] = d * (((qs[i / 4] >> (2 * (i % 4))) & 3) - 1);
    } else if (t == 22) {
        const uint8_t *signs = qs + 32, *qh = b + 66, *sc = b + 74;
        for (int ib = 0; ib < 8; ++ib)
            for (int l = 0; l < 4; ++l) {
                const double dl = d * (0.5 + ((l < 2 ? sc[ib] : sc[ib] >> 4) & 15)) * 0.25;
                const uint8_t* g = (const uint8_t*) (h_iq2s + (qs[4 * ib + l] | ((qh[ib] << (8 - 2 * l)) & 0x300)));
                for (int j = 0; j < 8; ++j) y[32 * ib + 8 * l + j] = dl * g[j] * sgn_bit(signs[4 * ib + l], j);
            }
    } else if (t == 18) {
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t aux;
            std::memcpy(&aux, qs + 64 + 4 * ib, 4);
            const double db = d * (0.5 + (aux >> 28)) * 0.5;
            for (int l = 0; l < 4; ++l) {
                const int s = ksigns((aux >> 7 * l) & 127);
                const uint8_t* g1 = (const uint8_t*) (h_iq3xxs + qs[8 * ib + 2 * l]);
                const uint8_t* g2 = (const uint8_t*) (h_iq3xxs + qs[8 * ib + 2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[32 * ib + 8 * l + j] = db * g1[j] * sgn_bit(s, j);
                    y[32 * ib + 8 * l + j + 4] = db * g2[j] * sgn_bit(s, j + 4);
                }
            }
        }
    } else {
        const uint8_t *qh = b + 66, *signs = b + 74, *sc = b + 106;
        for (int ib = 0; ib < 8; ++ib) {
            const double db = d * (1 + 2 * ((ib & 1 ? sc[ib / 2] >> 4 : sc[ib / 2]) & 15));
            for (int l = 0; l < 4; ++l) {
                const uint8_t* g1 = (const uint8_t*) (h_iq3s + (qs[8 * ib + 2 * l] | ((qh[ib] << (8 - 2 * l)) & 256)));
                const uint8_t* g2 = (const uint8_t*) (h_iq3s + (qs[8 * ib + 2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[32 * ib + 8 * l + j] = db * g1[j] * sgn_bit(signs[4 * ib + l], j);
                    y[32 * ib + 8 * l + j + 4] = db * g2[j] * sgn_bit(signs[4 * ib + l], j + 4);
                }
            }
        }
    }
}

static NativeExpertLayout layout(int t) {
    NativeExpertLayout L;
    L.gu_type = t; L.d_type = 20; L.n_embd = N; L.n_ff = FF;
    L.gu_row = (size_t) (N / vpb(t)) * bytes_of(t);
    L.up_off = (size_t) FF * L.gu_row;
    L.d_row = 0; L.down_off = 2 * L.up_off; L.bytes = 2 * L.up_off;
    return L;
}

struct Dev {
    unsigned long long* ptr; int32_t *start, *n, *tok; block_q8_1 *x, *hq; float *gate, *up;
};

static bool parity(int t, const std::vector<int>& per_group) {
    const NativeExpertLayout L = layout(t);
    const int G = (int) per_group.size(), NTOK = 8, xb = N / 32, nb = N / vpb(t), bb = bytes_of(t);
    int NE = 0;
    for (int c : per_group) NE += c;
    std::mt19937 rng(t * 131 + G * 7 + NE);
    std::vector<uint8_t> blobs((size_t) G * L.bytes);
    for (auto& v : blobs) v = (uint8_t) rng();
    for (size_t r = 0; r < (size_t) G * 2 * FF; ++r)
        for (int b = 0; b < nb; ++b) {
            const uint16_t d = f2h((float) (rng() % 1000 + 1) * 1e-5f);
            std::memcpy(&blobs[r * L.gu_row + (size_t) b * bb], &d, 2);
        }
    std::vector<block_q8_1> x((size_t) NTOK * xb);
    for (auto& b : x) {
        b.ds = __halves2half2(__float2half((float) (rng() % 1000 + 1) * 1e-4f), __float2half(0.f));
        for (auto& q : b.qs) q = (int8_t) ((int) (rng() % 255) - 127);
    }
    std::vector<int32_t> start(G + 1), tok(NE);
    for (int g = 0, e = 0; g < G; ++g) {
        start[g] = e;
        for (int j = 0; j < per_group[g]; ++j, ++e) tok[e] = (int) (rng() % NTOK);
    }
    start[G] = NE;
    // CPU reference
    std::vector<double> rg((size_t) NE * FF), ru((size_t) NE * FF), wd(N), xd((size_t) NTOK * N);
    for (int k = 0; k < NTOK; ++k)
        for (int i = 0; i < N; ++i) xd[(size_t) k * N + i] = (double) __low2float(x[(size_t) k * xb + i / 32].ds) * x[(size_t) k * xb + i / 32].qs[i % 32];
    for (int g = 0; g < G; ++g)
        for (int r = 0; r < 2 * FF; ++r) {
            const uint8_t* row = blobs.data() + (size_t) g * L.bytes + (size_t) r * L.gu_row;
            for (int b = 0; b < nb; ++b) dequant(t, row + (size_t) b * bb, wd.data() + vpb(t) * b);
            for (int e = start[g]; e < start[g + 1]; ++e) {
                double s = 0;
                for (int i = 0; i < N; ++i) s += wd[i] * xd[(size_t) tok[e] * N + i];
                (r < FF ? rg : ru)[(size_t) e * FF + (r % FF)] = s;
            }
        }
    uint8_t* dblob;
    Dev D;
    std::vector<unsigned long long> ptr(G);
    CK(cudaMalloc(&dblob, blobs.size()));
    for (int g = 0; g < G; ++g) ptr[g] = (unsigned long long) (dblob + (size_t) g * L.bytes);
    CK(cudaMalloc(&D.ptr, G * 8)); CK(cudaMalloc(&D.start, (G + 1) * 4)); CK(cudaMalloc(&D.n, 4)); CK(cudaMalloc(&D.tok, NE * 4));
    CK(cudaMalloc(&D.x, x.size() * sizeof(block_q8_1))); CK(cudaMalloc(&D.hq, (size_t) NE * (FF / 32) * sizeof(block_q8_1)));
    CK(cudaMalloc(&D.gate, (size_t) NE * FF * 4)); CK(cudaMalloc(&D.up, (size_t) NE * FF * 4));
    CK(cudaMemcpy(dblob, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.ptr, ptr.data(), G * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.start, start.data(), (G + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.n, &G, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.tok, tok.data(), NE * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.x, x.data(), x.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
    const long long cap = G + 3;   // a few empty block rows, as the engine launches
    iqgu60::launch<false>(L, cap, 0, D.ptr, D.start, D.n, D.tok, D.x, nullptr, D.gate, D.up);
    iqgu60::launch<true>(L, cap, 0, D.ptr, D.start, D.n, D.tok, D.x, D.hq);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> gg((size_t) NE * FF), uu((size_t) NE * FF);
    std::vector<block_q8_1> hq((size_t) NE * (FF / 32));
    CK(cudaMemcpy(gg.data(), D.gate, gg.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(uu.data(), D.up, uu.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hq.data(), D.hq, hq.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int e = 0; e < NE; ++e) {
        double scale = 0;
        for (int r = 0; r < FF; ++r) scale = std::max({scale, std::fabs(rg[(size_t) e * FF + r]), std::fabs(ru[(size_t) e * FF + r])});
        for (int r = 0; r < FF; ++r) {
            worst = std::max(worst, std::fabs(gg[(size_t) e * FF + r] - rg[(size_t) e * FF + r]) / scale);
            worst = std::max(worst, std::fabs(uu[(size_t) e * FF + r] - ru[(size_t) e * FF + r]) / scale);
        }
    }
    // the epilogue from the kernel's own floats
    int qbad = 0, dbad = 0;
    for (int e = 0; e < NE; ++e)
        for (int hb = 0; hb < FF / 32; ++hb) {
            float h[32], amax = 0, sum = 0;
            for (int i = 0; i < 32; ++i) {
                const float a = gg[(size_t) e * FF + 32 * hb + i], b = uu[(size_t) e * FF + 32 * hb + i];
                h[i] = (a / (1.0f + std::exp(-a))) * b;
                amax = std::max(amax, std::fabs(h[i]));
                sum += h[i];
            }
            const float d = amax / 127.0f;
            const block_q8_1& y = hq[(size_t) e * (FF / 32) + hb];
            if (std::fabs(__low2float(y.ds) - d) > 1e-3f * d + 1e-30f) ++dbad;
            for (int i = 0; i < 32; ++i)
                if (std::abs((int) y.qs[i] - (int) std::lround(d > 0 ? h[i] / d : 0.f)) > 1) ++qbad;
        }
    cudaFree(dblob); cudaFree(D.ptr); cudaFree(D.start); cudaFree(D.n); cudaFree(D.tok); cudaFree(D.x); cudaFree(D.hq);
    cudaFree(D.gate); cudaFree(D.up);
    const bool ok = worst < 1e-5 && qbad == 0 && dbad == 0;
    std::printf("  parity %-7s %2d groups, %2d entries: gate/up max rel err %.2e, q8_1 off by >1: %d, scales off: %d %s\n",
                name_of(t), G, NE, worst, qbad, dbad, ok ? "ok" : "FAIL");
    return ok;
}

static void speed(int t, int G, int T) {
    const NativeExpertLayout L = layout(t);
    const int NE = G * T, xb = N / 32;
    const int sets = std::max(1, (int) ((256u << 20) / ((size_t) G * L.bytes)));   // rotate through 256 MiB
    uint8_t* dblob;
    CK(cudaMalloc(&dblob, (size_t) sets * G * L.bytes));
    {
        std::vector<uint8_t> h((size_t) sets * G * L.bytes);
        std::mt19937 rng(5);
        for (auto& v : h) v = (uint8_t) rng();
        for (size_t o = 0; o + 2 <= h.size(); o += bytes_of(t)) { h[o] = 0x00; h[o + 1] = 0x14; }   // d ~ 0.001
        CK(cudaMemcpy(dblob, h.data(), h.size(), cudaMemcpyHostToDevice));
    }
    std::vector<unsigned long long> ptr((size_t) sets * G);
    for (size_t i = 0; i < ptr.size(); ++i) ptr[i] = (unsigned long long) (dblob + i * L.bytes);
    std::vector<int32_t> start(G + 1), tok(NE);
    for (int g = 0; g <= G; ++g) start[g] = g * T;
    for (int e = 0; e < NE; ++e) tok[e] = (e * 3) % 8;
    Dev D;
    CK(cudaMalloc(&D.ptr, ptr.size() * 8)); CK(cudaMalloc(&D.start, (G + 1) * 4)); CK(cudaMalloc(&D.n, 4)); CK(cudaMalloc(&D.tok, NE * 4));
    CK(cudaMalloc(&D.x, (size_t) 8 * xb * sizeof(block_q8_1))); CK(cudaMalloc(&D.hq, (size_t) NE * (FF / 32) * sizeof(block_q8_1)));
    CK(cudaMemset(D.x, 1, (size_t) 8 * xb * sizeof(block_q8_1)));
    CK(cudaMemcpy(D.ptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.start, start.data(), (G + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.n, &G, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.tok, tok.data(), NE * 4, cudaMemcpyHostToDevice));
    auto run = [&](int i) { iqgu60::launch<true>(L, G, 0, D.ptr + (size_t) (i % sets) * G, D.start, D.n, D.tok, D.x, D.hq); };
    for (int i = 0; i < sets; ++i) run(i);
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    const int reps = std::max(200, 2 * sets);
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) run(i);
    cudaEventRecord(b);
    CK(cudaEventSynchronize(b));
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    const double us = 1e3 * ms / reps, bytes = (double) G * 2 * L.up_off;
    std::printf("  %-7s G %2d T %d: gate/up %7.1f us (%3.0f GB/s)\n", name_of(t), G, T, us, bytes / us / 1e3);
    cudaFree(dblob); cudaFree(D.ptr); cudaFree(D.start); cudaFree(D.n); cudaFree(D.tok); cudaFree(D.x); cudaFree(D.hq);
}

// STRATA_Q2_DOWN_SM60: the Q2_0 down rows (n_ff 640 in, n_embd 2560 out) against a CPU double reference of the q8_1 h
// times the dequantized rows; every entry writes its own output row (ent_dst = a shuffled slot)
static bool parity_down(const std::vector<int>& per_group, bool timing) {
    NativeExpertLayout L;
    L.gu_type = 42; L.d_type = 42; L.n_embd = N; L.n_ff = FF;
    L.gu_row = 0; L.up_off = 0; L.d_row = (size_t) (FF / 64) * 18; L.down_off = 0; L.bytes = (size_t) N * L.d_row;
    const int G = (int) per_group.size(), hb = FF / 32;
    int NE = 0;
    for (int c : per_group) NE += c;
    std::mt19937 rng(977 + G * 7 + NE);
    std::vector<uint8_t> blobs((size_t) G * L.bytes);
    for (auto& v : blobs) v = (uint8_t) rng();
    for (size_t r = 0; r < (size_t) G * N; ++r)
        for (int b = 0; b < FF / 64; ++b) {
            const uint16_t d = f2h((float) (rng() % 1000 + 1) * 1e-5f);
            std::memcpy(&blobs[r * L.d_row + (size_t) b * 18], &d, 2);
        }
    std::vector<block_q8_1> h((size_t) NE * hb);
    for (auto& b : h) {
        b.ds = __halves2half2(__float2half((float) (rng() % 1000 + 1) * 1e-4f), __float2half(0.f));
        for (auto& q : b.qs) q = (int8_t) ((int) (rng() % 255) - 127);
    }
    std::vector<int32_t> start(G + 1), dst(NE);
    for (int g = 0, e = 0; g < G; ++g) { start[g] = e; e += per_group[g]; }
    start[G] = NE;
    for (int e = 0; e < NE; ++e) dst[e] = e;
    std::shuffle(dst.begin(), dst.end(), rng);
    std::vector<double> ref((size_t) NE * N), wd(FF);
    for (int g = 0; g < G; ++g)
        for (int r = 0; r < N; ++r) {
            const uint8_t* row = blobs.data() + (size_t) g * L.bytes + (size_t) r * L.d_row;
            for (int b = 0; b < FF / 64; ++b) dequant(42, row + (size_t) b * 18, wd.data() + 64 * b);
            for (int e = start[g]; e < start[g + 1]; ++e) {
                double sum = 0;
                for (int k = 0; k < FF; ++k) sum += wd[k] * (double) __low2float(h[(size_t) e * hb + k / 32].ds) * h[(size_t) e * hb + k / 32].qs[k % 32];
                ref[(size_t) dst[e] * N + r] = sum;
            }
        }
    uint8_t* dblob; unsigned long long* dptr; int32_t *dstart, *dn, *ddst; block_q8_1* dh; float* dout;
    std::vector<unsigned long long> ptr(G);
    CK(cudaMalloc(&dblob, blobs.size()));
    for (int g = 0; g < G; ++g) ptr[g] = (unsigned long long) (dblob + (size_t) g * L.bytes);
    CK(cudaMalloc(&dptr, G * 8)); CK(cudaMalloc(&dstart, (G + 1) * 4)); CK(cudaMalloc(&dn, 4)); CK(cudaMalloc(&ddst, NE * 4));
    CK(cudaMalloc(&dh, h.size() * sizeof(block_q8_1))); CK(cudaMalloc(&dout, (size_t) NE * N * 4));
    CK(cudaMemcpy(dblob, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dptr, ptr.data(), G * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dstart, start.data(), (G + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dn, &G, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddst, dst.data(), NE * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dh, h.data(), h.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
    iqgu60::launch_down(L, G + 3, 0, dptr, dstart, dn, ddst, dh, dout);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> o((size_t) NE * N);
    CK(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int e = 0; e < NE; ++e) {
        double scale = 0;
        for (int r = 0; r < N; ++r) scale = std::max(scale, std::fabs(ref[(size_t) e * N + r]));
        for (int r = 0; r < N; ++r) worst = std::max(worst, std::fabs(o[(size_t) e * N + r] - ref[(size_t) e * N + r]) / scale);
    }
    const bool ok = worst < 1e-5;
    std::printf("  parity Q2_0 down %2d groups, %2d entries: max rel err %.2e %s\n", G, NE, worst, ok ? "ok" : "FAIL");
    if (timing) {
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        for (int i = 0; i < 20; ++i) iqgu60::launch_down(L, G, 0, dptr, dstart, dn, ddst, dh, dout);
        cudaEventRecord(a);
        for (int i = 0; i < 300; ++i) iqgu60::launch_down(L, G, 0, dptr, dstart, dn, ddst, dh, dout);
        cudaEventRecord(b);
        CK(cudaEventSynchronize(b));
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        std::printf("  Q2_0 down G %2d entries %2d: %6.1f us (rows from L2 when they fit)\n", G, NE, 1e3 * ms / 300);
    }
    cudaFree(dblob); cudaFree(dptr); cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dh); cudaFree(dout);
    return ok;
}

int main() {
    CK(cudaMemcpyFromSymbol(h_iq2s, iq2s_grid, sizeof(h_iq2s)));
    CK(cudaMemcpyFromSymbol(h_iq3s, iq3s_grid, sizeof(h_iq3s)));
    CK(cudaMemcpyFromSymbol(h_iq3xxs, iq3xxs_grid, sizeof(h_iq3xxs)));
    std::printf("lanes per row: %d\n", iqgu60::tpr());
    bool ok = true;
    for (int t : {18, 21, 22, 42}) {
        ok &= parity(t, {1, 1, 1});
        ok &= parity(t, {2, 3, 1, 4, 5});
    }
    ok &= parity_down({1, 1, 1}, false);
    ok &= parity_down({2, 3, 1, 4, 5}, false);
    std::printf("speed (rows from DRAM):\n");
    for (int t : {22, 18, 21, 42}) {
        speed(t, 18, 1);
        speed(t, 18, 2);
        speed(t, 12, 3);
    }
    CK(cudaGetLastError());
    std::printf(ok ? "ALL OK\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
