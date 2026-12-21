// tools/kq_sm60_w_check.cu - parity and speed of kq_sm60.cuh's Qwen3.8-Flash-Next expert kernels (STRATA_KQ_SM60=1):
// Q4_K gate+up at n_embd 2560 and Q5_1 down at n_ff 640, with 1, 3 and 5 entries per expert (verify windows).
// Random blocks and q8_1 activations against a CPU double reference (ggml's dequantize_row_q4_K / q5_1 times q8_1's
// d * q).  Speed: 10 experts a layer rotated through ~1 GiB so the weights come from DRAM.  Build by hand:
//
//   nvcc -O3 -arch=sm_60 -std=c++17 -Iinclude -Ithird_party/ggml -Isrc/kernels/cuda tools/kq_sm60_w_check.cu -o kq_sm60_w_check
//
// Exit status 0 = every output within 1e-5 of the row's sum of |w x| and no CUDA error.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/iq_kernels.hpp"
#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"

using strata::kernels::NativeExpertLayout;
#include "kq_sm60.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

static constexpr int N = 2560, FF = 640;
static float h2f(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }
static uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }
static void scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static void dq_q4k(const uint8_t* b, double* y) {   // 256 values
    const double d = h2f(*(const uint16_t*) b), mn = h2f(*(const uint16_t*) (b + 2));
    for (int p = 0; p < 4; ++p) {
        int s0, m0, s1, m1;
        scale_min(2 * p, b + 4, s0, m0);
        scale_min(2 * p + 1, b + 4, s1, m1);
        for (int l = 0; l < 32; ++l) {
            y[64 * p + l] = d * s0 * (b[16 + 32 * p + l] & 0xF) - mn * m0;
            y[64 * p + 32 + l] = d * s1 * (b[16 + 32 * p + l] >> 4) - mn * m1;
        }
    }
}
static void dq_q51(const uint8_t* b, double* y) {   // 32 values
    const double d = h2f(*(const uint16_t*) b), m = h2f(*(const uint16_t*) (b + 2));
    uint32_t qh; std::memcpy(&qh, b + 4, 4);
    for (int j = 0; j < 16; ++j) {
        y[j] = d * ((b[8 + j] & 0xF) | (((qh >> j) & 1) << 4)) + m;
        y[j + 16] = d * ((b[8 + j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) + m;
    }
}
static void rnd_bytes(uint8_t* b, int n, std::mt19937& r) { for (int i = 0; i < n; ++i) b[i] = uint8_t(r()); }
static void rnd_q8_1(block_q8_1* x, int nb, std::mt19937& r) {
    std::uniform_real_distribution<float> u(0.002f, 0.05f);
    for (int i = 0; i < nb; ++i) {
        int s = 0;
        for (int j = 0; j < 32; ++j) { x[i].qs[j] = int8_t(int(r() % 255) - 127); s += x[i].qs[j]; }
        const float d = u(r);
        x[i].ds = __floats2half2_rn(d, d * float(s));
    }
}
static double xv(const block_q8_1* x, int i) { return (double) __low2float(x[i / 32].ds) * x[i / 32].qs[i % 32]; }

int main() {
    std::mt19937 rng(838);
    NativeExpertLayout L;
    L.gu_type = 12; L.d_type = 7; L.n_embd = N; L.n_ff = FF;
    L.gu_row = (N / 256) * 144; L.d_row = (FF / 32) * 24;
    L.up_off = size_t(FF) * L.gu_row; L.down_off = 2 * L.up_off; L.bytes = L.down_off + size_t(N) * L.d_row;
    const int E = 10;
    std::vector<uint8_t> blobs(size_t(E) * L.bytes);
    std::uniform_real_distribution<float> sc(0.0005f, 0.02f);
    for (int e = 0; e < E; ++e) {
        uint8_t* b = blobs.data() + size_t(e) * L.bytes;
        for (size_t o = 0; o < L.down_off; o += 144) { rnd_bytes(b + o, 144, rng); *(uint16_t*) (b + o) = f2h(sc(rng)); *(uint16_t*) (b + o + 2) = f2h(sc(rng)); }
        for (size_t o = L.down_off; o < L.bytes; o += 24) { rnd_bytes(b + o, 24, rng); *(uint16_t*) (b + o) = f2h(sc(rng)); *(uint16_t*) (b + o + 2) = f2h(sc(rng)); }
    }
    uint8_t* dbl; CK(cudaMalloc(&dbl, blobs.size())); CK(cudaMemcpy(dbl, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
    int fails = 0;
    for (int per : {1, 3, 5}) {   // entries per expert (a window of `per` tokens, every token routed to every expert)
        const int ng = E, nent = E * per, ntok = per;
        std::vector<block_q8_1> X(size_t(ntok) * (N / 32)), H(size_t(nent) * (FF / 32));
        rnd_q8_1(X.data(), int(X.size()), rng); rnd_q8_1(H.data(), int(H.size()), rng);
        std::vector<unsigned long long> gp(ng); std::vector<int32_t> gs(ng + 1), et(nent), ed(nent);
        for (int g = 0; g < ng; ++g) { gp[g] = (unsigned long long) (dbl + size_t(g) * L.bytes); gs[g] = g * per; }
        gs[ng] = nent;
        for (int e = 0; e < nent; ++e) { et[e] = e % per; ed[e] = nent - 1 - e; }
        unsigned long long* dgp; int32_t *dgs, *dng, *det, *ded; block_q8_1 *dX, *dH; float *dg, *du, *dout;
        CK(cudaMalloc(&dgp, ng * 8)); CK(cudaMalloc(&dgs, (ng + 1) * 4)); CK(cudaMalloc(&dng, 4)); CK(cudaMalloc(&det, nent * 4)); CK(cudaMalloc(&ded, nent * 4));
        CK(cudaMalloc(&dX, X.size() * sizeof(block_q8_1))); CK(cudaMalloc(&dH, H.size() * sizeof(block_q8_1)));
        CK(cudaMalloc(&dg, size_t(nent) * FF * 4)); CK(cudaMalloc(&du, size_t(nent) * FF * 4)); CK(cudaMalloc(&dout, size_t(nent) * N * 4));
        CK(cudaMemcpy(dgp, gp.data(), ng * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dgs, gs.data(), (ng + 1) * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dng, &ng, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(det, et.data(), nent * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ded, ed.data(), nent * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dX, X.data(), X.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dH, H.data(), H.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
        kqsm60::launch_gu_w(L, ng, 0, dgp, dgs, dng, det, dX, dg, du);
        kqsm60::launch_down_q51_w(L, ng, 0, dgp, dgs, dng, ded, dH, dout);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<float> G(size_t(nent) * FF), U(G.size()), O(size_t(nent) * N);
        CK(cudaMemcpy(G.data(), dg, G.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(U.data(), du, U.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(O.data(), dout, O.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0; std::vector<double> w(256);
        for (int g = 0; g < ng; ++g) {
            const uint8_t* b = blobs.data() + size_t(g) * L.bytes;
            for (int e = gs[g]; e < gs[g + 1]; ++e) {
                const block_q8_1* xt = X.data() + size_t(et[e]) * (N / 32);
                for (int r = 0; r < 2 * FF; r += 7) {   // every 7th row
                    const uint8_t* row = b + (r < FF ? 0 : L.up_off) + size_t(r % FF) * L.gu_row;
                    double ref = 0, mag = 0;
                    for (int s = 0; s < N / 256; ++s) { dq_q4k(row + s * 144, w.data()); for (int i = 0; i < 256; ++i) { const double v = w[i] * xv(xt, 256 * s + i); ref += v; mag += std::fabs(v); } }
                    const double got = r < FF ? G[size_t(e) * FF + r] : U[size_t(e) * FF + r - FF];
                    worst = std::max(worst, std::fabs(got - ref) / std::max(mag, 1e-30));
                }
                const block_q8_1* ht = H.data() + size_t(e) * (FF / 32);
                for (int r = 0; r < N; r += 7) {
                    const uint8_t* row = b + L.down_off + size_t(r) * L.d_row;
                    double ref = 0, mag = 0;
                    for (int k = 0; k < FF / 32; ++k) { dq_q51(row + k * 24, w.data()); for (int i = 0; i < 32; ++i) { const double v = w[i] * xv(ht, 32 * k + i); ref += v; mag += std::fabs(v); } }
                    worst = std::max(worst, std::fabs(O[size_t(ed[e]) * N + r] - ref) / std::max(mag, 1e-30));
                }
            }
        }
        const bool ok = worst < 1e-5; fails += !ok;
        std::printf("Q4_K gate/up + Q5_1 down, 10 experts x %d entries: worst |err| / sum|w x| %.2e %s\n", per, worst, ok ? "ok" : "FAIL");
        // speed: the same call over distinct copies of the experts (~1 GiB) so the weights come from DRAM
        const int R = int((1ull << 30) / (size_t(E) * L.bytes));
        uint8_t* big; CK(cudaMalloc(&big, size_t(R) * E * L.bytes));
        for (int i = 0; i < R; ++i) CK(cudaMemcpy(big + size_t(i) * E * L.bytes, dbl, size_t(E) * L.bytes, cudaMemcpyDeviceToDevice));
        std::vector<unsigned long long> gpb(size_t(R) * E);
        for (size_t i = 0; i < gpb.size(); ++i) gpb[i] = (unsigned long long) (big + i * L.bytes);
        unsigned long long* dgpb; CK(cudaMalloc(&dgpb, gpb.size() * 8)); CK(cudaMemcpy(dgpb, gpb.data(), gpb.size() * 8, cudaMemcpyHostToDevice));
        cudaEvent_t a, z; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&z));
        float gu_ms = 0, dn_ms = 0, t;
        for (int pass = 0; pass < 2; ++pass)
            for (int i = 0; i < R; ++i) {
                CK(cudaEventRecord(a)); kqsm60::launch_gu_w(L, ng, 0, dgpb + size_t(i) * E, dgs, dng, det, dX, dg, du); CK(cudaEventRecord(z)); CK(cudaEventSynchronize(z));
                CK(cudaEventElapsedTime(&t, a, z)); if (pass) gu_ms += t;
                CK(cudaEventRecord(a)); kqsm60::launch_down_q51_w(L, ng, 0, dgpb + size_t(i) * E, dgs, dng, ded, dH, dout); CK(cudaEventRecord(z)); CK(cudaEventSynchronize(z));
                CK(cudaEventElapsedTime(&t, a, z)); if (pass) dn_ms += t;
            }
        std::printf("   speed, %d entries/expert: gate/up %.1f us (%.0f GB/s), down %.1f us (%.0f GB/s) per 10-expert layer\n", per,
                    1000.0 * gu_ms / R, 10.0 * L.down_off / (gu_ms / R * 1e6), 1000.0 * dn_ms / R, 10.0 * (L.bytes - L.down_off) / (dn_ms / R * 1e6));
        cudaFree(big); cudaFree(dgpb); cudaFree(dgp); cudaFree(dgs); cudaFree(dng); cudaFree(det); cudaFree(ded); cudaFree(dX); cudaFree(dH);
        cudaFree(dg); cudaFree(du); cudaFree(dout);
    }
    std::printf(fails ? "FAILED\n" : "ALL OK\n");
    return fails ? 1 : 0;
}
