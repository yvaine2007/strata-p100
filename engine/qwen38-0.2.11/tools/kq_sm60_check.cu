// tools/kq_sm60_check.cu - parity and speed of the STRATA_KQ_SM60=1 expert kernels (src/kernels/cuda/kq_sm60.cuh) on
// Qwen3.6-35B-A3B's geometry (n_embd 2048, n_ff 512): Q4_K and Q5_K gate+up, Q5_K down.
//
// It includes the committed header, so the check covers the code the engine compiles.  Parity: random K-quant
// super-blocks (any scale / min bits, fp16 d / dmin) and random q8_1 activations -> the kernels, against a CPU double
// reference of the dequantized weights times the dequantized activations (ggml's dequantize_row_q4_K / _q5_K and
// q8_1's d * q), for 8 experts with one entry each (a decode step) and for 3 entries on one expert.  Speed: the
// experts rotated through 1 GiB so the weights come from DRAM, as in the engine.  No CMake target; build by hand:
//
//   nvcc -O3 -arch=sm_60 -std=c++17 -Iinclude -Ithird_party/ggml -Isrc/kernels/cuda tools/kq_sm60_check.cu -o kq_sm60_check
//
// Exit status 0 = every output within tolerance (relative to the row's sum of |w x|) and no CUDA error.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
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

static constexpr int N = 2048, FF = 512;

static float h2f(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }
static uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }

static void scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// one 256-value super-block of type t (12 Q4_K, 13 Q5_K) -> 256 doubles
static void dequant(int t, const uint8_t* b, double* y) {
    const double d = h2f(*(const uint16_t*) b), mn = h2f(*(const uint16_t*) (b + 2));
    const uint8_t* sc = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* ql = b + (t == 12 ? 16 : 48);
    for (int p = 0; p < 4; ++p) {
        int s0, m0, s1, m1;
        scale_min(2 * p, sc, s0, m0);
        scale_min(2 * p + 1, sc, s1, m1);
        for (int l = 0; l < 32; ++l) {
            int lo = ql[32 * p + l] & 0xF, hi = ql[32 * p + l] >> 4;
            if (t == 13) {
                lo += (qh[l] >> (2 * p)) & 1 ? 16 : 0;
                hi += (qh[l] >> (2 * p + 1)) & 1 ? 16 : 0;
            }
            y[64 * p + l] = d * s0 * lo - mn * m0;
            y[64 * p + 32 + l] = d * s1 * hi - mn * m1;
        }
    }
}

static void random_sb(int t, uint8_t* b, std::mt19937& rng) {
    const int bytes = t == 12 ? 144 : 176;
    for (int i = 0; i < bytes; ++i) b[i] = uint8_t(rng());
    std::uniform_real_distribution<float> u(0.0005f, 0.02f);
    *(uint16_t*) b = f2h(u(rng));
    *(uint16_t*) (b + 2) = f2h(u(rng));
}

static void random_q8_1(block_q8_1* x, int nb, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(0.002f, 0.05f);
    for (int i = 0; i < nb; ++i) {
        int sum = 0;
        for (int j = 0; j < 32; ++j) { x[i].qs[j] = int8_t(int(rng() % 255) - 127); sum += x[i].qs[j]; }
        const float d = u(rng);
        x[i].ds = __floats2half2_rn(d, d * float(sum));
    }
}

static double x_of(const block_q8_1* x, int i) { return (double) __low2float(x[i / 32].ds) * x[i / 32].qs[i % 32]; }

int main() {
    std::mt19937 rng(316);
    int fails = 0;
    for (int gt : {12, 13}) {
        NativeExpertLayout L;
        L.gu_type = gt; L.d_type = 13; L.n_embd = N; L.n_ff = FF;
        L.gu_row = size_t(N / 256) * (gt == 12 ? 144 : 176);
        L.d_row = size_t(FF / 256) * 176;
        L.up_off = size_t(FF) * L.gu_row;
        L.down_off = 2 * L.up_off;
        L.bytes = L.down_off + size_t(N) * L.d_row;
        const int E = 8;                                    // experts in the call
        std::vector<uint8_t> blobs(size_t(E) * L.bytes);
        for (int e = 0; e < E; ++e) {
            uint8_t* b = blobs.data() + size_t(e) * L.bytes;
            for (size_t o = 0; o < L.down_off; o += (gt == 12 ? 144 : 176)) random_sb(gt, b + o, rng);
            for (size_t o = L.down_off; o < L.bytes; o += 176) random_sb(13, b + o, rng);
        }
        // a decode step: 8 groups of one entry (token 0); then one group of 3 entries (tokens 0, 1, 2)
        for (int cfg = 0; cfg < 2; ++cfg) {
            const int ng = cfg == 0 ? E : 1, nent = cfg == 0 ? E : 3, ntok = cfg == 0 ? 1 : 3;
            std::vector<block_q8_1> X(size_t(ntok) * (N / 32));
            random_q8_1(X.data(), int(X.size()), rng);
            std::vector<unsigned long long> gp(ng);
            std::vector<int32_t> gs(ng + 1), et(nent), ed(nent);
            uint8_t* dblobs;
            CK(cudaMalloc(&dblobs, blobs.size()));
            CK(cudaMemcpy(dblobs, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
            for (int g = 0; g < ng; ++g) { gp[g] = (unsigned long long) (dblobs + size_t(g) * L.bytes); gs[g] = cfg == 0 ? g : 0; }
            gs[ng] = nent;
            for (int e = 0; e < nent; ++e) { et[e] = cfg == 0 ? 0 : e; ed[e] = nent - 1 - e; }
            // the down's input: random q8_1 rows per entry (the kernel takes them as given)
            std::vector<block_q8_1> H(size_t(nent) * (FF / 32));
            random_q8_1(H.data(), int(H.size()), rng);
            unsigned long long* dgp; int32_t *dgs, *dng, *det, *ded; block_q8_1 *dX, *dH; float *dg, *du, *dout;
            CK(cudaMalloc(&dgp, gp.size() * 8)); CK(cudaMalloc(&dgs, gs.size() * 4)); CK(cudaMalloc(&dng, 4));
            CK(cudaMalloc(&det, et.size() * 4)); CK(cudaMalloc(&ded, ed.size() * 4));
            CK(cudaMalloc(&dX, X.size() * sizeof(block_q8_1))); CK(cudaMalloc(&dH, H.size() * sizeof(block_q8_1)));
            CK(cudaMalloc(&dg, size_t(nent) * FF * 4)); CK(cudaMalloc(&du, size_t(nent) * FF * 4)); CK(cudaMalloc(&dout, size_t(nent) * N * 4));
            CK(cudaMemcpy(dgp, gp.data(), gp.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dgs, gs.data(), gs.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dng, &ng, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(det, et.data(), et.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ded, ed.data(), ed.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dX, X.data(), X.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dH, H.data(), H.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
            for (int rpw : {1, 2, 4, 8}) {
                setenv("STRATA_KQ_SM60_RPW", std::to_string(rpw).c_str(), 1);
                CK(cudaMemset(dg, 0, size_t(nent) * FF * 4)); CK(cudaMemset(du, 0, size_t(nent) * FF * 4)); CK(cudaMemset(dout, 0, size_t(nent) * N * 4));
                switch (rpw) {   // (rpw() is decided once per process: launch each width directly)
                    case 1: kqsm60::launch_gu_rpw<1>(L, ng, 0, dgp, dgs, dng, det, dX, dg, du); kqsm60::launch_down_rpw<1>(L, ng, 0, dgp, dgs, dng, ded, dH, dout); break;
                    case 2: kqsm60::launch_gu_rpw<2>(L, ng, 0, dgp, dgs, dng, det, dX, dg, du); kqsm60::launch_down_rpw<2>(L, ng, 0, dgp, dgs, dng, ded, dH, dout); break;
                    case 4: kqsm60::launch_gu_rpw<4>(L, ng, 0, dgp, dgs, dng, det, dX, dg, du); kqsm60::launch_down_rpw<4>(L, ng, 0, dgp, dgs, dng, ded, dH, dout); break;
                    default: kqsm60::launch_gu_rpw<8>(L, ng, 0, dgp, dgs, dng, det, dX, dg, du); kqsm60::launch_down_rpw<8>(L, ng, 0, dgp, dgs, dng, ded, dH, dout); break;
                }
                CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
                std::vector<float> G(size_t(nent) * FF), U(size_t(nent) * FF), O(size_t(nent) * N);
                CK(cudaMemcpy(G.data(), dg, G.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(U.data(), du, U.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(O.data(), dout, O.size() * 4, cudaMemcpyDeviceToHost));
                double worst = 0;
                std::vector<double> w(256);
                for (int g = 0; g < ng; ++g) {
                    const uint8_t* b = blobs.data() + size_t(g) * L.bytes;
                    for (int e = gs[g]; e < gs[g + 1]; ++e) {
                        const block_q8_1* xt = X.data() + size_t(et[e]) * (N / 32);
                        for (int r = 0; r < 2 * FF; ++r) {   // gate rows, then up rows
                            const uint8_t* row = b + (r < FF ? 0 : L.up_off) + size_t(r % FF) * L.gu_row;
                            double ref = 0, mag = 0;
                            for (int s = 0; s < N / 256; ++s) {
                                dequant(gt, row + size_t(s) * (gt == 12 ? 144 : 176), w.data());
                                for (int i = 0; i < 256; ++i) { const double v = w[i] * x_of(xt, 256 * s + i); ref += v; mag += std::fabs(v); }
                            }
                            const double got = r < FF ? G[size_t(e) * FF + r] : U[size_t(e) * FF + r - FF];
                            worst = std::max(worst, std::fabs(got - ref) / std::max(mag, 1e-30));
                        }
                        const block_q8_1* ht = H.data() + size_t(e) * (FF / 32);
                        for (int r = 0; r < N; ++r) {
                            const uint8_t* row = b + L.down_off + size_t(r) * L.d_row;
                            double ref = 0, mag = 0;
                            for (int s = 0; s < FF / 256; ++s) {
                                dequant(13, row + size_t(s) * 176, w.data());
                                for (int i = 0; i < 256; ++i) { const double v = w[i] * x_of(ht, 256 * s + i); ref += v; mag += std::fabs(v); }
                            }
                            const double got = O[size_t(ed[e]) * N + r];
                            worst = std::max(worst, std::fabs(got - ref) / std::max(mag, 1e-30));
                        }
                    }
                }
                const bool ok = worst < 1e-5;
                fails += !ok;
                std::printf("gate/up %s, down Q5_K, %s, rows/warp %d: worst |err| / sum|w x| %.2e %s\n", gt == 12 ? "Q4_K" : "Q5_K",
                            cfg == 0 ? "8 experts x 1 entry" : "1 expert x 3 entries", rpw, worst, ok ? "ok" : "FAIL");
            }
            cudaFree(dgp); cudaFree(dgs); cudaFree(dng); cudaFree(det); cudaFree(ded); cudaFree(dX); cudaFree(dH);
            cudaFree(dg); cudaFree(du); cudaFree(dout); cudaFree(dblobs);
        }
        // speed: 8 experts per call rotated through ~1 GiB of distinct blobs (a decode step's layer, weights from DRAM)
        const int R = int((1ull << 30) / L.bytes / 8);
        uint8_t* big;
        CK(cudaMalloc(&big, size_t(R) * 8 * L.bytes));
        for (int i = 0; i < R * 8; ++i) CK(cudaMemcpy(big + size_t(i) * L.bytes, blobs.data() + size_t(i % 8) * L.bytes, L.bytes, cudaMemcpyHostToDevice));
        std::vector<unsigned long long> gp(size_t(R) * 8);
        for (size_t i = 0; i < gp.size(); ++i) gp[i] = (unsigned long long) (big + i * L.bytes);
        std::vector<int32_t> gs(9), z(8, 0), ed(8);
        for (int g = 0; g <= 8; ++g) gs[g] = g;
        for (int e = 0; e < 8; ++e) ed[e] = e;
        unsigned long long* dgp; int32_t *dgs, *dng, *dz, *ded; block_q8_1 *dX, *dH; float *dg, *du, *dout;
        const int ng = 8;
        CK(cudaMalloc(&dgp, gp.size() * 8)); CK(cudaMalloc(&dgs, 36)); CK(cudaMalloc(&dng, 4)); CK(cudaMalloc(&dz, 32)); CK(cudaMalloc(&ded, 32));
        CK(cudaMalloc(&dX, (N / 32) * sizeof(block_q8_1))); CK(cudaMalloc(&dH, 8 * (FF / 32) * sizeof(block_q8_1)));
        CK(cudaMalloc(&dg, 8 * FF * 4)); CK(cudaMalloc(&du, 8 * FF * 4)); CK(cudaMalloc(&dout, 8 * N * 4));
        CK(cudaMemcpy(dgp, gp.data(), gp.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dgs, gs.data(), 36, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dng, &ng, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dz, z.data(), 32, cudaMemcpyHostToDevice)); CK(cudaMemcpy(ded, ed.data(), 32, cudaMemcpyHostToDevice));
        CK(cudaMemset(dX, 0, (N / 32) * sizeof(block_q8_1))); CK(cudaMemset(dH, 0, 8 * (FF / 32) * sizeof(block_q8_1)));
        for (int rpw : {1, 2, 4, 8}) {
            cudaEvent_t a, b2;
            CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b2));
            float gu_ms = 0, dn_ms = 0;
            for (int pass = 0; pass < 2; ++pass)
                for (int i = 0; i < R; ++i) {
                    const unsigned long long* p = dgp + size_t(i) * 8;
                    CK(cudaEventRecord(a));
                    switch (rpw) {
                        case 1: kqsm60::launch_gu_rpw<1>(L, 8, 0, p, dgs, dng, dz, dX, dg, du); break;
                        case 2: kqsm60::launch_gu_rpw<2>(L, 8, 0, p, dgs, dng, dz, dX, dg, du); break;
                        case 4: kqsm60::launch_gu_rpw<4>(L, 8, 0, p, dgs, dng, dz, dX, dg, du); break;
                        default: kqsm60::launch_gu_rpw<8>(L, 8, 0, p, dgs, dng, dz, dX, dg, du); break;
                    }
                    CK(cudaEventRecord(b2)); CK(cudaEventSynchronize(b2));
                    float t; CK(cudaEventElapsedTime(&t, a, b2)); if (pass) gu_ms += t;
                    CK(cudaEventRecord(a));
                    switch (rpw) {
                        case 1: kqsm60::launch_down_rpw<1>(L, 8, 0, p, dgs, dng, ded, dH, dout); break;
                        case 2: kqsm60::launch_down_rpw<2>(L, 8, 0, p, dgs, dng, ded, dH, dout); break;
                        case 4: kqsm60::launch_down_rpw<4>(L, 8, 0, p, dgs, dng, ded, dH, dout); break;
                        default: kqsm60::launch_down_rpw<8>(L, 8, 0, p, dgs, dng, ded, dH, dout); break;
                    }
                    CK(cudaEventRecord(b2)); CK(cudaEventSynchronize(b2));
                    CK(cudaEventElapsedTime(&t, a, b2)); if (pass) dn_ms += t;
                }
            const double gub = 8.0 * double(L.down_off), dnb = 8.0 * double(L.bytes - L.down_off);
            std::printf("speed gate/up %s rows/warp %d: gate/up %.1f us/layer (%.0f GB/s), down Q5_K %.1f us/layer (%.0f GB/s)\n",
                        gt == 12 ? "Q4_K" : "Q5_K", rpw, 1000.0 * gu_ms / R, gub / (gu_ms / R * 1e6), 1000.0 * dn_ms / R,
                        dnb / (dn_ms / R * 1e6));
        }
        cudaFree(big); cudaFree(dgp); cudaFree(dgs); cudaFree(dng); cudaFree(dz); cudaFree(ded); cudaFree(dX); cudaFree(dH);
        cudaFree(dg); cudaFree(du); cudaFree(dout);
    }
    CK(cudaGetLastError());
    std::printf(fails ? "FAILED: %d case(s)\n" : "ALL OK\n", fails);
    return fails ? 1 : 0;
}
