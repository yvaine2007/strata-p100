// tools/kq_sm60_q6d_check.cu - parity and speed of the STRATA_KQ_SM60_Q6D=1 expert down kernel (src/kernels/cuda/kq_sm60.cuh,
// down_q6k_kernel) at Qwen3.6-35B-A3B's geometry (n_embd 2048 rows of n_ff 512 = two Q6_K super-blocks of 210 bytes).
//
// It includes the committed header, so the check covers the code the engine compiles.  Parity: random Q6_K super-blocks
// (any ql / qh / scale bits, a sane fp16 d) and random q8_1 activations, against a CPU double reference of ggml's
// dequantize_row_q6_K times q8_1's d * q, for groups of 1..5 entries and both row counts per lane group; every entry
// writes its own output row.  Speed: 8 / 18 groups x 1-3 entries, the rows from DRAM.  No CMake target; build by hand:
//
//   nvcc -O3 -arch=sm_60 -std=c++17 -Iinclude -Ithird_party/ggml -Isrc/kernels/cuda tools/kq_sm60_q6d_check.cu -o kq_sm60_q6d_check
//
// Run with STRATA_KQ_SM60_Q6D=1 (takes_down6 asks for it).  Exit status 0 = every output within tolerance, no CUDA error.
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
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

using strata::kernels::NativeExpertLayout;
#include "kq_sm60.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

static constexpr int N = 2048, FF = 512, SB = 210, ROW = 2 * SB;

static float h2f(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }
static uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }

// ggml's dequantize_row_q6_K for one 256-value super-block
static void dequant_q6k(const uint8_t* b, double* y) {
    const uint8_t *ql = b, *qh = b + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    const double d = h2f(uint16_t(b[208] | (b[209] << 8)));
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = int((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = int((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l] = d * sc[is] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}

static bool parity(const std::vector<int>& per_group, int rpw) {
    NativeExpertLayout L{};
    L.gu_type = 13; L.d_type = 14; L.n_embd = N; L.n_ff = FF;
    L.gu_row = 0; L.up_off = 0; L.d_row = ROW; L.down_off = 0; L.bytes = size_t(N) * ROW;
    const int G = int(per_group.size()), hb = FF / 32;
    int NE = 0;
    for (int c : per_group) NE += c;
    std::mt19937 rng(611 + G * 7 + NE + rpw);
    std::vector<uint8_t> blobs(size_t(G) * L.bytes);
    for (auto& v : blobs) v = uint8_t(rng());
    for (size_t o = 0; o < blobs.size(); o += SB) {
        const uint16_t d = f2h(float(rng() % 1000 + 1) * 1e-6f);
        std::memcpy(&blobs[o + 208], &d, 2);
    }
    std::vector<block_q8_1> h(size_t(NE) * hb);
    for (auto& b : h) {
        b.ds = __halves2half2(__float2half(float(rng() % 1000 + 1) * 1e-4f), __float2half(0.f));
        for (auto& q : b.qs) q = int8_t(int(rng() % 255) - 127);
    }
    std::vector<int32_t> start(G + 1), dst(NE);
    for (int g = 0, e = 0; g < G; ++g) { start[g] = e; e += per_group[g]; }
    start[G] = NE;
    for (int e = 0; e < NE; ++e) dst[e] = e;
    std::shuffle(dst.begin(), dst.end(), rng);
    std::vector<double> ref(size_t(NE) * N), wd(FF);
    for (int g = 0; g < G; ++g)
        for (int r = 0; r < N; ++r) {
            const uint8_t* row = blobs.data() + size_t(g) * L.bytes + size_t(r) * ROW;
            dequant_q6k(row, wd.data());
            dequant_q6k(row + SB, wd.data() + 256);
            for (int e = start[g]; e < start[g + 1]; ++e) {
                double s = 0;
                for (int k = 0; k < FF; ++k) s += wd[k] * double(__low2float(h[size_t(e) * hb + k / 32].ds)) * h[size_t(e) * hb + k / 32].qs[k % 32];
                ref[size_t(dst[e]) * N + r] = s;
            }
        }
    uint8_t* dblob; unsigned long long* dptr; int32_t *dstart, *dn, *ddst; block_q8_1* dh; float* dout;
    std::vector<unsigned long long> ptr(G);
    CK(cudaMalloc(&dblob, blobs.size()));
    for (int g = 0; g < G; ++g) ptr[g] = (unsigned long long) (dblob + size_t(g) * L.bytes);
    CK(cudaMalloc(&dptr, G * 8)); CK(cudaMalloc(&dstart, (G + 1) * 4)); CK(cudaMalloc(&dn, 4)); CK(cudaMalloc(&ddst, NE * 4));
    CK(cudaMalloc(&dh, h.size() * sizeof(block_q8_1))); CK(cudaMalloc(&dout, size_t(NE) * N * 4));
    CK(cudaMemcpy(dblob, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dptr, ptr.data(), G * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dstart, start.data(), (G + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dn, &G, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddst, dst.data(), NE * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dh, h.data(), h.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
    if (rpw == 1) kqsm60::launch_down6_rpw<1>(L, G + 3, 0, dptr, dstart, dn, ddst, dh, dout);
    else if (rpw == 4) kqsm60::launch_down6_rpw<4>(L, G + 3, 0, dptr, dstart, dn, ddst, dh, dout);
    else kqsm60::launch_down6_rpw<2>(L, G + 3, 0, dptr, dstart, dn, ddst, dh, dout);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> o(size_t(NE) * N);
    CK(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int e = 0; e < NE; ++e) {
        double scale = 0;
        for (int r = 0; r < N; ++r) scale = std::max(scale, std::fabs(ref[size_t(e) * N + r]));
        for (int r = 0; r < N; ++r) worst = std::max(worst, std::fabs(o[size_t(e) * N + r] - ref[size_t(e) * N + r]) / scale);
    }
    cudaFree(dblob); cudaFree(dptr); cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dh); cudaFree(dout);
    const bool ok = worst < 1e-5;
    std::printf("  parity Q6_K down, rows/lane group %d, %2d groups, %2d entries: max rel err %.2e %s\n", rpw, G, NE, worst, ok ? "ok" : "FAIL");
    return ok;
}

static void speed(int G, int T) {
    NativeExpertLayout L{};
    L.gu_type = 13; L.d_type = 14; L.n_embd = N; L.n_ff = FF; L.d_row = ROW; L.down_off = 0; L.bytes = size_t(N) * ROW;
    const int NE = G * T, hb = FF / 32;
    const int sets = std::max(1, int((256u << 20) / (size_t(G) * L.bytes)));   // rotate through 256 MiB
    uint8_t* dblob;
    CK(cudaMalloc(&dblob, size_t(sets) * G * L.bytes));
    {
        std::vector<uint8_t> hb8(size_t(sets) * G * L.bytes);
        std::mt19937 rng(9);
        for (auto& v : hb8) v = uint8_t(rng());
        for (size_t o = 0; o + SB <= hb8.size(); o += SB) { hb8[o + 208] = 0x00; hb8[o + 209] = 0x14; }
        CK(cudaMemcpy(dblob, hb8.data(), hb8.size(), cudaMemcpyHostToDevice));
    }
    std::vector<unsigned long long> ptr(size_t(sets) * G);
    for (size_t i = 0; i < ptr.size(); ++i) ptr[i] = (unsigned long long) (dblob + i * L.bytes);
    std::vector<int32_t> start(G + 1), dst(NE);
    for (int g = 0; g <= G; ++g) start[g] = g * T;
    for (int e = 0; e < NE; ++e) dst[e] = e;
    unsigned long long* dptr; int32_t *dstart, *dn, *ddst; block_q8_1* dh; float* dout;
    CK(cudaMalloc(&dptr, ptr.size() * 8)); CK(cudaMalloc(&dstart, (G + 1) * 4)); CK(cudaMalloc(&dn, 4)); CK(cudaMalloc(&ddst, NE * 4));
    CK(cudaMalloc(&dh, size_t(NE) * hb * sizeof(block_q8_1))); CK(cudaMalloc(&dout, size_t(NE) * N * 4));
    CK(cudaMemset(dh, 1, size_t(NE) * hb * sizeof(block_q8_1)));
    CK(cudaMemcpy(dptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dstart, start.data(), (G + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dn, &G, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddst, dst.data(), NE * 4, cudaMemcpyHostToDevice));
    auto run = [&](int i) { kqsm60::launch_down_q6k(L, G, 0, dptr + size_t(i % sets) * G, dstart, dn, ddst, dh, dout); };
    for (int i = 0; i < sets; ++i) run(i);
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    const int reps = std::max(300, 2 * sets);
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) run(i);
    cudaEventRecord(b);
    CK(cudaEventSynchronize(b));
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    const double us = 1e3 * ms / reps;
    std::printf("  Q6_K down G %2d T %d: %6.1f us (%3.0f GB/s)\n", G, T, us, double(G) * L.bytes / us / 1e3);
    cudaFree(dblob); cudaFree(dptr); cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dh); cudaFree(dout);
}

int main() {
    if (!kqsm60::q6d_on()) { std::printf("set STRATA_KQ_SM60_Q6D=1\n"); return 1; }
    bool ok = true;
    for (int rpw : {1, 2, 4}) {
        ok &= parity({1, 1, 1}, rpw);
        ok &= parity({2, 3, 1, 4, 5}, rpw);
    }
    std::printf("speed (rows from DRAM, rows/lane group %d):\n", kqsm60::rpw());
    speed(8, 1);
    speed(18, 1);
    speed(18, 2);
    speed(12, 3);
    CK(cudaGetLastError());
    std::printf(ok ? "ALL OK\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
