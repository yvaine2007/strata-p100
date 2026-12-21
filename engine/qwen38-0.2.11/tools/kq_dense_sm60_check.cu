// tools/kq_dense_sm60_check.cu - parity and speed of the STRATA_KQ_DENSE_SM60=1 kernels (src/kernels/cuda/kq_dense_sm60.cuh)
// for Q6_K, Q5_K, Q4_K and IQ4_XS on the dense shapes of the ISTA-DASLab Qwen3.8-Flash-Next IQ3_S pack (hidden 2560).
//
// It includes the committed header, so the check covers the code the engine compiles.  Parity: random weights in GGUF
// blocks, dequantized on the CPU the way ggml's dequantize_row_* does, against the kernel for 1..6 columns, as a double
// sum of w * dx * xq (max relative error < 1e-5).  Speed: a 1 GiB rotation so the weights come from DRAM, as in the
// engine.  No CMake target; build by hand:
//
//   nvcc -O3 -arch=sm_60 -std=c++17 -Iinclude -Isrc/kernels/cuda tools/kq_dense_sm60_check.cu -o kq_dense_sm60_check && ./kq_dense_sm60_check
//
// Exit status 0 = every case within tolerance and no CUDA error.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
struct Q81Block { half2 ds; int8_t qs[32]; };
#include "strata/kernels/dp4a.hpp"
#include "kq_dense_sm60.cuh"

static int bytes_of(int t) { return t == 14 ? 210 : t == 13 ? 176 : t == 12 ? 144 : 136; }
static const char* name_of(int t) { return t == 14 ? "Q6_K" : t == 13 ? "Q5_K" : t == 12 ? "Q4_K" : "IQ4_XS"; }
static float hf(const uint8_t* p) { half h; memcpy(&h, p, 2); return __half2float(h); }
static void get_scale_min_k4(int j, const uint8_t* q, int* d, int* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// one block's 256 weights, as ggml's dequantize_row_* computes them
static void dequant(int t, const uint8_t* b, double* y) {
    if (t == 14) {
        const double d = hf(b + 208);
        const uint8_t* ql = b; const uint8_t* qh = b + 128; const int8_t* sc = (const int8_t*) (b + 192);
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                y[n + l] = d * sc[is] * (((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                y[n + l + 32] = d * sc[is + 2] * (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                y[n + l + 64] = d * sc[is + 4] * (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                y[n + l + 96] = d * sc[is + 6] * (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
            ql += 64; qh += 32; sc += 8;
        }
    } else if (t == 13 || t == 12) {
        const double d = hf(b), dmin = hf(b + 2);
        const uint8_t* scales = b + 4;
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + (t == 13 ? 48 : 16);
        int is = 0; uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            int sc, m; get_scale_min_k4(is, scales, &sc, &m); const double d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4(is + 1, scales, &sc, &m); const double d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) y[j + l] = d1 * ((ql[l] & 0xF) + (t == 13 && (qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * ((ql[l] >> 4) + (t == 13 && (qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    } else {
        const double d = hf(b);
        uint16_t sh; memcpy(&sh, b + 2, 2);
        const uint8_t* sl = b + 4; const uint8_t* qs = b + 8;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((sh >> 2 * ib) & 3) << 4);
            const double dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) { y[32 * ib + j] = dl * kv[qs[j] & 0xf]; y[32 * ib + j + 16] = dl * kv[qs[j] >> 4]; }
            qs += 16;
        }
    }
}

static void sane_header(int t, uint8_t* b) {
    const half d = __float2half((rand() % 1000 + 1) * 1e-5f), m = __float2half((rand() % 1000 + 1) * 1e-5f);
    if (t == 14) memcpy(b + 208, &d, 2);
    else if (t == 13 || t == 12) { memcpy(b, &d, 2); memcpy(b + 2, &m, 2); }
    else memcpy(b, &d, 2);
}

static bool parity(int t, int n_in, int n_out, int ncols) {
    const int nb = n_in / 256, nb32 = n_in / 32, bb = bytes_of(t);
    std::vector<uint8_t> w((size_t) n_out * nb * bb);
    std::vector<Q81Block> x((size_t) ncols * nb32);
    srand(t * 1000 + n_in * 7 + n_out + ncols);
    for (auto& v : w) v = (uint8_t) (rand() & 255);
    for (size_t b = 0; b < (size_t) n_out * nb; ++b) sane_header(t, &w[b * bb]);
    for (auto& b : x) { b.ds = __halves2half2(__float2half((rand() % 1000 + 1) * 1e-4f), __float2half(0.f)); for (auto& q : b.qs) q = (int8_t) (rand() % 255 - 127); }
    std::vector<double> ref((size_t) ncols * n_out, 0.0), wd(256);
    for (int r = 0; r < n_out; ++r)
        for (int b = 0; b < nb; ++b) {
            dequant(t, &w[((size_t) r * nb + b) * bb], wd.data());
            for (int j = 0; j < ncols; ++j) {
                double s = 0;
                for (int i = 0; i < 256; ++i) {
                    const int k = 256 * b + i;
                    const Q81Block& xb = x[(size_t) j * nb32 + k / 32];
                    s += wd[i] * (double) __low2float(xb.ds) * xb.qs[k % 32];
                }
                ref[(size_t) j * n_out + r] += s;
            }
        }
    uint8_t* dw; Q81Block* dx; float* dy;
    CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dx, x.size() * sizeof(Q81Block))); CK(cudaMalloc(&dy, ref.size() * 4));
    CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * sizeof(Q81Block), cudaMemcpyHostToDevice));
    if (!kqdsm60::launch(t, dw, dx, dy, n_in, n_out, ncols, 0)) { printf("  %s %d x %d, %d col: not taken FAIL\n", name_of(t), n_in, n_out, ncols); return false; }
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> got(ref.size());
    CK(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0, scale = 0;
    for (double v : ref) scale = std::max(scale, std::fabs(v));
    for (size_t i = 0; i < ref.size(); ++i) worst = std::max(worst, std::fabs(got[i] - ref[i]) / scale);
    CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dy));
    const bool ok = worst < 1e-5;
    printf("  parity %-6s %5d -> %5d, %d col: max rel err %.2e %s\n", name_of(t), n_in, n_out, ncols, worst, ok ? "ok" : "FAIL");
    return ok;
}

static void speed(int t, const char* name, int n_in, int n_out, int ncols) {
    const size_t mat = (size_t) n_out * (n_in / 256) * bytes_of(t);
    const int copies = (int) std::max<size_t>(1, ((size_t) 1 << 30) / mat);
    uint8_t* dw; Q81Block* dx; float* dy;
    CK(cudaMalloc(&dw, mat * copies)); CK(cudaMemset(dw, 0x11, mat * copies));
    CK(cudaMalloc(&dx, (size_t) ncols * (n_in / 32) * sizeof(Q81Block))); CK(cudaMemset(dx, 1, (size_t) ncols * (n_in / 32) * sizeof(Q81Block)));
    CK(cudaMalloc(&dy, (size_t) ncols * n_out * 4));
    for (int i = 0; i < copies; ++i) kqdsm60::launch(t, dw + i * mat, dx, dy, n_in, n_out, ncols, 0);
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    const int reps = std::max(3 * copies, 30);
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) kqdsm60::launch(t, dw + (i % copies) * mat, dx, dy, n_in, n_out, ncols, 0);
    cudaEventRecord(b); CK(cudaEventSynchronize(b));
    float ms; cudaEventElapsedTime(&ms, a, b);
    const double us = 1000.0 * ms / reps;
    printf("  %-6s %-10s %5d -> %6d, %d col: %8.1f us, %6.1f GB/s\n", name_of(t), name, n_in, n_out, ncols, us, mat / (us * 1e3));
    CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dy));
}

int main() {
    bool ok = true;
    for (int t : {14, 13, 12, 23}) {
        for (int c = 1; c <= 6; ++c) ok &= parity(t, 2560, 768, c);
        for (int c : {1, 6}) ok &= parity(t, 6144, 320, c);
    }
    printf("speed (weights from DRAM):\n");
    for (int t : {14, 13, 12, 23})
        for (int c : {1, 3, 6}) {
            speed(t, "2560x10240", 2560, 10240, c);
            speed(t, "6144x2560", 6144, 2560, c);
        }
    CK(cudaGetLastError());
    printf(ok ? "ALL OK\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
