// tools/ds4_q5k_sm60_check.cu - DS4_Q5K_SM60's one-token Q5_K GEMV (src/dsv41/ds4_q5k_sm60.cuh) against mv_kernel<Q5_K, 1>
// on random Q5_K matrices of DeepSeek V4.1-Flash's shapes: the largest relative difference of the outputs, and each
// kernel's time and the weights' GB/s.  Build (from the repository root, sm_60):
//   nvcc -O3 -std=c++20 -arch=sm_60 -DSTRATA_EXPERIMENTAL_SM60=1 -Iinclude -Ithird_party/ggml \
//        -I<llama.cpp>/ggml/include tools/ds4_q5k_sm60_check.cu -o ds4_q5k_sm60_check
#include "../src/dsv41/ds4_iq.cu"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata::ds4::gguf::iq;

#define CKC(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

struct Shape { const char* name; int k, n, jobs; };

int main() {
    const Shape shapes[] = {{"attn_q_b", 1280, 32768, 1}, {"attn_output_a", 4096, 1024, 8}, {"attn_output_b", 8192, 5120, 1},
                            {"shexp gate+up", 5120, 2304, 2}, {"shexp down", 2304, 5120, 1}, {"output head", 5120, 32768, 1}};
    std::mt19937 rng(1234);
    bool ok = true;
    for (const Shape& sh : shapes) {
        const size_t ld = (size_t) sh.k / 256 * 176, mat = ld * sh.n;
        std::vector<uint8_t> w(mat * sh.jobs);
        for (auto& b : w) b = (uint8_t) rng();
        for (size_t o = 0; o < w.size(); o += 176) {   // d, dmin: small positive F16
            const __half d = __float2half(0.0005f + 0.0005f * (float) (rng() % 16)), m = __float2half(0.0002f * (float) (rng() % 16));
            std::memcpy(&w[o], &d, 2);
            std::memcpy(&w[o + 2], &m, 2);
        }
        std::vector<int8_t> xq((size_t) sh.k);
        std::vector<float> xd((size_t) sh.k / 32);
        for (auto& v : xq) v = (int8_t) ((int) (rng() % 255) - 127);
        for (auto& v : xd) v = 0.01f + 0.001f * (float) (rng() % 100);
        uint8_t* dw; int8_t* dxq; float *dxd, *y0, *y1;
        CKC(cudaMalloc(&dw, w.size()));
        CKC(cudaMalloc(&dxq, xq.size()));
        CKC(cudaMalloc(&dxd, xd.size() * 4));
        CKC(cudaMalloc(&y0, (size_t) sh.n * sh.jobs * 4));
        CKC(cudaMalloc(&y1, (size_t) sh.n * sh.jobs * 4));
        CKC(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dxq, xq.data(), xq.size(), cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(dxd, xd.data(), xd.size() * 4, cudaMemcpyHostToDevice));
        Jobs J0{}, J1{};
        for (int j = 0; j < sh.jobs; ++j) {
            MvJob b;
            b.w = dw + mat * j; b.ld = ld; b.type = kQ5_K; b.k = sh.k; b.n = sh.n; b.ncol = 1;
            b.xq = dxq; b.xd = dxd; b.ycs = (size_t) sh.n;
            b.y = y0 + (size_t) sh.n * j; J0.j[j] = b;
            b.y = y1 + (size_t) sh.n * j; J1.j[j] = b;
            if (!q5ksm60::takes(b)) { std::printf("%s: the kernel does not take it\n", sh.name); return 1; }
        }
        mv_nc<kQ5_K>(J0, sh.jobs, sh.n, 1, nullptr);
        q5ksm60::launch_auto(J1, sh.jobs, sh.n, sh.k, nullptr);
        CKC(cudaDeviceSynchronize());
        std::vector<float> a((size_t) sh.n * sh.jobs), b((size_t) sh.n * sh.jobs);
        CKC(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost));
        CKC(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost));
        double amax = 0, worst = 0;
        for (size_t i = 0; i < a.size(); ++i) amax = std::max(amax, (double) std::fabs(a[i]));
        for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs((double) a[i] - b[i]) / amax);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int reps = 50;
        float t0 = 0, t1 = 0;
        cudaEventRecord(e0);
        for (int r = 0; r < reps; ++r) mv_nc<kQ5_K>(J0, sh.jobs, sh.n, 1, nullptr);
        cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&t0, e0, e1);
        cudaEventRecord(e0);
        for (int r = 0; r < reps; ++r) q5ksm60::launch_auto(J1, sh.jobs, sh.n, sh.k, nullptr);
        cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&t1, e0, e1);
        // the layouts beside the default (lanes a row, rows a lane group): their times only
        auto layout = [&](auto f, const char* nm) {
            float tt = 0;
            f();
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) f();
            cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&tt, e0, e1);
            std::printf("    %s %.0f GB/s", nm, (double) w.size() / 1e9 / (1000.0 * tt / reps) * 1e6);
        };
        layout([&] { q5ksm60::launch<Jobs, 8, 4>(J1, sh.jobs, sh.n, nullptr); }, "8x4");
        layout([&] { q5ksm60::launch<Jobs, 4, 2>(J1, sh.jobs, sh.n, nullptr); }, "4x2");
        layout([&] { q5ksm60::launch<Jobs, 4, 4>(J1, sh.jobs, sh.n, nullptr); }, "4x4");
        layout([&] { q5ksm60::launch<Jobs, 16, 1>(J1, sh.jobs, sh.n, nullptr); }, "16x1");
        layout([&] { q5ksm60::launch<Jobs, 16, 2>(J1, sh.jobs, sh.n, nullptr); }, "16x2");
        layout([&] { q5ksm60::launch<Jobs, 32, 1>(J1, sh.jobs, sh.n, nullptr); }, "32x1");
        std::printf("\n");
        const double gb = (double) w.size() / 1e9, us0 = 1000.0 * t0 / reps, us1 = 1000.0 * t1 / reps;
        const bool good = worst < 1e-5;
        ok = ok && good;
        std::printf("%-14s k %5d n %6d x%d: worst |diff| %.2e of max |y| %s | mv_kernel %8.1f us (%5.0f GB/s)  sm60 %8.1f us (%5.0f GB/s)  x%.2f\n",
                    sh.name, sh.k, sh.n, sh.jobs, worst, good ? "ok" : "BAD", us0, gb / us0 * 1e6, us1, gb / us1 * 1e6, us0 / us1);
        cudaFree(dw); cudaFree(dxq); cudaFree(dxd); cudaFree(y0); cudaFree(y1);
    }
    std::printf(ok ? "ALL OK\n" : "MISMATCH\n");
    return ok ? 0 : 1;
}
