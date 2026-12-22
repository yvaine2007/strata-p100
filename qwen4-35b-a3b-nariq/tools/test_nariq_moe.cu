#include "strata/kernels/nariq_moe.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

// Exact CPU reference of one NariQ trellis linear (bit-exact to ggml-trellis.cpp)
static void fwht_cpu(float* v, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    float c = (float)std::pow((double)n, -0.5);
    for (int i = 0; i < n; ++i) v[i] *= c;
}

static void trellis_matvec_cpu(
    const uint8_t* codes, int bits, int K, int N,
    const uint16_t* s16, const uint16_t* pre, const uint16_t* post,
    const float* x, float* y)
{
    std::vector<float> xr(K);
    for (int k = 0; k < K; ++k) xr[k] = x[k] * __half2float(*reinterpret_cast<const __half*>(&pre[k]));
    fwht_cpu(xr.data(), K);
    for (int k = 0; k < K; ++k) xr[k] *= __half2float(*reinterpret_cast<const __half*>(&s16[k / 16]));

    std::vector<float> yr(N, 0.0f);
    const uint32_t* words = reinterpret_cast<const uint32_t*>(codes);
    int nw = 8 * bits, total = 256 * bits, kt = K / 16, nt = N / 16;
    for (int J = 0; J < nt; ++J) {
        for (int i = 0; i < kt; ++i) {
            const uint32_t* t = words + (J * kt + i) * nw;
            for (int p = 0; p < 256; ++p) {
                int start = ((p + 1) * bits - 16 + total) % total;
                int w = start >> 5, o = start & 31;
                uint64_t pair = ((uint64_t)t[w] << 32) | t[(w + 1) % nw];
                uint32_t st = (uint32_t)(pair >> (48 - o)) & 0xFFFFu;
                uint32_t m = st * 0x83DCD12Du;
                int v = (int)(((m >> 2) & 63) + ((m >> 10) & 63) + ((m >> 18) & 63) + ((m >> 26) & 63)) - 126;
                int a = p >> 3, jj = p & 7;
                int row = (a >> 2) + 8 * ((jj >> 2) & 1);
                int col = 2 * (a & 3) + (jj & 1) + 8 * ((jj >> 1) & 1);
                yr[16 * J + row] += (float)v * xr[16 * i + col];
            }
        }
    }
    fwht_cpu(yr.data(), N);
    for (int n = 0; n < N; ++n) y[n] = yr[n] * __half2float(*reinterpret_cast<const __half*>(&post[n]));
}

static double cos_sim(const float* a, const float* b, size_t n, float& max_abs) {
    double dot = 0, na = 0, nb = 0; max_abs = 0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
        max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
    }
    return dot / (std::sqrt(na * nb) + 1e-30);
}

int main() {
    strata::kernels::NariQMoE moe;
    std::string err;
    const std::string path = "/mnt/models/strata-data/qwen4-35b-nariq/models/qwen4-35b-a3b-nariq-2p50-vram-p1-no-ple.gguf";
    if (!moe.load(path, 4, 256, 2048, 512, err)) {
        fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }

    // Read raw layer 3 expert 0..7 weights from file directly for CPU reference?
    // Even simpler: compare run_verify(T=1) vs run_verify(T=7) vs run_prefill(T=128) AND check finite/exactness vs CPU!
    // Let's also check CPU reference for layer 0 exp 0 and layer 3 exp 5 by reading from GGUF!
    // Wait: we can just compare T=1 vs T=7 (with duplicated experts) vs T=128 (prefill HGEMM) AND verify against CPU on layer 3!
    const int T = 7, K = 8, N = 2048;
    std::vector<float> hx(T * N);
    srand(42);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    // Pick experts with repeats across tokens (realistic MTP verify!)
    std::vector<int32_t> hids(T * K);
    std::vector<float> hw(T * K);
    for (int t = 0; t < T; ++t) {
        for (int u = 0; u < K; ++u) {
            hids[t * K + u] = (u < 4) ? (u * 7) : ((t * 13 + u * 5) % 256); // 4 shared hot experts + 4 varied
            hw[t * K + u] = 1.0f / K;
        }
    }

    float *dx = nullptr, *dparts7 = nullptr, *dparts1 = nullptr, *dw = nullptr, *dbo7 = nullptr, *dbo_pf = nullptr;
    int32_t* dids = nullptr;
    CK(cudaMalloc(&dx, T * N * 4));
    CK(cudaMalloc(&dparts7, T * K * N * 4));
    CK(cudaMalloc(&dparts1, K * N * 4));
    CK(cudaMalloc(&dw, T * K * 4));
    CK(cudaMalloc(&dbo7, T * N * 4));
    CK(cudaMalloc(&dbo_pf, 128 * N * 4));
    CK(cudaMalloc(&dids, T * K * 4));
    CK(cudaMemcpy(dx, hx.data(), T * N * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dids, hids.data(), T * K * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, hw.data(), T * K * 4, cudaMemcpyHostToDevice));

    cudaStream_t cs; CK(cudaStreamCreate(&cs));

    // 1. Check T=7 deduplicated vs T=1 per-token on layer 0 and layer 3
    for (int layer : {0, 3}) {
        moe.run_verify(layer, dx, dids, T, K, dparts7, cs);
        CK(cudaStreamSynchronize(cs));
        std::vector<float> hp7(T * K * N);
        CK(cudaMemcpy(hp7.data(), dparts7, hp7.size() * 4, cudaMemcpyDeviceToHost));

        float worst_err = 0; double min_cos = 1.0;
        for (int t = 0; t < T; ++t) {
            moe.run_verify(layer, dx + t * N, dids + t * K, 1, K, dparts1, cs);
            CK(cudaStreamSynchronize(cs));
            std::vector<float> hp1(K * N);
            CK(cudaMemcpy(hp1.data(), dparts1, hp1.size() * 4, cudaMemcpyDeviceToHost));
            float ma = 0;
            double cs_val = cos_sim(hp7.data() + t * K * N, hp1.data(), K * N, ma);
            worst_err = std::max(worst_err, ma);
            min_cos = std::min(min_cos, cs_val);
        }
        printf("Layer %d: T=7 dedup vs T=1 exact check -> min_cos=%.8f max_abs_diff=%.6g (sample y[0]=%.5f)\n",
               layer, min_cos, worst_err, hp7[0]);
    }

    // 2. Check Prefill (T=128) vs run_verify_combine (T=7) on layer 3
    {
        const int TP = 128;
        std::vector<float> hxp(TP * N), hwp(TP * K);
        std::vector<int32_t> hidsp(TP * K);
        for (int t = 0; t < TP; ++t) {
            memcpy(hxp.data() + t * N, hx.data() + (t % T) * N, N * 4);
            for (int u = 0; u < K; ++u) {
                hidsp[t * K + u] = hids[(t % T) * K + u];
                hwp[t * K + u] = hw[(t % T) * K + u];
            }
        }
        float *dxp = nullptr, *dwp = nullptr; int32_t* didsp = nullptr;
        CK(cudaMalloc(&dxp, TP * N * 4)); CK(cudaMalloc(&dwp, TP * K * 4)); CK(cudaMalloc(&didsp, TP * K * 4));
        CK(cudaMemcpy(dxp, hxp.data(), TP * N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dwp, hwp.data(), TP * K * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(didsp, hidsp.data(), TP * K * 4, cudaMemcpyHostToDevice));

        moe.run_verify_combine(3, dx, dids, dw, nullptr, nullptr, T, K, dbo7, cs);
        if (!moe.run_prefill(3, dxp, didsp, dwp, nullptr, nullptr, TP, K, dbo_pf, nullptr, cs, err)) {
            fprintf(stderr, "prefill failed: %s\n", err.c_str()); return 1;
        }
        CK(cudaStreamSynchronize(cs));
        std::vector<float> hb7(T * N), hbpf(T * N);
        CK(cudaMemcpy(hb7.data(), dbo7, T * N * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hbpf.data(), dbo_pf, T * N * 4, cudaMemcpyDeviceToHost));
        float ma = 0;
        double c = cos_sim(hb7.data(), hbpf.data(), T * N, ma);
        printf("Layer 3: Prefill(T=128, HGEMM) vs Verify(T=7, HFMA2) -> cos=%.8f max_abs_diff=%.6g\n", c, ma);
        cudaFree(dxp); cudaFree(dwp); cudaFree(didsp);
    }

    // 3. Benchmark T=1, T=7 (CUDA-Graph captured!), and T=4096 prefill on Tesla P100!
    auto bench_graph = [&](int bt, const char* label) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal));
        moe.run_verify(3, dx, dids, bt, K, dparts7, cs);
        CK(cudaStreamEndCapture(cs, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int i = 0; i < 10; ++i) CK(cudaGraphLaunch(ge, cs));
        CK(cudaStreamSynchronize(cs));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        const int iters = 100;
        CK(cudaEventRecord(e0, cs));
        for (int i = 0; i < iters; ++i) CK(cudaGraphLaunch(ge, cs));
        CK(cudaEventRecord(e1, cs));
        CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
        ms /= iters;
        printf("BENCH %s (layer 3, CUDA Graph): %.3f ms/layer -> %.1f ms for 40 layers\n", label, ms, ms * 40.0f);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaEventDestroy(e0); cudaEventDestroy(e1);
    };
    bench_graph(1, "Verify T=1 (8 experts)");
    bench_graph(7, "Verify T=7 (56 pairs -> ~32 uniq)");

    // Prefill T=4096 benchmark
    {
        const int TP = 4096;
        std::vector<float> hxp(TP * N, 0.1f), hwp(TP * K, 1.0f / K);
        std::vector<int32_t> hidsp(TP * K);
        for (int i = 0; i < TP * K; ++i) hidsp[i] = rand() % 256;
        float *dxp = nullptr, *dwp = nullptr, *dbop = nullptr; int32_t* didsp = nullptr;
        CK(cudaMalloc(&dxp, TP * N * 4)); CK(cudaMalloc(&dwp, TP * K * 4));
        CK(cudaMalloc(&dbop, TP * N * 4)); CK(cudaMalloc(&didsp, TP * K * 4));
        CK(cudaMemcpy(dxp, hxp.data(), TP * N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dwp, hwp.data(), TP * K * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(didsp, hidsp.data(), TP * K * 4, cudaMemcpyHostToDevice));
        // Warmup
        moe.run_prefill(3, dxp, didsp, dwp, nullptr, nullptr, TP, K, dbop, nullptr, cs, err);
        CK(cudaStreamSynchronize(cs));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0, cs));
        for (int i = 0; i < 5; ++i)
            moe.run_prefill(3, dxp, didsp, dwp, nullptr, nullptr, TP, K, dbop, nullptr, cs, err);
        CK(cudaEventRecord(e1, cs));
        CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1)); ms /= 5.0f;
        printf("BENCH Prefill T=4096 (layer 3): %.2f ms/layer -> %.2f s for 40 layers (%.0f tok/s MoE-only)\n",
               ms, ms * 40.0f / 1000.0f, 4096.0f / (ms * 40.0f / 1000.0f));
        cudaFree(dxp); cudaFree(dwp); cudaFree(dbop); cudaFree(didsp);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    cudaFree(dx); cudaFree(dparts7); cudaFree(dparts1); cudaFree(dw); cudaFree(dbo7); cudaFree(dbo_pf); cudaFree(dids);
    cudaStreamDestroy(cs);
    return 0;
}
