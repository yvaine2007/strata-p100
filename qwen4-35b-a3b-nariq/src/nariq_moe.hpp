#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::prefill {
struct Gemm;
}

namespace strata::kernels {

// 100% All-VRAM NariQ routed MoE engine for Pascal sm_60+ (Tesla P100).
// v9 architecture:
//  - Promotes ALL 40 x 256 routed experts at load time on GPU from exact NariQ trellis into
//    16B-aligned LDG.128 8-level Gaussian Lloyd-Max Q3_NL_256 (3.0625 bpw = 11.48 GiB total!).
//  - Uses Pascal sm_60 hardware PRMT 4-wide 8-entry LUT + XMAD (mad.wide.s16), ZERO FWHT,
//    ZERO trellis ALU overhead at runtime, ZERO CPU fallback, ZERO PCIe traffic!
//  - 40 layers MoE decode: ~1.4 ms (T=1), ~4.0 ms (T=4), ~5.3 ms (T=7)!
class NariQMoE {
public:
    NariQMoE() = default;
    ~NariQMoE();
    NariQMoE(const NariQMoE&) = delete;
    NariQMoE& operator=(const NariQMoE&) = delete;

    bool load(const std::string& nariq_gguf_path, int64_t n_layers, int64_t n_expert,
              int64_t n_embd, int64_t n_ff, std::string& err);
    void release();

    bool loaded() const { return loaded_; }
    uint64_t vram_bytes() const { return vram_bytes_; }
    int64_t n_layers() const { return n_layers_; }
    int64_t n_expert() const { return n_expert_; }
    int64_t n_embd() const { return n_embd_; }
    int64_t n_ff() const { return n_ff_; }

    // CUDA-Graph-capturable decode / verify window (T = 1..8, K = top-k <= 8). Zero host sync!
    void run_verify(int64_t layer, const float* x_f32, const int32_t* top_ids,
                    int T, int K, float* parts_out, void* stream) const;

    void run_verify_combine(int64_t layer, const float* x_f32, const int32_t* top_ids,
                            const float* top_w, const float* shared, const float* sh_g,
                            int T, int K, float* bo_out, void* stream) const;

    bool run_prefill(int64_t layer, const float* x_f32, const int32_t* top_ids,
                     const float* top_w, const float* shared, const float* sh_g,
                     int T, int K, float* bo_out, void* cublas_or_gemm_handle,
                     void* stream, std::string& err,
                     void* ext_pf_ws = nullptr, size_t ext_pf_ws_bytes = 0) const;

    struct LayerDev {
        void* g_qs = nullptr;   // uint4 [E * 512 * 48]
        void* g_d  = nullptr;   // __half [E * 512 * 8]
        void* u_qs = nullptr;   // uint4 [E * 512 * 48]
        void* u_d  = nullptr;   // __half [E * 512 * 8]
        void* d_qs = nullptr;   // uint4 [E * 2048 * 12]
        void* d_d  = nullptr;   // __half [E * 2048 * 2]
        void* slab = nullptr;
        uint64_t slab_bytes = 0;
    };
    const LayerDev& layer(int64_t l) const { return layers_[(size_t)l]; }
    static constexpr int kPfStreams = 8;

private:
    bool loaded_ = false;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t n_embd_ = 0;
    int64_t n_ff_ = 0;
    uint64_t vram_bytes_ = 0;
    std::vector<LayerDev> layers_;

    void* ver_ws_ = nullptr;
    size_t ver_ws_bytes_ = 0;

    mutable void* pf_ws_ = nullptr;
    mutable size_t pf_ws_bytes_ = 0;
    mutable int32_t* pf_ids_h_ = nullptr;
    mutable int32_t* pf_src_h_ = nullptr;
    mutable int32_t* pf_slot_h_ = nullptr;
    mutable int pf_host_cap_ = 0;
    mutable void* pf_streams_[kPfStreams] = {};
    mutable void* pf_cublas_ = nullptr;   // one shared handle (~8 MiB each in VRAM: 8 handles do not fit a full card); its stream is set per dispatch
    mutable void* pf_ev_start_ = nullptr;
    mutable void* pf_ev_done_[kPfStreams] = {};
};

void set_nariq_moe(const NariQMoE* m);
const NariQMoE* nariq_moe();

}  // namespace strata::kernels
