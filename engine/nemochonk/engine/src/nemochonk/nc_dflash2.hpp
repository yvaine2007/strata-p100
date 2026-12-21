// engine/src/nemochonk/nc_dflash2.hpp - Self-contained CUDA DFlash2 speculative drafter for Mistral 5 NemoChonk.
#pragma once

#include "nc_gguf.hpp"
#include "nc_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct DFlash2Config {
    int hidden_size = 3072;
    int intermediate_size = 12288;
    int num_layers = 5;
    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int block_size = 16;
    int conv_kernel_size = 4;
    int conv_group_size = 16;
    int mask_token_id = 999;
    int selector_rank = 256;
    int selector_top_k = 32;
    int sliding_window = 4096;
    int vocab_size = 262144;
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-6f;
    std::vector<int> target_layer_ids = {0, 10, 19, 29, 39};
    std::vector<bool> no_rope_layers;   // [num_layers]
    std::vector<bool> layer_is_full;    // [num_layers]
};

class NcDFlash2 {
public:
    NcDFlash2() = default;
    ~NcDFlash2();
    NcDFlash2(const NcDFlash2&) = delete;
    NcDFlash2& operator=(const NcDFlash2&) = delete;

    bool load(const std::string& dir, int max_ctx, int dev_id, std::string& err);
    void unload();
    void reset();
    void rollback(int new_ctx_len);

    bool is_loaded() const noexcept { return loaded_; }
    const DFlash2Config& config() const noexcept { return cfg_; }
    int ctx_len() const noexcept { return ctx_len_; }
    size_t vram_bytes() const noexcept { return vram_bytes_; }

    // Append `n_new` accepted tokens' tapped features (`[n_new, n_taps * H]` BF16 on device) to DFlash2 KV cache.
    bool update_context(const __nv_bfloat16* d_taps, int n_new, cublasHandle_t cublas, cudaStream_t stream);

    // Draft up to `verify_k` (1..block_size-1) tokens starting from `anchor_token` at `anchor_pos` (= ctx_len_).
    bool draft(int anchor_token, int anchor_pos, const __nv_bfloat16* d_anchor_emb,
               const __nv_bfloat16* d_mask_emb, const NcLinearWeight& output_w,
               const int32_t* d_draft_vocab_ids, const int32_t* h_draft_vocab_ids, int draft_V,
               int verify_k, float min_p_cum, cublasHandle_t cublas, cudaStream_t stream,
               std::vector<int>& out_drafts, std::vector<float>* out_probs = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    DFlash2Config cfg_;
    bool loaded_ = false;
    int ctx_len_ = 0;
    size_t vram_bytes_ = 0;
};

}  // namespace strata::nemochonk
