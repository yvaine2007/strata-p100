#include "strata/core/native_dense.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "strata/core/run_manifest.hpp"
#include <cstdlib>
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <set>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core {
namespace {
// `load` makes one cudaMalloc per projection matrix, and the driver backs each call with 2 MiB granules
// (measured on the RTX 5060: 300 buffers of 6.73 MiB asked 2019 MiB and cost 2400).  So a stage's real
// footprint is the granule-rounded sum, not the payload sum.  This rule - a granule for every matrix of a
// MiB or more, the payload for the rest - prices the iq3_s pack's 300 matrices at 2255 MiB where they
// really take 2238 (+0.8%).  It over-prices, which is the safe side.  (Pricing every matrix at a granule is
// far worse, 2378 MiB: the driver packs the sub-MiB matrices into the slack of the rounded ones.)
constexpr uint64_t kAllocGranule = 2ull << 20;
constexpr uint64_t kSmallAlloc = 1ull << 20;
uint64_t alloc_bytes(uint64_t bytes) {
    return bytes < kSmallAlloc ? bytes : (bytes + kAllocGranule - 1) / kAllocGranule * kAllocGranule;
}
uint64_t align256(uint64_t x) {
    return (x + 255ull) & ~255ull;
}
int g_layer_lb = -1, g_layer_le = -1;   // set_layer_range; -1: every layer
bool in_range(const std::string& name) {
    if (g_layer_lb < 0 || name.rfind("blk.", 0) != 0) return true;
    const int l = std::atoi(name.c_str() + 4);
    return l >= g_layer_lb && l < g_layer_le;
}
// S23 experiment (STRATA_HC_Q8=1): the hyper-connection projections' Q8_0 bytes for the verify read
bool hc_q8_env() {
    // STRATA_HC_Q8: 1 = on (the GGUF's own Q8_0 projections, or - a bf16 pack - a Q8_0 copy quantized at load); 0 = off;
    // unset / auto = on for gfx12 (RDNA4: the R9700 decode +2.5 to +4%, KL 0.0003-0.0010 over its noise floor) unless
    // STRATA_GFX12_DEFAULTS=0; also on for gfx1151 (Strix Halo, STRATA_HC_Q8=0 turns it off), off elsewhere
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HC_Q8");
        if (v != nullptr && v[0] == '1') return true;
        if (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0) return false;
#if defined(STRATA_USE_HIP)
        {   // Strix Halo (gfx1151): on by default (decode +9.5%, json/code/tool/chat/agent +7.9..+10.7%); the answers differ in
            // near-tie tokens by about the size of the engine's own CPU-vs-GPU expert rounding (docs/AMD_HIP.md);
            // STRATA_HC_Q8=0 keeps the bf16 read
            int dev1151 = 0;
            cudaDeviceProp p1151;
            const bool g1151 = cudaGetDevice(&dev1151) == cudaSuccess && cudaGetDeviceProperties(&p1151, dev1151) == cudaSuccess &&
                               strata::kernels::gfx_arch_is_gfx1151(p1151.gcnArchName);
            (void) cudaGetLastError();
            if (g1151) {
                std::fprintf(stderr, "strata: Strix Halo (gfx1151): 8-bit hyper-connection weights are on (decode about 9%% faster, "
                                     "answers can differ in near-tie tokens); STRATA_HC_Q8=0 keeps the bf16 read\n");
                return true;
            }
        }
        {   // Discrete RDNA3 (gfx1100 / gfx1101 / gfx1102): Q8_0 hyper-connection projections halve verify HC memory traffic
            if (!strata::core::gfx11_wmma_defaults_disabled(strata::qwen_defaults_026())) {
                int dev11 = 0;
                cudaDeviceProp p11;
                const bool g11 = cudaGetDevice(&dev11) == cudaSuccess && cudaGetDeviceProperties(&p11, dev11) == cudaSuccess &&
                                 !p11.integrated && strata::kernels::gfx_arch_is_discrete_rdna3(p11.gcnArchName);
                (void) cudaGetLastError();
                if (g11) {
                    std::fprintf(stderr, "strata: gfx11 (RDNA3): 8-bit hyper-connection weights are on (quantized at load, "
                                         "decode faster, answers can differ slightly); STRATA_HC_Q8=0 or STRATA_GFX11_DEFAULTS=0 keeps the bf16 read\n");
                    return true;
                }
            }
        }
        const char* d = std::getenv("STRATA_GFX12_DEFAULTS");
        if (d != nullptr && d[0] == '0') return false;
        int dev = 0;
        cudaDeviceProp p;
        const bool g12 = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                         strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
        (void) cudaGetLastError();
        if (g12) std::fprintf(stderr, "strata: gfx12 (RDNA4): the hyper-connection projections are read as Q8_0 (quantized at load, "
                                      "decode faster, answers differ slightly); STRATA_HC_Q8=0 keeps the bf16 read\n");
        return g12;
#else
        return false;
#endif
    }();
    return on;
}
// STRATA_HC_Q8_ALL_STAGES=1: the Q8_0 hyper-connection rows of every layer are copied to every stage (the behaviour before #3559)
bool hc_q8_stage_local() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8_ALL_STAGES"); return !(v != nullptr && v[0] == '1'); }();
    return on;
}
// STRATA_HC_Q8_INJECT=1: the F32 inject rows get a Q8_0 copy too (S25)
bool hc_q8_inject_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8_INJECT"); return v && v[0] == '1'; }();
    return on;
}
static std::vector<uint8_t> pack_q8_0_planes(const uint8_t* src, uint64_t n_blocks) {
    std::vector<uint8_t> out((size_t) (n_blocks * 34));
    uint8_t* qs = out.data();
    uint8_t* ds = out.data() + (size_t) (n_blocks * 32);
    for (uint64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* s = src + (size_t) (b * 34);
        ds[2 * b + 0] = s[0];
        ds[2 * b + 1] = s[1];
        std::memcpy(qs + (size_t) (b * 32), s + 2, 32);
    }
    return out;
}

static bool hc_q8_packed_sm60() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GR_Q8_SM60");
        const int m = v ? std::atoi(v) : 0;
        return m == 12 || m == 13;
    }();
    return on;
}

bool hc_q8_name(const std::string& name) {
    if (name == "output_hc_down.weight" || name == "output_hc_up.weight") return true;   // S25: the final mixer too
    if (name.rfind("blk.", 0) != 0) return false;
    static const char* suffixes[] = {".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_attn_inject.weight",
                                     ".hc_ffn_down.weight", ".hc_ffn_up.weight", ".hc_ffn_inject.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// S25: the GGUF keeps the inject rows as F32 - quantized here to Q8_0 (ggml's reference rounding) so the Q8_0 read
// covers every hc projection
uint16_t half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {                                   // subnormal or zero
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}
std::vector<uint8_t> q8_0_of(const float* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    for (uint64_t b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = (std::max)(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = out.data() + b * 34;
        const uint16_t hb = half_bits(d);
        std::memcpy(o, &hb, 2);
        for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(x[b * 32 + j] * id);
    }
    return out;
}
// A bf16 matrix (the pack file's values) as Q8_0, ggml's reference rounding; the blocks are independent, so a few threads
std::vector<uint8_t> q8_0_of_bf16(const uint16_t* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    const uint64_t nb = n / 32;
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float v[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) x[b * 32 + j] << 16;
                std::memcpy(&v[j], &u, 4);
                amax = (std::max)(amax, std::fabs(v[j]));
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const uint16_t hb = half_bits(d);
            std::memcpy(o, &hb, 2);
            for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
    return out;
}
bool eligible(const strata::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS and Q8_0 (UD-Q4_K_XL). Other keys retain the packed BF16
    // fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23 || tensor.type == 8);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
        // Include the split MLA query and KV projection weights.
        ".attn_q_a.weight", ".attn_q_b.weight", ".attn_kv_a_mqa.weight",
        ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight",
        ".ffn_routed_down.weight", ".ffn_routed_up.weight",
        ".hc_attn_fn.weight", ".hc_ffn_fn.weight",
        ".indexer.attn_q_b.weight", ".indexer.attn_k.weight", ".indexer.proj.weight",
        ".indexer_compressor_gate.weight", ".indexer_compressor_value.weight",
        ".engram_kv.weight", ".nextn.eh_proj.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// #4741: a native-eligible projection a pack keeps unquantized (BF16, GGUF type 30; Heretic v2 IQ4_NL has its layer-0 attn_gate so)
// has no native kernel.  Its siblings are Q8_0, so it is served as Q8_0 made from the file's BF16 values (ggml's rounding), and
// the dispatchers that need a native projection find one.  The pack's BF16 copy stays where it is.
bool bf16_as_q8_0(const strata::TensorInfo& tensor, const WeightRef& ref) {
    return tensor.type == 30 && tensor.name != "blk.1.ple_key.weight" && tensor.shape.size() == 2 &&
           !ref.quantized() && ref.kind == WeightKind::Bf16InF32 &&
           ref.ne0 > 0 && ref.ne0 <= INT_MAX && ref.ne1 > 0 && ref.ne1 <= INT_MAX && ref.ne0 % 32 == 0 &&
           tensor.shape[0] == (uint64_t) ref.ne0 && tensor.shape[1] == (uint64_t) ref.ne1;
}

bool parse_zero_attn_heads(std::map<int64_t, std::vector<int>>& out, std::string& err) {
    out.clear();
    const char* raw = std::getenv("STRATA_ZERO_ATTN_HEADS");
    if (raw == nullptr || raw[0] == '\0') return true;
    const std::string spec(raw);
    size_t pos = 0;
    while (pos < spec.size()) {
        const size_t semi = spec.find(';', pos);
        const std::string part = spec.substr(pos, semi == std::string::npos ? std::string::npos : semi - pos);
        pos = (semi == std::string::npos) ? spec.size() : semi + 1;
        if (part.empty()) continue;
        const size_t colon = part.find(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 >= part.size()) {
            err = "native dense: invalid STRATA_ZERO_ATTN_HEADS entry '" + part + "' (expected layer:h1,h2,...)";
            return false;
        }
        char* end = nullptr;
        const long layer = std::strtol(part.c_str(), &end, 10);
        if (end != part.c_str() + colon || layer < 0) {
            err = "native dense: invalid layer in STRATA_ZERO_ATTN_HEADS '" + part + "'";
            return false;
        }
        std::vector<int>& heads = out[layer];
        size_t hpos = colon + 1;
        while (hpos < part.size()) {
            const size_t comma = part.find(',', hpos);
            const std::string hs = part.substr(hpos, comma == std::string::npos ? std::string::npos : comma - hpos);
            hpos = (comma == std::string::npos) ? part.size() : comma + 1;
            if (hs.empty()) {
                err = "native dense: empty head index in STRATA_ZERO_ATTN_HEADS '" + part + "'";
                return false;
            }
            char* hend = nullptr;
            const long h = std::strtol(hs.c_str(), &hend, 10);
            if (*hend != '\0' || h < 0 || h > INT_MAX) {
                err = "native dense: invalid head index '" + hs + "' in STRATA_ZERO_ATTN_HEADS";
                return false;
            }
            if (std::find(heads.begin(), heads.end(), (int) h) == heads.end()) heads.push_back((int) h);
        }
    }
    return true;
}

const std::vector<int>* match_zero_attn_heads(const std::string& name,
                                              const std::map<int64_t, std::vector<int>>& rules,
                                              int64_t& out_layer) {
    static constexpr const char kSuffix[] = ".attn_output.weight";
    if (rules.empty() || name.rfind("blk.", 0) != 0 || !name.ends_with(kSuffix)) return nullptr;
    char* end = nullptr;
    const long layer = std::strtol(name.c_str() + 4, &end, 10);
    if (end == name.c_str() + 4 || std::strcmp(end, kSuffix) != 0) return nullptr;
    const auto it = rules.find(layer);
    if (it == rules.end()) return nullptr;
    out_layer = layer;
    return &it->second;
}

bool validate_zero_head_layout(const std::string& tensor_name, const WeightRef& ref, int n_head, int head_dim,
                               const std::vector<int>& heads, int& eff_head_dim, std::string& err) {
    if (n_head <= 0) {
        err = "native dense: STRATA_ZERO_ATTN_HEADS requires attention.head_count metadata for " + tensor_name;
        return false;
    }
    eff_head_dim = head_dim > 0 ? head_dim : (ref.ne0 % n_head == 0 ? (int) (ref.ne0 / n_head) : 0);
    if (eff_head_dim <= 0 || (int64_t) n_head * (int64_t) eff_head_dim != ref.ne0) {
        err = "native dense: STRATA_ZERO_ATTN_HEADS head geometry mismatch on " + tensor_name;
        return false;
    }
    for (int h : heads) {
        if (h < 0 || h >= n_head) {
            err = "native dense: STRATA_ZERO_ATTN_HEADS head " + std::to_string(h) + " out of range [0, " +
                  std::to_string(n_head) + ") on " + tensor_name;
            return false;
        }
    }
    return true;
}

std::string format_head_list(const std::vector<int>& heads) {
    std::string s;
    for (size_t i = 0; i < heads.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(heads[i]);
    }
    return s;
}
struct DeviceFree { void operator()(void* p) const { if (p) cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    void* data = nullptr;
    void* packed = nullptr;   // STRATA_Q8_PACKED=1 copy, or null
    bool inplace_packed = false;
};
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors())
                if (eligible(tensor, include_ple_key) && strata::kernels::native_mmvq_supported(tensor.type) &&
                    tensor.shape.size() == 2)
                    out.insert(tensor.name);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }
// The byte walk `load` does for the layers [lb, le), without the allocations: the same filters in the same order,
// reading the GGUF headers and the canonical table only, so it needs no device.  A later stage's projections are not
// on the card when the split search prices that stage, and `load` runs one cudaMalloc per matrix (#1238).  The two
// have to stay in step.  A repeated name is skipped rather than refused (`load` refuses it).
bool NativeDense::weight_bytes_for(const std::vector<std::string>& shards, WeightTable& table, bool include_ple_key,
                                   int64_t lb, int64_t le, uint64_t& out, std::string& err) {
    out = 0;
    try {
        std::set<std::string> seen, hc_seen;
        uint64_t total = 0;
        uint64_t hc_slab_bytes = 0;
        auto in_stage = [&](const std::string& name) {   // a blk.<l>. tensor of layers [lb, le); the rest belongs to every stage
            if (name.rfind("blk.", 0) != 0) return true;
            const long l = std::strtol(name.c_str() + 4, nullptr, 10);
            return l >= lb && l < le;
        };
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            uint64_t shard_data_bytes = 0;
            for (const auto& tensor : gguf.tensors()) {
                // STRATA_HC_Q8: `load` copies the GGUF's Q8_0 hyper-connection rows of its layers (and the final mixer's)
                // into one contiguous HC slab, and the pack's bf16 rows get a Q8_0 copy below: priced as `load` makes them
                if (hc_q8_env() && hc_q8_name(tensor.name) && tensor.shape.size() == 2) {
                    const bool f32_inject = hc_q8_inject_env() && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type == 8 || f32_inject) && (!hc_q8_stage_local() || in_stage(tensor.name)) &&
                        hc_seen.insert(tensor.name).second) {
                        const auto found = table.table_.find(tensor.name);
                        if (found != table.table_.end() && found->second.ne0 % 32 == 0 &&
                            tensor.shape[0] == (uint64_t) found->second.ne0 && tensor.shape[1] == (uint64_t) found->second.ne1)
                            hc_slab_bytes = align256(hc_slab_bytes + (uint64_t) found->second.ne0 / 32 * 34 * (uint64_t) found->second.ne1);
                    }
                }
                if (!eligible(tensor, include_ple_key)) continue;
                if (tensor.name.rfind("blk.", 0) == 0 && tensor.name.find("ple") == std::string::npos) {   // `load` takes the PLE key on every stage
                    const long l = std::strtol(tensor.name.c_str() + 4, nullptr, 10);
                    if (l < lb || l >= le) continue;
                }
                if (!seen.insert(tensor.name).second) continue;
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name;
                    return false;
                }
                const auto& ref = found->second;
                if (bf16_as_q8_0(tensor, ref)) {   // #4741
                    shard_data_bytes = align256(shard_data_bytes + (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1);
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name;
                    return false;
                }
                shard_data_bytes = align256(shard_data_bytes + strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref.ne0, (int) ref.ne1));
            }
            if (shard_data_bytes > 0) total += alloc_bytes(shard_data_bytes);
        }
        if (hc_q8_env())   // a bf16 pack: `load` quantizes the layers' (and output mixer's) down / up projections
            for (const auto& [name, ref] : table.table_) {
                if (!in_stage(name) || !hc_q8_name(name) || hc_seen.count(name) ||
                    !(name.ends_with("_down.weight") || name.ends_with("_up.weight")))
                    continue;
                if (ref.ne0 % 32 == 0 && ref.elements == ref.ne0 * ref.ne1)
                    hc_slab_bytes = align256(hc_slab_bytes + (uint64_t) ref.elements / 32 * 34);
            }
        if (hc_slab_bytes > 0) total += alloc_bytes(hc_slab_bytes);
        out = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip,
                                           std::string& err) {
    const std::string key = "blk.1.ple_key.weight";
    if (!skip.count(key)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack_dir, key, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(key);
    return true;
}

// STRATA_HC_Q8 without a bf16 copy: the two dequantization scratches (one bf16 matrix each) of `hc_bf16_view`, per device,
// allocated by `load` - never on first use, so a graph capture cannot meet the allocation
static void* g_hc_scratch[64][2][2] = {};     // [device][class][slot]
static cudaEvent_t g_hc_ev[64][2] = {};        // [device][slot]: the prompt path's last reader of the slot
static bool g_hc_ev_set[64][2] = {};

NativeDense::~NativeDense() {
    release();
}

void NativeDense::release() {
    // what the destructor always did first: no HC scratch pointer and no packed-Q8 registry key may outlive the memory
    for (auto& dev : g_hc_scratch)
        for (auto& cl : dev)
            for (void*& b : cl)
                if (b != nullptr && std::find(weights_.begin(), weights_.end(), b) != weights_.end()) b = nullptr;
    for (const void* p : packed_keys_) {
        strata::kernels::native_q8_0_packed_unregister(p);
        strata::kernels::native_iq4nl_packed_unregister(p);
    }
    if (scratch_) cudaFree(scratch_);
    for (void* p : weights_) cudaFree(p);
    scratch_ = nullptr;
    weights_.clear();
    packed_keys_.clear();
    layer_bytes_.clear();
    bytes_ = 0;
    allocated_ = 0;
    tensor_count_ = 0;
}

uint64_t NativeDense::bytes_in(int64_t lo, int64_t hi) const {
    uint64_t n = 0;
    for (int64_t l = std::max<int64_t>(lo, 0); l < hi && l < (int64_t) layer_bytes_.size(); ++l) n += layer_bytes_[(size_t) l];
    return n;
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key, int64_t layer_lo, int64_t layer_hi) {
    auto outside = [&](const std::string& name) {   // a blk.<l>. tensor of another stage's layers
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    auto layer_of = [&](const std::string& name) -> int64_t {   // the layer of a blk.<l>. tensor, -1 otherwise
        if (name.rfind("blk.", 0) != 0) return -1;
        return std::strtoll(name.c_str() + 4, nullptr, 10);
    };
    if (scratch_ || !weights_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    try {
        std::map<int64_t, std::vector<int>> zero_heads_by_layer;
        if (!parse_zero_attn_heads(zero_heads_by_layer, err)) return false;
        std::set<int64_t> zeroed_layers;
        int n_head = 0, head_dim = 0;
        std::vector<Pending> pending;
        std::vector<DevicePtr> slabs;
        struct HcJob {
            std::string name;
            WeightRef* ref = nullptr;
            std::vector<uint8_t> host_bytes;
            bool skipped_bf16 = false;
            uint64_t nb = 0;
            uint64_t bytes = 0;
            uint64_t off = 0;
        };
        std::vector<HcJob> hc_jobs;
        std::set<std::string> hc_seen;
        uint64_t hc_slab_bytes = 0;
        std::set<std::string> seen;
        int max_in = 0;
        uint64_t total = 0, hc_q8_bytes = 0, allocated = 0, hc_q8_skipped_bytes = 0, hc_q8_skipped = 0;
        std::vector<uint64_t> per_layer;
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture") && (!number || number->u == 0)) {
                // splitter may copy general.architecture into every shard (Huihui abliterated re-split)
                // Validate that the file can be read before selecting the execution backend.
                err = strata::check_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (const auto* arch_mv = gguf.get("general.architecture")) {
                    if (const auto* hc_mv = gguf.get(arch_mv->s + ".attention.head_count"))
                        if (hc_mv->u > 0 && hc_mv->u <= INT_MAX) n_head = (int) hc_mv->u;
                    if (const auto* vl_mv = gguf.get(arch_mv->s + ".attention.value_length")) {
                        if (vl_mv->u > 0 && vl_mv->u <= INT_MAX) head_dim = (int) vl_mv->u;
                    } else if (const auto* kl_mv = gguf.get(arch_mv->s + ".attention.key_length")) {
                        if (kl_mv->u > 0 && kl_mv->u <= INT_MAX) head_dim = (int) kl_mv->u;
                    }
                }
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       tensors->u != split_tensors) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !strata::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
                // the uploads below read these: ask for them now so the reads overlap
                if (eligible(tensor, include_ple_key) && !outside(tensor.name) &&
                    strata::kernels::native_mmvq_supported(tensor.type))
                    strata::platform::advise_willneed(gguf.tensor_data(tensor), bytes);
            }
            struct DataJob {
                const strata::TensorInfo* tensor = nullptr;
                WeightRef* ref = nullptr;
                bool is_bf16 = false;
                int type = 0;
                uint64_t bytes = 0;
                uint64_t off = 0;
                uint64_t packed_off = 0;
                bool do_inplace = false;
                bool do_packed = false;
                int64_t zero_layer = -1;
                const std::vector<int>* zero_heads = nullptr;
            };
            std::vector<DataJob> jobs;
            uint64_t shard_data_bytes = 0, shard_packed_bytes = 0;
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name; return false;
                }
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                }
                auto& ref = found->second;
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                int64_t zero_layer = -1;
                const std::vector<int>* zero_heads = match_zero_attn_heads(tensor.name, zero_heads_by_layer, zero_layer);
                if (bf16_as_q8_0(tensor, ref)) {   // #4741: a BF16 projection of the pack, served as Q8_0
                    const uint64_t bytes = (uint64_t) (ref.ne0 / 32) * 34ull * (uint64_t) ref.ne1;
                    const bool do_inplace = tensor.name != "blk.1.ple_key.weight" &&
                                            strata::kernels::native_q8_0_inplace_enabled() &&
                                            strata::kernels::native_q8_0_inplace_eligible((int) ref.ne0, (int) ref.ne1);
                    const bool do_packed = !do_inplace && tensor.name != "blk.1.ple_key.weight" &&
                                           strata::kernels::native_q8_0_packed_enabled() &&
                                           strata::kernels::native_q8_0_packed_eligible((int) ref.ne0, (int) ref.ne1);
                    const uint64_t off = shard_data_bytes;
                    shard_data_bytes = align256(shard_data_bytes + bytes);
                    uint64_t packed_off = 0;
                    if (do_packed) {
                        packed_off = shard_packed_bytes;
                        shard_packed_bytes = align256(shard_packed_bytes + bytes);
                    }
                    jobs.push_back(DataJob{&tensor, &ref, true, 8, bytes, off, packed_off, do_inplace, do_packed, zero_layer, zero_heads});
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                // #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                const auto bytes = strata::kernels::native_mmvq_weight_bytes(
                    tensor.type, (int) ref.ne0, (int) ref.ne1);
                const bool do_q8_inplace = tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&
                                           strata::kernels::native_q8_0_inplace_enabled() &&
                                           strata::kernels::native_q8_0_inplace_eligible((int) ref.ne0, (int) ref.ne1);
                const bool do_iq4_inplace = tensor.type == 20 && tensor.name != "blk.1.ple_key.weight" &&
                                            strata::kernels::native_iq4nl_inplace_enabled() &&
                                            strata::kernels::native_iq4nl_packed_eligible((int) ref.ne0, (int) ref.ne1);
                const bool do_inplace = do_q8_inplace || do_iq4_inplace;
                const bool do_packed = !do_inplace && tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&
                                       strata::kernels::native_q8_0_packed_enabled() &&
                                       strata::kernels::native_q8_0_packed_eligible((int) ref.ne0, (int) ref.ne1);
                const uint64_t off = shard_data_bytes;
                shard_data_bytes = align256(shard_data_bytes + bytes);
                uint64_t packed_off = 0;
                if (do_packed) {
                    packed_off = shard_packed_bytes;
                    shard_packed_bytes = align256(shard_packed_bytes + bytes);
                }
                jobs.push_back(DataJob{&tensor, &ref, false, (int) tensor.type, bytes, off, packed_off, do_inplace, do_packed, zero_layer, zero_heads});
            }
            DevicePtr data_slab, packed_slab;
            if (shard_data_bytes > 0) {
                void* allocation = nullptr;
                auto status = cudaMalloc(&allocation, shard_data_bytes);
                if (status != cudaSuccess) {
                    err = "native dense slab alloc " + path + ": " + cudaGetErrorString(status); return false;
                }
                data_slab.reset(allocation);
                allocated += alloc_bytes(shard_data_bytes);
            }
            if (shard_packed_bytes > 0) {
                void* allocation = nullptr;
                auto status = cudaMalloc(&allocation, shard_packed_bytes);
                if (status != cudaSuccess) {
                    err = "native dense packed slab alloc " + path + ": " + cudaGetErrorString(status); return false;
                }
                packed_slab.reset(allocation);
                allocated += alloc_bytes(shard_packed_bytes);
            }
            for (const auto& job : jobs) {
                const auto& tensor = *job.tensor;
                auto& ref = *job.ref;
                void* dst_data = static_cast<uint8_t*>(data_slab.get()) + job.off;
                void* dst_packed = job.do_packed ? (static_cast<uint8_t*>(packed_slab.get()) + job.packed_off) : nullptr;
                if (job.is_bf16) {
                    const uint64_t n = (uint64_t) ref.ne0 * (uint64_t) ref.ne1;
                    const uint16_t* bf16_src = (const uint16_t*) gguf.tensor_data(tensor);
                    std::vector<uint16_t> bf16_masked;
                    if (job.zero_heads) {
                        int eff_head_dim = 0;
                        if (!validate_zero_head_layout(tensor.name, ref, n_head, head_dim, *job.zero_heads, eff_head_dim, err))
                            return false;
                        bf16_masked.assign(bf16_src, bf16_src + n);
                        for (int64_t r = 0; r < ref.ne1; ++r) {
                            uint16_t* row = bf16_masked.data() + (size_t) r * (size_t) ref.ne0;
                            for (int h : *job.zero_heads)
                                std::memset(row + (size_t) h * (size_t) eff_head_dim, 0, (size_t) eff_head_dim * 2);
                        }
                        bf16_src = bf16_masked.data();
                        zeroed_layers.insert(job.zero_layer);
                        const uint64_t n_weights = (uint64_t) job.zero_heads->size() * (uint64_t) eff_head_dim * (uint64_t) ref.ne1;
                        std::fprintf(stderr, "native dense: STRATA_ZERO_ATTN_HEADS zeroed %s heads [%s] (head_dim=%d, %llu weights)\n",
                                     tensor.name.c_str(), format_head_list(*job.zero_heads).c_str(), eff_head_dim,
                                     (unsigned long long) n_weights);
                    }
                    const std::vector<uint8_t> q8 = q8_0_of_bf16(bf16_src, n);
                    cudaError_t status = cudaSuccess;
                    if (job.do_inplace) {
                        std::vector<uint8_t> host(job.bytes);
                        strata::kernels::native_q8_0_pack_host(q8.data(), host.data(), (int) ref.ne0, (int) ref.ne1);
                        status = cudaMemcpy(dst_data, host.data(), job.bytes, cudaMemcpyHostToDevice);
                    } else {
                        status = cudaMemcpy(dst_data, q8.data(), job.bytes, cudaMemcpyHostToDevice);
                    }
                    if (status == cudaSuccess && job.do_packed) {
                        std::vector<uint8_t> host(job.bytes);
                        strata::kernels::native_q8_0_pack_host(q8.data(), host.data(), (int) ref.ne0, (int) ref.ne1);
                        status = cudaMemcpy(dst_packed, host.data(), job.bytes, cudaMemcpyHostToDevice);
                    }
                    if (status != cudaSuccess) {
                        err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                    }
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    total += job.bytes;
                    std::fprintf(stderr, "native dense: %s is BF16 in the file: served as Q8_0 like its siblings (#4741)\n",
                                 tensor.name.c_str());
                    pending.push_back(Pending{&ref, 8, job.bytes, dst_data, dst_packed, job.do_inplace});
                    continue;
                }
                std::vector<uint8_t> masked_src;
                const uint8_t* tensor_src = gguf.tensor_data(tensor);
                if (job.zero_heads) {
                    if (tensor.type != 8) {
                        err = "native dense: STRATA_ZERO_ATTN_HEADS only supports Q8_0 or BF16 for " + tensor.name;
                        return false;
                    }
                    int eff_head_dim = 0;
                    if (!validate_zero_head_layout(tensor.name, ref, n_head, head_dim, *job.zero_heads, eff_head_dim, err))
                        return false;
                    if (eff_head_dim % 32 != 0 ||
                        job.bytes != (uint64_t) (ref.ne0 / 32) * 34ull * (uint64_t) ref.ne1) {
                        err = "native dense: STRATA_ZERO_ATTN_HEADS incompatible Q8_0 geometry for " + tensor.name;
                        return false;
                    }
                    masked_src.assign(tensor_src, tensor_src + job.bytes);
                    const size_t row_blocks = (size_t) ref.ne0 / 32;
                    const size_t head_blocks = (size_t) eff_head_dim / 32;
                    const size_t head_bytes = head_blocks * 34;
                    for (int64_t r = 0; r < ref.ne1; ++r) {
                        uint8_t* row = masked_src.data() + (size_t) r * row_blocks * 34;
                        for (int h : *job.zero_heads)
                            std::memset(row + (size_t) h * head_bytes, 0, head_bytes);
                    }
                    tensor_src = masked_src.data();
                    zeroed_layers.insert(job.zero_layer);
                    const uint64_t n_weights = (uint64_t) job.zero_heads->size() * (uint64_t) eff_head_dim * (uint64_t) ref.ne1;
                    std::fprintf(stderr, "native dense: STRATA_ZERO_ATTN_HEADS zeroed %s heads [%s] (head_dim=%d, %llu weights)\n",
                                 tensor.name.c_str(), format_head_list(*job.zero_heads).c_str(), eff_head_dim,
                                 (unsigned long long) n_weights);
                }
                cudaError_t status = cudaSuccess;
                if (job.do_inplace) {
                    std::vector<uint8_t> host(job.bytes);
                    if (job.type == 20)
                        strata::kernels::native_iq4nl_pack_host(tensor_src, host.data(), (int) ref.ne0, (int) ref.ne1);
                    else
                        strata::kernels::native_q8_0_pack_host(tensor_src, host.data(), (int) ref.ne0, (int) ref.ne1);
                    status = cudaMemcpy(dst_data, host.data(), job.bytes, cudaMemcpyHostToDevice);
                } else {
                    status = cudaMemcpy(dst_data, tensor_src, job.bytes, cudaMemcpyHostToDevice);
                }
                if (status != cudaSuccess) {
                    err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                }
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += job.bytes;
                {
                    const int64_t layer = layer_of(tensor.name);
                    if (layer >= 0) {
                        if (per_layer.size() <= (size_t) layer) per_layer.resize((size_t) layer + 1, 0);
                        per_layer[(size_t) layer] += job.bytes;
                    }
                }
                if (job.do_packed) {
                    std::vector<uint8_t> host(job.bytes);
                    strata::kernels::native_q8_0_pack_host(tensor_src, host.data(), (int) ref.ne0, (int) ref.ne1);
                    auto packed_status = cudaMemcpy(dst_packed, host.data(), job.bytes, cudaMemcpyHostToDevice);
                    if (packed_status != cudaSuccess) {
                        err = "native dense packed upload " + tensor.name + ": " + cudaGetErrorString(packed_status);
                        return false;
                    }
                }
                if (strata::core::manifest::enabled()) {   // STRATA_MANIFEST: the dense formats as held, and the packed copies
                    strata::core::manifest::instance().tensors("dense", strata::gguf_type_name((uint32_t) tensor.type), 1, job.bytes);
                    if (dst_packed) strata::core::manifest::instance().tensors("dense_packed_copy", "Q8_0", 1, job.bytes);
                }
                pending.push_back(Pending{&ref, job.type, job.bytes, dst_data, dst_packed, job.do_inplace});
            }
            if (data_slab) slabs.push_back(std::move(data_slab));
            if (packed_slab) slabs.push_back(std::move(packed_slab));
            if (strata::core::manifest::enabled()) {
                const char* v = std::getenv("STRATA_HC_Q8");
                strata::core::manifest::instance().path("dense", "hc_q8", hc_q8_env(),
                    hc_q8_env() ? (v != nullptr && v[0] == '1' ? "STRATA_HC_Q8=1" : "architecture default (gfx12 / gfx1151 HIP)")
                                : (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0 ? "STRATA_HC_Q8 turned it off"
                                                                                               : "off by default on this backend"));
            }
            if (hc_q8_env())
                for (const auto& tensor : gguf.tensors()) {
                    const bool f32_inject = hc_q8_inject_env() && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type != 8 && !f32_inject) || !hc_q8_name(tensor.name) || tensor.shape.size() != 2) continue;
                    if (hc_q8_stage_local() && (outside(tensor.name) || !in_range(tensor.name))) {
                        hc_q8_skipped_bytes += (uint64_t) tensor.shape[0] / 32 * 34 * (uint64_t) tensor.shape[1];
                        ++hc_q8_skipped;
                        continue;
                    }
                    auto found = table.table_.find(tensor.name);
                    if (found == table.table_.end() || found->second.hc_q8 != nullptr || !hc_seen.insert(tensor.name).second) continue;
                    auto& ref = found->second;
                    if (tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1 || ref.ne0 % 32 != 0) {
                        err = "native dense (STRATA_HC_Q8): incompatible matrix " + tensor.name; return false;
                    }
                    const uint64_t nb = (uint64_t) ref.ne0 / 32 * (uint64_t) ref.ne1;
                    const uint64_t bytes = nb * 34;
                    std::vector<uint8_t> host_q8;
                    if (f32_inject) {
                        host_q8 = q8_0_of((const float*) gguf.tensor_data(tensor), (uint64_t) ref.ne0 * (uint64_t) ref.ne1);
                    } else if (hc_q8_packed_sm60() && (tensor.name.ends_with("_down.weight") || tensor.name.ends_with("_up.weight"))) {
                        host_q8 = pack_q8_0_planes((const uint8_t*) gguf.tensor_data(tensor), nb);
                    } else {
                        const uint8_t* raw = (const uint8_t*) gguf.tensor_data(tensor);
                        host_q8.assign(raw, raw + bytes);
                    }
                    const uint64_t off = hc_slab_bytes;
                    hc_slab_bytes = align256(hc_slab_bytes + bytes);
                    hc_jobs.push_back(HcJob{tensor.name, &ref, std::move(host_q8), false, nb, bytes, off});
                    strata::core::manifest::instance().tensors("dense_hc_q8_copy", f32_inject ? "F32->Q8_0" : "Q8_0", 1, bytes);
                }
        }
        if (hc_q8_env()) {
            for (auto& [name, ref] : table.table_) {
                if (ref.hc_q8 != nullptr || hc_seen.count(name) || !in_range(name) ||
                    !hc_q8_name(name) || !(name.ends_with("_down.weight") || name.ends_with("_up.weight"))) continue;
                const bool skipped = ref.data == nullptr;
                if (skipped && ref.resident) continue;
                if (ref.ne0 % 32 != 0) {
                    if (name.rfind("blk.", 0) != 0) continue;
                    err = "native dense (STRATA_HC_Q8): " + name + " is not a bf16 matrix"; return false;
                }
                if (ref.elements != ref.ne0 * ref.ne1 || (!skipped && ref.bytes != (uint64_t) ref.elements * 2)) {
                    err = "native dense (STRATA_HC_Q8): " + name + " is not a bf16 matrix"; return false;
                }
                const uint64_t nb = (uint64_t) ref.elements / 32, bytes = nb * 34;
                const uint64_t off = hc_slab_bytes;
                hc_slab_bytes = align256(hc_slab_bytes + bytes);
                hc_jobs.push_back(HcJob{name, &ref, {}, skipped, nb, bytes, off});
            }
            if (hc_slab_bytes > 0) {
                void* allocation = nullptr;
                auto status = cudaMalloc(&allocation, hc_slab_bytes);
                if (status != cudaSuccess) {
                    err = "native dense (STRATA_HC_Q8) slab alloc: " + std::string(cudaGetErrorString(status)); return false;
                }
                DevicePtr hc_slab(allocation);
                allocated += alloc_bytes(hc_slab_bytes);
                uint64_t made = 0;
                for (const auto& job : hc_jobs) {
                    void* dst = static_cast<uint8_t*>(hc_slab.get()) + job.off;
                    if (!job.host_bytes.empty()) {
                        if (cudaMemcpy(dst, job.host_bytes.data(), job.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                            err = "native dense (STRATA_HC_Q8) upload " + job.name; return false;
                        }
                    } else if (job.skipped_bf16) {
                        std::vector<uint16_t> host;
                        if (!table.read_bf16_host(job.name, host, err)) return false;
                        std::vector<uint8_t> q8 = q8_0_of_bf16(host.data(), (uint64_t) host.size());
                        if (hc_q8_packed_sm60()) q8 = pack_q8_0_planes(q8.data(), job.nb);
                        if (cudaMemcpy(dst, q8.data(), job.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                            err = "native dense (STRATA_HC_Q8) upload " + job.name; return false;
                        }
                        ++made;
                    } else {
                        strata::kernels::fused_gr_quantize_q8_0((const uint16_t*) job.ref->data, (uint8_t*) dst, (int64_t) job.nb, nullptr);
                        if (hc_q8_packed_sm60()) {
                            std::vector<uint8_t> tmp((size_t) job.bytes);
                            cudaDeviceSynchronize();
                            if (cudaMemcpy(tmp.data(), dst, job.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                                err = "native dense (STRATA_HC_Q8) pack readback " + job.name; return false;
                            }
                            auto pk = pack_q8_0_planes(tmp.data(), job.nb);
                            if (cudaMemcpy(dst, pk.data(), job.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                                err = "native dense (STRATA_HC_Q8) pack upload " + job.name; return false;
                            }
                        }
                        ++made;
                    }
                    job.ref->hc_q8 = dst;
                    hc_q8_bytes += job.bytes;
                }
                if (made && (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)) {
                    err = "native dense (STRATA_HC_Q8): quantizing the projections failed"; return false;
                }
                slabs.push_back(std::move(hc_slab));
            }
        }
        if (hc_q8_env()) {   // the scratches of hc_bf16_view (rows without a bf16 copy), here and not on first use
            uint64_t elems = 0;
            for (const auto& [name, ref] : table.table_)
                if (ref.hc_q8 != nullptr && ref.data == nullptr) elems = (std::max)(elems, (uint64_t) ref.elements);
            int dev = 0;
            if (elems != 0 && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_hc_scratch[dev][0][0] == nullptr) {
                // One pair of scratches shared by both classes: the prompt path (cls 0) and the single-token
                // decode path (cls 1) never run concurrently, so cls 1 aliases cls 0 (NOT pushed to weights_:
                // release() frees each weights_ entry once and nulls every alias through the same pointer).
                for (int i = 0; i < 2; ++i) {
                    void* b = nullptr;
                    if (cudaMalloc(&b, (size_t) elems * 2) != cudaSuccess) { err = "native dense (STRATA_HC_Q8): scratch alloc"; return false; }
                    weights_.push_back(b);
                    g_hc_scratch[dev][0][i] = b;
                    g_hc_scratch[dev][1][i] = b;
                }
                for (int i = 0; i < 2; ++i)
                    if (g_hc_ev[dev][i] == nullptr && cudaEventCreateWithFlags(&g_hc_ev[dev][i], cudaEventDisableTiming) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8): scratch event"; return false;
                    }
            }
        }
        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        if (!zero_heads_by_layer.empty() && layer_hi < 0 && g_layer_lb < 0) {
            for (const auto& [layer, _] : zero_heads_by_layer) {
                if (!zeroed_layers.count(layer)) {
                    err = "native dense: STRATA_ZERO_ATTN_HEADS found no blk." + std::to_string(layer) +
                          ".attn_output.weight in supplied shards";
                    return false;
                }
            }
        }
        void* allocation = nullptr;
        const auto status = cudaMalloc(&allocation, strata::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }        // All checks and allocations finish before publishing any reference.
        weights_.reserve(weights_.size() + slabs.size());
        for (auto& s : slabs) weights_.push_back(s.release());
        uint64_t packed_bytes = 0, inplace_bytes = 0;
        size_t packed_count = 0, inplace_count = 0;
        for (auto& item : pending) {
            item.ref->native_data = item.data;
            item.ref->native_type = item.type;
            item.ref->native_bytes = item.bytes;
            item.ref->native_q8_1 = scratch.get();
            if (item.inplace_packed) {
                if (item.type == 20) {
                    strata::kernels::native_iq4nl_packed_register(item.data, item.data, (int) item.ref->ne0,
                                                                    (int) item.ref->ne1);
                } else {
                    strata::kernels::native_q8_0_packed_register(item.data, item.data, (int) item.ref->ne0,
                                                                 (int) item.ref->ne1);
                }
                packed_keys_.push_back(item.data);
                inplace_bytes += item.bytes;
                ++inplace_count;
            } else if (item.packed) {
                strata::kernels::native_q8_0_packed_register(item.data, item.packed, (int) item.ref->ne0,
                                                             (int) item.ref->ne1);
                packed_keys_.push_back(item.data);
                packed_bytes += item.bytes;
                ++packed_count;
            }
        }
        tensor_count_ = pending.size();
        if (packed_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_PACKED=1 packed %zu Q8_0 matrices for decode (+%.1f MiB)\n",
                         packed_count, packed_bytes / 1048576.0);
        if (inplace_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_INPLACE=1 packed %zu Q8_0 matrices in-place (%.1f MiB, +0.0 MiB VRAM)\n",
                         inplace_count, inplace_bytes / 1048576.0);
        scratch_ = scratch.release();
        bytes_ = total + hc_q8_bytes;
        layer_bytes_ = std::move(per_layer);
        allocated_ = allocated;
        if (hc_q8_skipped != 0 && strata::core::manifest::enabled())   // STRATA_MANIFEST: what the stage filter did not copy
            strata::core::manifest::instance().tensors("dense_hc_q8_out_of_stage_not_copied", "Q8_0", hc_q8_skipped, hc_q8_skipped_bytes);
        if (hc_q8_env())
            std::fprintf(stderr, "strata: STRATA_HC_Q8=1: %.2f GiB of Q8_0 hyper-connection projections for the verify read\n",
                         (double) hc_q8_bytes / 1073741824.0);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::gguf_carries_q8_hc(const std::vector<std::string>& shards) {
    try {
        for (const auto& path : shards) {
            const strata::GgufFile g(path);
            for (const auto& tensor : g.tensors())
                if (tensor.type == 8 && tensor.shape.size() == 2 && hc_q8_name(tensor.name) && !tensor.name.ends_with("_inject.weight")) return true;
        }
    } catch (const std::exception&) {}
    return false;
}

bool NativeDense::apply_hc_q8_default(const std::vector<std::string>& shards) {
    if (std::getenv("STRATA_HC_Q8") != nullptr || !gguf_carries_q8_hc(shards)) return false;
#if defined(_WIN32)
    _putenv_s("STRATA_HC_Q8", "1");
#else
    setenv("STRATA_HC_Q8", "1", 0);
#endif
    return true;
}

bool NativeDense::hc_q8_requested() { return hc_q8_env(); }

bool NativeDense::add_hc_skip(const std::string& pack_dir, std::set<std::string>& skip) {
    std::FILE* f = std::fopen((pack_dir + "/index.txt").c_str(), "rb");
    if (!f) return false;
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
        const std::string n = name;
        if (n.rfind("blk.", 0) == 0 && hc_q8_name(n) && (n.ends_with("_down.weight") || n.ends_with("_up.weight"))) skip.insert(n);
    }
    std::fclose(f);
    return true;
}

const uint16_t* NativeDense::hc_bf16_view(const WeightRef& w, void* stream, int slot, int cls) {
    if (w.data != nullptr) return (const uint16_t*) w.data;
    if (w.hc_q8 == nullptr) return nullptr;
    // the device's scratch (allocated at load, one pair per device): the prompt path and the single-token read run one
    // after the other on a device, and each use is stream-ordered after the previous GEMM that read the slot
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot > 1 || cls < 0 || cls > 1) return nullptr;
    void* buf = g_hc_scratch[dev][cls][slot];
    if (buf == nullptr) return nullptr;
    // the prompt path: the scratch may still be read by a GEMM another stream enqueued (batch serving: several slots' prompts)
    if (cls == 0 && g_hc_ev_set[dev][slot]) cudaStreamWaitEvent((cudaStream_t) stream, g_hc_ev[dev][slot], 0);
    strata::kernels::fused_gr_dequant_q8_0((const uint8_t*) w.hc_q8, (uint16_t*) buf, w.elements / 32, stream);
    return (const uint16_t*) buf;
}

void NativeDense::hc_bf16_release(void* stream, int slot, int cls) {
    int dev = 0;
    if (cls != 0 || slot < 0 || slot > 1 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_hc_ev[dev][slot] == nullptr) return;
    cudaEventRecord(g_hc_ev[dev][slot], (cudaStream_t) stream);
    g_hc_ev_set[dev][slot] = true;
}
} // namespace strata::core
