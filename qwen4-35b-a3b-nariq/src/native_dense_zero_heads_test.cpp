// tests/core/native_dense_zero_heads_test.cpp - STRATA_ZERO_ATTN_HEADS masks selected attention heads
// in blk.<layer>.attn_output.weight at load time (both plain Q8_0 and STRATA_Q8_INPLACE=1 packed layouts).
#include "gguf_fixture.hpp"

#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::core::NativeDense;
using strata::core::WeightTable;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-80s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-zero-heads-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

constexpr uint64_t N_HEAD = 16;
constexpr uint64_t HEAD_DIM = 256;
constexpr uint64_t NE0 = N_HEAD * HEAD_DIM; // 4096
constexpr uint64_t NE1 = 8;
constexpr const char* L35 = "blk.35.attn_output.weight";
constexpr const char* L39 = "blk.39.attn_output.weight";

std::vector<fixture::Kv> arch_keys() {
    return {fixture::str("general.architecture", "qwen4exp"),
            fixture::u32("qwen4exp.block_count", 40),
            fixture::u32("qwen4exp.embedding_length", 2048),
            fixture::u32("qwen4exp.expert_count", 256),
            fixture::u32("qwen4exp.expert_used_count", 8),
            fixture::u32("qwen4exp.attention.head_count", N_HEAD),
            fixture::u32("qwen4exp.attention.head_count_kv", 2),
            fixture::u32("qwen4exp.attention.key_length", HEAD_DIM),
            fixture::u32("qwen4exp.attention.value_length", HEAD_DIM)};
}

void write_pack(const fs::path& dir) {
    fs::create_directories(dir);
    std::string idx = "# align 256 pool 256 tensors 2\n";
    idx += std::string(L35) + " 0 0 0 0 0 0 " + std::to_string(NE0) + " " + std::to_string(NE1) + " 8 0 32 0 0 0 0 0 0 0\n";
    idx += std::string(L39) + " 0 0 0 0 0 0 " + std::to_string(NE0) + " " + std::to_string(NE1) + " 8 0 32 0 0 0 0 0 0 0\n";
    std::ofstream(dir / "index.txt", std::ios::binary) << idx;
    std::vector<char> dummy(256, 0);
    std::ofstream(dir / "dense.bin", std::ios::binary).write(dummy.data(), (std::streamsize) dummy.size());
}

struct Loaded {
    bool ok = false;
    std::string err;
    std::set<std::string> skip;
    WeightTable wt;
    NativeDense dense;
    void* arena = nullptr;
    ~Loaded() { if (arena) cudaFree(arena); }
};

void load_model(const fs::path& pack, const std::string& shard, Loaded& l) {
    const std::vector<std::string> shards{shard};
    if (!NativeDense::served_names(shards, true, l.skip, l.err)) return;
    uint64_t pool = 0;
    if (!WeightTable::pool_bytes(pack.string(), pool, l.err, &l.skip)) return;
    if (cudaMalloc(&l.arena, pool ? pool : 256) != cudaSuccess) { l.err = "cudaMalloc"; return; }
    if (!l.wt.load(pack.string(), l.arena, pool ? pool : 256, l.err, &l.skip)) return;
    l.ok = l.dense.load(shards, l.wt, l.err, true);
}

bool verify_q8_tensor(const strata::core::WeightRef* w, uint8_t seed, bool heads_9_12_zero) {
    if (!w || !w->native_data || w->native_type != 8) return false;
    const size_t row_blocks = NE0 / 32;
    const size_t total_blocks = row_blocks * NE1;
    const size_t bytes = total_blocks * 34;
    std::vector<uint8_t> dev(bytes);
    if (cudaMemcpy(dev.data(), w->native_data, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;

    const int8_t* packed_qs = nullptr;
    const void* packed_d = nullptr;
    int pin = 0, pout = 0;
    const bool is_packed = strata::kernels::native_q8_0_packed_lookup(w->native_data, &packed_qs, &packed_d, &pin, &pout);

    for (size_t r = 0; r < NE1; ++r) {
        for (size_t b = 0; b < row_blocks; ++b) {
            const size_t head = b / (HEAD_DIM / 32); // 8 blocks per head
            const bool expect_zero = heads_9_12_zero && (head == 9 || head == 12);
            const size_t blk_idx = r * row_blocks + b;

            uint8_t expected[34];
            if (expect_zero) {
                std::memset(expected, 0, sizeof(expected));
            } else {
                const size_t base = blk_idx * 34;
                for (size_t k = 0; k < 34; ++k) expected[k] = fixture::pattern(seed, base + k);
            }

            if (is_packed) {
                const uint8_t* got_d = dev.data() + total_blocks * 32 + blk_idx * 2;
                const uint8_t* got_qs = dev.data() + blk_idx * 32;
                if (std::memcmp(got_d, expected, 2) != 0 || std::memcmp(got_qs, expected + 2, 32) != 0)
                    return false;
            } else {
                const uint8_t* got = dev.data() + blk_idx * 34;
                if (std::memcmp(got, expected, 34) != 0) return false;
            }
        }
    }
    return true;
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("native_dense_zero_heads_test: no CUDA device, skipped\n");
        return 77;
    }

    TempDir tmp;
    const fs::path pack = tmp.path / "pack";
    write_pack(pack);
    const std::string shard = (tmp.path / "model.gguf").string();
    fixture::write(shard, arch_keys(), {{L35, {NE0, NE1}, 8, 3}, {L39, {NE0, NE1}, 8, 5}});

    std::printf("1. Unset STRATA_ZERO_ATTN_HEADS leaves all weights untouched\n");
    {
        unsetenv("STRATA_ZERO_ATTN_HEADS");
        Loaded l;
        load_model(pack, shard, l);
        check(l.ok, "loads without env var: " + l.err);
        check(verify_q8_tensor(l.wt.find(L35), 3, false), "layer 35 unchanged");
        check(verify_q8_tensor(l.wt.find(L39), 5, false), "layer 39 unchanged");
    }

    std::printf("2. STRATA_ZERO_ATTN_HEADS=39:9,12 zeroes exact heads 9 and 12 on layer 39 only\n");
    {
        setenv("STRATA_ZERO_ATTN_HEADS", "39:9,12", 1);
        Loaded l;
        load_model(pack, shard, l);
        check(l.ok, "loads with STRATA_ZERO_ATTN_HEADS=39:9,12: " + l.err);
        check(verify_q8_tensor(l.wt.find(L35), 3, false), "layer 35 untouched");
        check(verify_q8_tensor(l.wt.find(L39), 5, true), "layer 39 heads 9 & 12 zeroed (cols 2304..2559, 3072..3327), others intact");
    }

    std::printf("3. Validation errors for invalid layer, head index, and syntax\n");
    {
        setenv("STRATA_ZERO_ATTN_HEADS", "39:16", 1);
        Loaded l1;
        load_model(pack, shard, l1);
        check(!l1.ok && l1.err.find("out of range") != std::string::npos, "rejects out-of-range head 16");

        setenv("STRATA_ZERO_ATTN_HEADS", "38:9", 1);
        Loaded l2;
        load_model(pack, shard, l2);
        check(!l2.ok && l2.err.find("blk.38.attn_output.weight") != std::string::npos, "rejects missing layer 38");

        setenv("STRATA_ZERO_ATTN_HEADS", "39:", 1);
        Loaded l3;
        load_model(pack, shard, l3);
        check(!l3.ok && !l3.err.empty(), "rejects malformed spec '39:'");
    }

    unsetenv("STRATA_ZERO_ATTN_HEADS");
    std::printf(g_fail ? "native_dense_zero_heads_test: %d FAILED\n" : "native_dense_zero_heads_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
