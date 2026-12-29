# NOTES:上游 issue #12109(sm_60 IQ prefill 掉进 4 行 GEMV)与本仓库构建的对照

> 记录日期:2026-12-29(Asia/Shanghai)
> 分析对象:上游 [Niko1221/Strata#12109](https://github.com/Niko1221/Strata/issues/12109)
> (`[Engine] ncx: GGUF IQ prefill on Tesla P100 (sm_60) falls back to 4-row GEMVs; the
> existing FP16 trunk path doubles it (172 -> 360 tok/s)`)
> 对照构建:本仓库镜像 `ghcr.io/yvaine2007/strata-p100:26.1228.1713`
> (digest `sha256:4ac39a867a00445778f501a9793398b3b535191bddd0a75bca3a835acdf5ccff`,
> 由 commit `ead4b46` 的 CI run [52263820410](https://github.com/yvaine2007/strata-p100/actions/runs/52263820410) 编出)

本文只做记录与对照,**没有改动任何代码**。所有行号以本仓库 vendored 树为准。

---

## 0. 结论速览

| 问题 | 答案 |
| --- | --- |
| 我们构建的版本和 issue 里的是同一个吗? | **不是**。我们是 engine **0.1.92**(agentionai fork `v0.2.40-gyro1`),issue 是 Strata **0.2.44** / engine **0.1.96** + #11799 + #11576 |
| 我们这次构建有没有这个缺陷? | **有,而且一模一样**——四步成因链在树里逐环对应,连那个 4 行 GEMV 循环都在 |
| 修好它能解决我们的痛点吗? | **基本不能**。它治的是 **prefill(M > 8)**;我们 Gyro-S 的痛点是 **decode 12 tok/s**(M = 1,走另一条分支,不受影响),根因是 host link / CPU experts |

---

## 1. 版本对照

| | 本仓库镜像 | issue 报告者 |
| --- | --- | --- |
| 引擎树 | `engine/nemochonk-gyro1` = agentionai/Strata **v0.2.40-gyro1** fork | Niko1221/Strata main `464a7bde` |
| 引擎版本串 | **0.1.92** —— `engine/nemochonk-gyro1/CMakeLists.txt` L13 `project(strata VERSION 0.1.92 LANGUAGES CXX)` | **0.1.96** |
| 已含上游 PR | #10399 ✅ | #10399 + **#11799 + #11576** |
| GPU / 内存 | 1× Tesla P100 16 GB + **32 GB** RAM(Docker 容器) | **2× P100** 16 GB + **64 GB** RAM,`--peer-device 1 --peer-pool` |
| 模型 | Gyro-S trellis GGUF 21.61 GiB / Compact.strata 38.15 GB | ISTA-DASLab GSQ-RCO **IQ3_XXS** GGUF,64K ctx |
| 系统 / CUDA | 容器内 CUDA 12.9.1(Dockerfile build-arg) | Ubuntu 24.04 VM,CUDA 12.9,driver 580.196.11 |
| ncx 构建开关 | 仅 `-DCMAKE_CUDA_ARCHITECTURES=60`(`Dockerfile` L96-101) | 另加 `-DSTRATA_EXPERIMENTAL_SM60=ON` |

关于最后一行:那个开关在本树里只作用于 `ncpack_gpu` 目标和 strata 服务端头文件
(`include/strata/prefill/*`、`include/strata/kernels/*`、`CMakeLists.txt` L1122 的
`TARGET ggml-base` 分支),**`ncx` 目标不依赖它**——ncx 自己靠
`engine/nemochonk-gyro1/src/nemochonk/ncx/ncx_arch.hpp` L117 的
`if (sm == 60) return ArchClass::PASCAL_SM60;` 选路。所以我们不加这个开关是**正确的**,不是遗漏。

---

## 2. 缺陷链逐环核对

issue 作者列了四步成因。逐条在本仓库 vendored 树里定位(路径均相对仓库根):

### ① `f16tc` 在 sm_60 上为 false

`engine/nemochonk-gyro1/src/nemochonk/ncx/ncx_main.cu` **L1909**:

```cpp
f16tc = Tmax > 8 && arch.sm >= 70 && arch.sm < 80 && !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
```

与 issue 中「修改前」那一行**逐字一致**,没有 `arch.sm == 60`。声明处 L1118 的注释也写明
`// NVIDIA sm_70 / sm_75, NCX_F16_TRUNK=0 turns it off`。

issue 作者实测的改法(把 GP100 的原生 FP16 用起来):

```diff
-    f16tc = Tmax > 8 && arch.sm >= 70 && arch.sm < 80 && !(...NCX_F16_TRUNK...);
+    f16tc = Tmax > 8 && (arch.sm == 60 || (arch.sm >= 70 && arch.sm < 80)) && !(...NCX_F16_TRUNK...);
```

### ② IQ 权重解码成 BF16 进 `d_wscratch`,再走 `bf16_linear()`

同文件 **L1166-1174**(`qlin()` 的 IQ 分支):

```cpp
void qlin(const QLin& w, const bf16* x, int M, bf16* y) {
    if (w.bf) { bf16_linear(x, w.bf, y, M, w.N, w.K); return; }
    if (w.is_iq()) {
        if (M <= 8) { ncx::launch_gemv_iq_bf16(...); return; }
        if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
        if (trunk_f16(w, x, M, y, nullptr, d_wscratch)) return;      // ← sm_60 上必返 false
        ncx::launch_decode_bf16(w.code, w.raw, w.N, w.K, false, nullptr, d_wscratch, st);
        bf16_linear(x, d_wscratch, y, M, w.N, w.K);                  // ← w == d_wscratch
        return;
    }
    ...
```

`trunk_f16()` 在 L1122-1149,其 L1130 的首行守卫是
`if (!f16tc || !a16 || !c32 || !wscr || M > Tcap || w.K > 12288 || (w.K & 7)) return false;`
——`f16tc` 为 false 时直接退出,sm_60 上永远走不到里面那条
`cublasGemmEx(..., CUDA_R_16F, ..., CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)`。

### ③ `bf16_f32_scratch()` 因 `w == d_wscratch` 拒绝

同文件 **L1093-1111**。L1093-1094 的注释直接署名上游 PR:

```cpp
// Prefill can reuse the Q8 dequant buffer for FP32 cuBLAS on pre-Volta CUDA (PR #10399).
// Keep the original stream handle: overlap code swaps st with st2 or st3.
```

**L1098-1108**:

```cpp
bf16* bf16_f32_scratch(const bf16* w, int M, int N, int K, bool need_c) const {
    if (M > 8 && bf16_f32_stream && st == bf16_f32_stream && st != st2 && st != st3 && d_wscratch && w != d_wscratch) {
        ...
        if (floats <= wscratch_elems / (sizeof(float) / sizeof(bf16))) return d_wscratch;
    }
    return nullptr;
}
void bf16_linear(const bf16* x, const bf16* w, bf16* y, int M, int N, int K) {
    nc_bf16_linear(cb, x, w, y, M, N, K, st, bf16_f32_scratch(w, M, N, K, true));
}
```

`w != d_wscratch` 这个条件在 ② 的调用点**恒为假**(传进去的就是 `d_wscratch` 本身),
所以 scratch 必为 `nullptr`。这正是 issue 第 3 点说的「That is always the case here」。

`bf16_f32` 开关本身在 P100 上是**默认开**的:
`ncx/ncx_arch.hpp` L91 字段注释 `Pascal default = true, NCX_BF16_F32=0|1`,
L290-297 的 `case ArchClass::PASCAL_SM60:` 里 L295 `k.bf16_f32 = true;`,
L432 提供 `NCX_BF16_F32` 环境变量覆盖。也就是说 **#10399 已经在我们树里**,只是被 ③ 挡死了。

### ④ sm < 70 且无 scratch → 4 行 GEMV 循环

`engine/nemochonk-gyro1/src/nemochonk/nc_kernels.cu` **L1018-1085**(`nc_bf16_linear`,
声明在 `nc_kernels.cuh` L112)。分支顺序:

| 行号 | 条件 | 走的路 |
| --- | --- | --- |
| L1022-1025 | `M <= 8 && (K & 7) == 0` | `launch_bf16_gemv_small`(decode / verify 窗口,**不受本 issue 影响**) |
| L1029-1038 | `sm >= 80` | BF16 `cublasGemmEx` + `CUBLAS_GEMM_DEFAULT_TENSOR_OP` |
| L1039-1055 | `sm75_scratch != nullptr && sm < 70` | BF16→FP32 转换 + FP32 `cublasGemmEx` + 转回(**#10399 的快路**) |
| L1056-1073 | `sm75_scratch != nullptr`(sm_75) | FP16 Tensor Cores + FP32 累加 |
| L1075-1077 | `sm >= 70 && K % 32 == 0 && 16B 对齐` | `launch_bf16_gemm_wmma` |
| **L1078-1084** | **其余(= 我们的情况)** | **4 行 GEMV 循环** |

L1078-1084 原文:

```cpp
} else {
    // Safe fallback if no sm_75 scratch supplied
    for (int m = 0; m < M; m += 4) {
        int mc = (M - m < 4) ? (M - m) : 4;
        launch_bf16_gemv_small<__nv_bfloat16>(A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K, stream);
    }
}
```

P100(sm = 60)上 `sm >= 80` 假、`sm75_scratch` 为 null(见 ③)、`sm >= 70` 假,
**必然落进这个 `else`**。这就是 issue 标题里的 "falls back to 4-row GEMVs"。

---

## 3. 关键判定:trellis 权重算不算「IQ」

这一条决定 Gyro-S 是否受影响,单独核实过。

`engine/nemochonk-gyro1/src/nemochonk/ncx/ncx_pack.hpp` **L43-63**:

```cpp
enum Code : int {
    C_S2_K = 2, ... C_MXFP4 = 9,
    C_BF16 = 16, C_F32 = 17, ..., C_F16 = 22,
    C_IQ1_M = 32, C_IQ2_XXS = 33, C_IQ2_XS = 34, C_IQ2_S = 35,
    C_IQ3_XXS = 36, C_IQ3_S = 37, C_IQ4_XS = 38, C_Q4_K = 39, C_Q8_0 = 40,
    C_R4_IQ3S_32 = 41, ..., C_R4_IQ1_16 = 46,          // 非 HIP 分支
    C_Q5_K = 47, C_Q6_K = 48,
    C_TQ2_T = 49, C_TQK6 = 50, C_TQK7 = 51,            // ← trellis
    C_TQP5 = 52, C_TQP6 = 53, C_TQP7 = 54,             // ← trellis
    C_GGUF_MXFP4 = 55
};
inline bool code_is_gguf_iq(int code) { return code >= C_IQ1_M && code <= C_GGUF_MXFP4; }
```

`ncx_main.cu` L307:`bool is_iq() const { return ncx::code_is_gguf_iq(code); }`

trellis 的 **49–54 完整落在 `[32, 55]` 区间内** → `is_iq()` 为真 → Gyro-S 的 trunk 权重
100% 走第 2 节那条四步链。**结论:我们的 `nemochonk-gyro-s` 确实踩这个坑。**

两处佐证:

- GGUF 类型号 → 内部码的映射,`ncx/ncx_pack.cpp` **L512-517**:`case 144: return C_TQ2_T;` … `case 149: return C_TQP7;`(六个 trellis 类型全在这段);
- `ncx/ncx_iq_codec.cuh` **L67-69** 有第二个**独立**的区间定义,与 `ncx_pack.hpp` 的同名判定一致:

```cpp
NCX_HD_INLINE bool is_gguf_iq_code(int code) {
    return code >= DC_IQ1_M && code <= DC_GGUF_MXFP4;
}
```

  同文件 L63-65 另有 `is_trellis_code(int code) { return code >= DC_TQ2_T && code <= DC_TQP7; }`——
  即 trellis 是 IQ 区间内部的一个**子集**判定,不是并列分支。

---

## 4. 对本仓库各条目的影响

| llama-swap 条目 | 引擎 | 是否受影响 | 说明 |
| --- | --- | --- | --- |
| `nemochonk-gyro-s` | `engine/nemochonk-gyro1/build-ncx-sm60/ncx` | **是,确定受影响** | trellis 码 ∈ IQ 区间,prefill(M > 8)必走 4 行 GEMV |
| `nemochonk-ncx` | `engine/nemochonk-0.2.42/build-ncx-sm60/ncx` | **大概率不受影响** | 若 `.strata` v3.1 pack 内 trunk 是 BF16 原生(`w.bf`),`qlin()` 第一行即返回,且 `w != d_wscratch` 成立 → 拿到 scratch → 走 L1039-1055 的 FP32 cuBLAS 快路。`Dockerfile` L72-73 对 PASCAL_SM60 的描述正是「FP32 cuBLAS prefill + float expert path, all dp4a off」,与此吻合。**注:模型文件在 NAS 数据卷上,未直接验 pack 编码,此条为推断** |
| `qwen4-*` / `qwen38-*` / `nemochonk-95b-*` | `strata` 服务端引擎(非 ncx) | **无关** | 不经过 `nc_bf16_linear` |

---

## 5. 数字对照:为什么不能直接指望 2.1×

| | issue 报告者 | 本仓库(README 实测) |
| --- | --- | --- |
| prefill | 172 → **361 tok/s**(2× P100,experts 全 VRAM) | Gyro-S **18.9–39.5 tok/s**(README L71-72) |
| decode | 49.4 → 49.8 tok/s(**几乎不变**) | Gyro-S **12.0 / 12.1 tok/s**;Compact **32–34 tok/s** |
| 副作用 | GPU0 热专家槽 3292 → 3160(FP16 权重多占显存) | — |

三个关键差异,决定了「他的提速幅度」在我们这儿不成立:

1. **硬件与驻留策略不同**。他是 2 卡 + 64 GB,experts 全在 VRAM;我们是 1 卡 + 32 GB,
   experts 仅 62% 驻留 VRAM(9007/14336 热槽),其余靠 CPU experts 走 **2.6 GB/s host link**
   (8 线程 AVX2)。他的 profile 里占 39.7% 的 `g_in`,在我们这儿占比会低得多——
   我们的 prefill 瓶颈大概率在专家搬运,不在 trunk GEMV。
2. **他改的是 prefill,decode 完全没变**(49.4 → 49.8)。我们的痛点恰恰是 decode 12 tok/s。
   decode 时 M = 1,走 `nc_kernels.cu` L1022-1025 的 `M <= 8` 分支
   (`launch_bf16_gemv_small`)或 `launch_gemv_iq_bf16`,**根本不经过那个 4 行循环**。
   打了这个补丁,Gyro-S 的 12 tok/s 不会变。
3. **显存反噬风险**。FP16 trunk 路径要额外显存(FP16 权重 + FP16 激活 + FP32 输出 tile),
   他那边热专家槽就掉了 132 个。我们 Gyro-S 已 pinned 18.38 GiB、显存实占 15.54 GiB,
   32 GB 主机本就偏紧(README L86-88 已记录 vision 场景下 ncx 会自适应少 pin experts),
   再吃一块可能挤压 experts 驻留率,**反而更慢**。

---

## 6. 相关上游 PR / issue 状态(影响「要不要自己打补丁」)

| 编号 | 内容 | 在本仓库树里? | 状态 |
| --- | --- | --- | --- |
| #10399 | FP32 cuBLAS BF16 prefill(复用 scratch),`NCX_BF16_F32` | ✅ 在 | closed |
| **#12173** | #12109 评论里 lyesrock 提的:给 sm_61(P40)加 **opt-in FP32 专属 scratch**(`NCX_TRUNK_F32=1`);2× P40 prefill 147.7 → 431.7 tok/s,1× P40 122.2 → 189.5,decode 不变,temp-0 贪心文本 on/off 完全一致 | ❌ 不在(全树 grep 无 `NCX_TRUNK_F32`) | open |
| #11799 | sm_60 opt-in FP16 HFMA2 **decode** experts | ❌ 不在 | open |
| #11576 | IQ verify buffer 在 graph capture 之前分配(修双卡冻结) | ❌ 不在 | open |
| #10671 | 把 `f16tc` 收窄到只 sm_70 | — | open |
| #10523 | P100 上 ncx 能编能跑的小补丁(本仓库 `ncx_arch.hpp` L291 的注释引用了它和 #10716) | 部分(架构配置已含) | closed |

lyesrock 在 #12109 评论里还特意指出:**「On sm_60 your FP16 route should stay the faster
one; the two changes are complementary.」**——即在 P100 上 FP16 trunk 路线仍优于 FP32 scratch
路线,两者互补(前者吃 GP100 的原生 FP16 算术速率,后者解决 sm_61 没有快速 FP16 的情况)。

---

## 7. 建议

**当前决定:不打这个补丁**(2026-12-29)。三条理由:

1. **治不到我们的病**。它只加速 prefill;我们 Gyro-S 的 12 tok/s 是 decode + host link 问题,
   补丁后不变(见第 5 节第 2 点)。
2. **数值未经验证**。issue 作者自己写了 "I have not measured KLD or top-1",并援引 #10399
   的先例(256/268 top-1 与 stock 一致,所以那个也做成 opt-in)。FP16 操作数 + FP32 累加会
   改变舍入路径,可能偏移输出。
3. **显存反噬风险**。见第 5 节第 3 点。

**如果将来要试**,正确做法:

- 改 `engine/nemochonk-gyro1/src/nemochonk/ncx/ncx_main.cu` L1909,把 `arch.sm >= 70` 放宽成
  `(arch.sm == 60 || (arch.sm >= 70 && arch.sm < 80))`,**并且做成 opt-in**
  (仿照现有 `NCX_F16_TRUNK` 再加一个环境变量,例如 `NCX_F16_TRUNK_SM60`),默认关——
  这样不影响现有行为、可 A/B、也不会在别人拉镜像时意外改变数值。
- 验证手段:
  - 性能:`NCX_PROF=1 ncx bench --model <pack> --ctx 8192 --prompts prompts.json --gen 16`,
    看 `g_in` / `ffn_moe_rest` / `x_w2` 三项占比变化;
  - 数值:Golden-36 KLD / top-1、贪心与投机 parity(issue 作者标注 "Not run" 的那几项);
  - 质量:针检索(3K / 8K / 16K)、工具调用、推理请求、密集版面 OCR。
- **成本提醒**:`engine/**` 在 `.github/workflows/build-image.yml` 的 `paths` 过滤器里,
  改 vendored 树并推送到 main 会触发一次**完整重建**(上次 gyro1 构建耗时 31m30s)
  + GHCR 推送 + 阿里云 ACR 镜像。

**更划算的路线**(与 `README.md`「引擎辨析」节里写的「日后想跟上游 0.2.44」一致):
等 #12109 / #12173 / #11799 落地,把 gyro1 的 trellis 补丁(`ncx_iq_*.cuh` 的 TQ 分支 +
`ncx_pack.cpp` 的 `state_bits` / `prism.hadamard` 解析)rebase 到 0.2.44+ 基线上,
一次性拿到 #11799 的 **decode** FP16 HFMA2 experts——那个才真正打在我们 12 tok/s 的痛点上。

---

## 附:复现 issue 场景的构建命令(供参考,非本仓库用法)

```bash
cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_NEMOCHONK=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=60
cmake --build build --target ncx
```

本仓库 `Dockerfile` L96-101 的实际用法(只建 `ncx` 目标、不带 `STRATA_EXPERIMENTAL_SM60`):

```bash
cmake -S src/engine/nemochonk-gyro1/src/nemochonk \
      -B src/engine/nemochonk-gyro1/build-ncx-sm60 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=60
cmake --build src/engine/nemochonk-gyro1/build-ncx-sm60 --target ncx -j "$(nproc)"
```

`CMAKE_CUDA_ARCHITECTURES=60` 这个写法本身是个 trick:它让 CMake 认为架构是用户显式设定的,
从而跳过默认从 sm_75 起步的多架构列表(`Dockerfile` L74-75 / L90-91 有说明)。