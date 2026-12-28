# Strata on one Tesla P100 (16 GB) + 32 GB RAM: Docker image, kernels and patches

## 我的测试环境(Docker 镜像,实测参考)

- **GPU:** Tesla P100 16 GB(sm_60,无 dp4a / tensor core)
- **CPU / 内存:** i5-13500H(12 核 / 16 线程,AVX2,无 AVX512)+ 32 GB DDR4
- **注意**:两个 `nemochonk-95b-*` 条目(Q4_K_XL 与 Q8_K_XL,GGUF + fork 引擎)**均需 64 GB+ 主机内存**,32 GB 机器加载时会被 OOM kill(SIGKILL,2026-12-24 实测);32 GB 请选 Qwen4 系列或 `nemochonk-ncx`(下节:`.strata` v3.1 + ncx 引擎,32 GB 实测可跑)。
- **软件:** Ubuntu 宿主机 + Docker / nvidia-container-toolkit;镜像内 CUDA 12.9 / Ubuntu 24.04
- **服务:** `ghcr.io/yvaine2007/strata-p100` 镜像,llama-swap 单模型热切换(用法见 `docker/README-Docker.md`)

## 我的实测

| 模型 | 量化 / 格式 | 显存占用 | 加载时间 | 生成速度 | 所用 run JSON / 改动 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| `nemochonk-ncx`(NemoChonk-Nano-95B-A7B-Preview) | `.strata` v3.1 `Compact.strata`(38.15 GB,SHA256 `27d479070590101277acbeed0efdc0c525b0ee06bbc5b14d464e208560a60812`) | trunk + KV 驻留 P100 16 GB;experts 走 ncx RAM 分层(pinned ~2 GiB + pageable 溢出,按空闲 RAM 自适应) | ~100 s | **32–34 tok/s**(temp=1.0) | 数据卷 `run/nemochonk-ncx/nemochonk-ncx.json`(`--ctx 65536`、args 加 `--vision`;llama-swap 条目已固化进镜像) | expert cache 命中 82.8% / 91.3%;Reasoning 折叠、OpenAI + Anthropic 端点、干净退出、看图(in-process vision)与 64K 上下文均验证通过 |
| `nemochonk-gyro-s`(NemoChonk-Nano-95B-A7B-Gyro-S) | trellis GGUF `NemoChonk-Nano-95B-A7B-Gyro-S.gguf`(21.61 GiB,TQ2_T/TQK6/TQK7/TQP5..7) | trunk + KV 驻留 P100 16 GB(实占 15.54 GiB / PLAN 15.89);experts 62% VRAM(9007/14336 热槽)+ CPU experts 自动启用(host link 2.6 GB/s,8 线程 AVX2),pinned 18.38 GiB | ~75 s | **~12 tok/s**(temp=1.0) | 数据卷 `run/nemochonk-gyro-s/nemochonk-gyro-s.json`(`--ctx 65536`;种子 `my-json/docker/`;llama-swap 条目已固化进镜像) | 质量 3/3(纠缠解释/五言绝句/17×23);比 Compact 慢 ~3 倍;实验/备用条目 |

### `nemochonk-ncx`:NemoChonk Nano 95B A7B Preview(`.strata` v3.1 + ncx 引擎)—— 32 GB 实测可跑

与 `nemochonk-95b-*` 两个 fork 条目(GGUF + `strata-nemochonk --serve`,需 64 GB+)不同,这条走
**vendored Strata v0.2.42 的 ncx 引擎**(`engine/nemochonk-0.2.42`,CI 编出 `build-ncx-sm60/ncx`),
直接加载 `.strata` v3.1 pack;experts 由 ncx 自己的 RAM 分层管理(pinned + pageable 溢出),
**32 GB 宿主机实测可用**:

- **模型文件**(数据卷 `models/NemoChonk-Nano-95B-A7B-Preview-GGUF/`):`Compact.strata`
  (38,153,666,560 B,当前使用)、`NemoChonk-Nano-95B-A7B-Vision.strata`(1,742,110,720 B,
  看图用——ncx 自带编码器,**无需 mmproj**)、`DMTP5.strata`(1,075,544,064 B,已下载未启用)、
  `tokenizer/`(9 个文件,含 `tekken.json` 33.5 MB)。
- **部署**:run JSON 放数据卷 `run/nemochonk-ncx/nemochonk-ncx.json`(镜像更新不丢);
  llama-swap 条目 `nemochonk-ncx` 已固化进镜像(`docker/llama-swap-config.yaml`)。run JSON
  关键字段:`exe` → `/opt/strata/src/engine/nemochonk-0.2.42/build-ncx-sm60/ncx`、
  `arch: "nemochonk"`、`args` 含 `--model <Compact.strata>` 与 `--ctx 65536`、`tokenizer` →
  上面的 `tokenizer/` 目录、`sampling` temp 1.0 / top_p 1.0 / min_p 0.005(与 generation_config 一致)。
- **看图(in-process vision,实测通过)**:run JSON 的 `args` 里加
  `--vision /mnt/models/strata-data/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Vision.strata`。
  **不要**加顶层 `"vision"` 段(那会去拉起容器里不存在的独立编码器进程)。P100 上 vision
  编码器自动落 CPU(auto 模式需 ≥22 GiB 显存才上 GPU);ncx 会自动把 RAM keep 从 2 提到 5 GiB
  (少 pin ~3 GiB experts,不会 OOM,decode 或略降)。生效信号:引擎 INFO 行带 `images=1`、
  `/v1/models` 的 input_modalities 含 `image`、启动 stderr 有 `[ncx] vision encoder on CPU`。
  serve 侧的 [IMG] 网格展开补丁已进 vendored serve 树(`server.py` / `nemochonk_kind.py` /
  新增 `nemochonk_images.py`)。
- **上下文**:`ncx plan` 探测(纯计算、不分配显存,服务器运行时可安全跑)显示 32K/64K 起始
  显存均 15.625 GiB(KV elastic);64K 满载约 16.25 GiB 贴边但实测稳定。run JSON 已用
  `--ctx 65536`,llama-swap 条目 `capabilities.context` 同步为 `65536`,64K 上下文实测通过。
- **裸吞吐 / 自检参考**:`ncx run --model <pack> --ids <ids> --gen 32 --ctx 8192`(裸吞吐)、
  `ncx s5check --model <pack>`(编解码自检)、`ncx image --vision <Vision.strata> --image <png>
  --ids-file <f> --gen N`(单图;ids-file 里 [IMG]=10 占位数须等于网格数)。

### `nemochonk-gyro-s`:NemoChonk Nano 95B A7B Gyro-S(trellis GGUF + ncx 引擎)—— 实验/备用,32 GB 实测可跑

**trellis 量化 Gyro GGUF 包的唯一运行时**是 vendored
**agentionai/Strata v0.2.40-gyro1** fork(`engine/nemochonk-gyro1`,CI 编出
`build-ncx-sm60/ncx`;引擎版本串 0.1.92)——`nemochonk-0.2.42` 树没有
TQ2_T/TQK6/TQK7/TQP5..7 编解码器。此条目定位**实验/备用**:比 `nemochonk-ncx`
(Compact)慢 ~3 倍(sm_60 无 DP4A 走 FP32 路径 + experts 仅 62% VRAM 驻留 +
host link 2.6 GB/s),但可用且质量有保障。

- **模型文件**(需手动放置,数据卷 `models/NemoChonk-Nano-95B-A7B-Gyro-GGUF/`):
  `NemoChonk-Nano-95B-A7B-Gyro-S.gguf`(23,206,001,120 B ≈ 21.61 GiB,逐字节校验过)。
  当前在 `gyro-test/models/`,部署前挪到永久路径:`mkdir -p
  /mnt/models/strata-data/models/NemoChonk-Nano-95B-A7B-Gyro-GGUF && mv <旧路径> <新目录>/`。
  tokenizer 复用 `models/NemoChonk-Nano-95B-A7B-Preview-GGUF/tokenizer/`(Phase 0 已验证通用)。
- **部署**:run JSON 放数据卷 `run/nemochonk-gyro-s/nemochonk-gyro-s.json`(镜像更新不丢);
  种子在 `my-json/docker/nemochonk-gyro-s.json`(`mkdir -p run/nemochonk-gyro-s` 后拷过去);
  llama-swap 条目 `nemochonk-gyro-s` 已固化进镜像。run JSON 关键字段:`exe`/`cwd` →
  `/opt/strata/src/engine/nemochonk-gyro1/build-ncx-sm60`、`arch: "nemochonk"`、`args` 为
  `--model <Gyro-S.gguf>` + `--ctx 65536`、`sampling` temp 1.0 / top_p 1.0 / min_p 0.005。
- **Phase 0 实测(2026-12-28,P100 + 32 GB)**:加载 75.1 s;PLAN 15.51/15.89 GiB
  (trunk 2.69 + 专家池 8879 热槽 11.42 + scratch);VRAM 实占 15.54 GiB、pinned 18.38 GiB;
  `vram_experts=9007/14336`(62%);host link 2.6 GB/s → CPU experts 自动启用(8 线程 AVX2,
  2 次 miss 后 promote);elastic KV ON(granule 2.0 MiB,kv=bf16);decode **12.0/12.1 tok/s**、
  prefill 18.9–39.5;mtp=0、vocab=262144、prefix_cache=1、spec decode on。
- **质量 3/3**:量子纠缠解释(连贯中文,finish=stop)、五言绝句(「秋风扫落叶,霜月照寒潭。
  雁声过南浦,人归望故山。」格律全对)、17×23=391 ✓。ids 以 `[1,3,...]` 开头证实模板正确。
- **`--ctx 65536` 依据**:Phase 0 只测了 4096。ncx KV 是 elastic 的(Compact 32K/64K 起始
  显存均 15.625 GiB),65536 与 `nemochonk-ncx` 一致。不放心可先跑
  `ncx plan --model <Gyro-S.gguf> --ctx 65536` 探测(纯计算、不分配显存,服务器运行时可安全跑)
  再定;JSON 在卷上,改完重启生效。
- **看图(机制已查明,Gyro-S 未实测)**:ncx 的 `--vision` 只认 **`.strata` Vision pack**,
  **不认 GGUF mmproj**——`NcxVision::load()` 经 `ncx::Pack::open()` 打开并要求张量
  `vision_encoder.patch_conv.weight`,GGUF 没这张量会直接报 "not a Vision pack";官方仓库那个
  `mmproj-Nano-95B-A7B-F16.gguf`(3.11 GiB)是 `strata-nemochonk` 二进制(`--mmproj`)吃的,那个
  二进制跑不了 trellis Gyro-S。正确文件 = `NemoChonk-Nano-95B-A7B-Vision.strata`(1.74 GiB,**NAS
  已有**——`nemochonk-ncx` 看图用的同一个,在 `models/NemoChonk-Nano-95B-A7B-Preview-GGUF/` 下)。
  Gyro-S 同基座,3072 维 Pixtral 编码器,理论通用但**未实测**;要试在 `args` 加
  `--vision <该 Vision.strata 路径>` 后重启。注意 P100 < 22 GiB 时 vision 走 CPU(占 ~1.7 GiB host
  RAM),Gyro-S 已 pinned 18.38 GiB,32 GB 主机偏紧(引擎在 vision_loaded_cpu 时会自适应少 pin
  experts)。生效信号:启动 stderr 有 `[ncx] vision encoder on CPU`、`/v1/models` 的 input_modalities
  含 `image`;没加 `--vision` 时 serve 报 `images_not_enabled`。**不要**加顶层 `"vision"` 段(那会去
  拉起容器里不存在的独立编码器进程)。
- **MTP 不支持**:Gyro-S 无 MTP(官方仓库的 mtp-Q6_K 是 Gyro-M 的),run JSON 无 MTP 参数。

### 引擎辨析:`strata-nemochonk` / `ncx` / `ncsy`—— 名字相同,能力不同

上一节说 fork 是 trellis 的唯一运行时,这里把「为什么光看名字靠不住」讲透。
`engine/nemochonk-gyro1` 树里并存**三套**引擎代码,而 `strata-nemochonk` 这个产物名跨
backend 指代不同二进制:

| backend | 产物名 `strata-nemochonk` 实际是 | 跑 trellis 的二进制 |
| --- | --- | --- |
| CUDA(本仓库 P100) | `nc_main.cpp`(原生 safetensors/GGUF,吃 `--mmproj`) | `ncx`(不改名,独立产物) |
| HIP(AMD) | `ncx` 改名顶上(`nc_main.cpp` 降为 `strata-nemochonk-pr`) | `ncx` |
| SYCL(Intel) | `ncsy` 改名顶上 | `ncsy` |

改名出处:HIP lane `hip/CMakeLists.txt` L147-149(`set_target_properties(ncx OUTPUT_NAME
strata-nemochonk)` + 原 `strata-nemochonk` 改 `-pr`),SYCL lane `sycl/ncsy/CMakeLists.txt`
L47-48;**CUDA lane 不改名**(`src/nemochonk/CMakeLists.txt` L178 `strata-nemochonk` =
`nc_main.cpp`、L219 `ncx` 独立)。这套命名在 agentionai fork 与上游 Niko1221/Strata
(main / v0.2.44)**逐字相同**——名字层面区分不了「能不能跑 Gyro」。真正的分界在 ncx 源码:

- **gyro1 fork 的 `ncx` 有 trellis**:`DC_TQ2_T=49 / DC_TQK6=50 / DC_TQK7=51`(GGUF 类型
  144/145/146)与 TQP5..7、`is_trellis_code()`、`agention.trellis.state_bits` 解析与校验
  (`ncx/ncx_pack.cpp` L634、L679-680)、`prism.hadamard` 块旋转;解码内核铺满
  `ncx_iq_experts.cuh` / `ncx_iq_trunk.cuh` / `ncx_kernels.cu` / `ncx_hip_iq.cuh`。
- **上游 main / v0.2.44 的 `ncx` 没有**:codec 自述「Cleanroom GGUF IQ*/Q4_K/Q8_0
  (GSQ-RCO)」,DC_ 枚举到 `DC_R4_IQ1_16=46` 为止,无 `DC_TQ*`、无 `is_trellis_code`;
  `ncx_pack.cpp` 的类型尺寸 switch 无 `C_TQ*`(default 返回 0),喂 144/145/146 直接加载
  失败。对上游 ncx 全部源码做大小写不敏感 grep `trellis|state_bits|agention|DC_TQ|C_TQ`
  **零命中**(v0.2.44 tag 同样零命中;阳性对照:同一套 grep 在 gyro1 命中 82 处)。

**结论**:HF 卡片那句「Gyro runs with `strata-nemochonk` engine」指的是 **agentionai 自己
带 trellis 的运行时**——AMD/Intel 上它经改名恰好就叫 `strata-nemochonk`,CUDA 上同名产物
是 `ncx`。纯上游 v0.2.44/main 任何 lane 都**开箱跑不了 Gyro-S**(只能跑标准 NemoChonk
GGUF / `.strata` pack)。本仓库 P100 是 CUDA lane,跑 Gyro-S 的是 `Dockerfile` 以
`--target ncx` 编出的 `engine/nemochonk-gyro1/build-ncx-sm60/ncx`,不是 `strata-nemochonk`。
日后想跟上游 0.2.44:不能直接换二进制,需把 gyro1 的 trellis 补丁(`ncx_iq_*.cuh` 的 TQ
分支 + `ncx_pack.cpp` 的 state_bits/prism 解析)rebase 上去。

### my-json:Qwen3.8 / Qwen4 共 14 个条目 —— 全部实测加载正常

把旧主机的 14 个 run JSON 转进数据卷(转换与验证脚本见 `my-json/README-转换说明.md`),
`gyro-m-64k-mtp` 等 14 个 key 全部实测加载正常、drafter 无降级。**一个坑**:q38 条目 
`--expert-profile` 指向的 `qwen38-data/expert-profile.bin`,若文件头不是 `STRP` 魔数,引擎直接
硬退(`read_expert_profile: ... does not start with STRP`);此文件被 9 个 q38 key 共享,可从旧主机 
`/opt/strata/terminal/data/expert-profile.bin` 拷贝,或在容器里用 
`engine/qwen38-0.2.11/tools/make_profile.py --no-base --out <卷路径>` 重建——修一次救全部 9 个 q38 key。

## 上游原作者的环境与数据(历史参考)

> 以下配置与速度来自上游原作者的机器(**Xeon E5-2697 v3 + 125 GiB 内存**)。32 GB
> 宿主机上大部分条目跑不动——可行性对照见 `docker/README-Docker.md` 的「32 GB 内存
> 宿主机的可行性」。

Everything here was measured on one machine:
- **GPU:** Tesla P100-PCIE-16GB (GP100, sm_60: no dp4a, no tensor cores). A GTX 750 Ti in the same box is display only.
- **CPU and RAM:** Xeon E5-2697 v3 (14 cores), 125 GiB RAM.
- **Software:** Ubuntu 24.04, CUDA 12.9.
- **Serving:** the models are served one at a time through llama-swap.

There are nine setups (Strata setups built on top of [Niko1221/Strata](https://github.com/Niko1221/Strata) — full credit to Niko for the Strata engine and Qwen4 `q4_lite` support, and [RubenTorney/Strata](https://github.com/RubenTorney/Strata) for NemoChonk support). Self-contained, pre-patched source snapshots for NemoChonk and Qwen are now also vendored under [`engine/`](engine/README.md) so builds no longer depend on upstream commits staying available (Inkling support is dropped from `engine/`, while `inkling2/` is kept as-is).

| Folder | Model | Engine | Speed on this machine |
| --- | --- | --- | --- |
| `nemochonk-95b-ud-q4-k-xl/` | **Mistral 5 NemoChonk Nano 95B `UD-Q4_K_XL`** (Unsloth `UD-Q4_K_XL` + `Q8_0` MTP + `mmproj-F16` Pixtral CPU vision) | Strata `feat/nemochonk-nano-95b` + lossless `Q8_0`->`Q8_P` repack, `sm_60` `HFMA2`+`PRMT` `Q8_P`/`Q4_P` GEMV, opt-in `STRATA_NC_TRUNK_Q4=2` (edge/output/indexer/latent/MTP protected at `Q8_P`/`F16`), `BLK_CHUNK=2` AVX2 Phase 5, `--cpu-threads 16`, 128K draft shortlist, 256K Elastic VMM (`123/512` VRAM slots = `24.0%`) | **65.6–77.6 tok/s decode** (`temp=1.0`, `70.9–86.4%` MTP accept), **598–613 tok/s prefill** (`pp=2048`) |
| `nemochonk-95b-ud-q8-k-xl/` | **Mistral 5 NemoChonk Nano 95B `UD-Q8_K_XL`** (Unsloth `UD-Q8_K_XL` + `Q8_0` MTP + `mmproj-F16` Pixtral CPU vision) | Strata `feat/nemochonk-nano-95b` (`a4ef6f0`) + `sm_60` `dp4a` / `cublasHgemm` FP16 trunk, `R=2` FP16 GEMV, grouped MXFP4 (`cnt=1..4,8`), scratch aliasing, pinned zero-copy 3-slot cold staging & `PromoWorker`, AVX2 2-row Q8 MXFP4, lossless sampled MTP + GPU `min_p` compaction, `STRATA_NC_OUTPUT_Q8=1`, 256K Elastic CUDA VMM (`--elastic 1 --kv-init 4096`) | **50.76 tok/s decode** (`temp=1.0` OpenCode coding, 73.0% MTP) / **49.15 tok/s** (16K gen, 87.4% MTP), **534–582 tok/s long prefill** (up from **27 tok/s decode** / **180 tok/s prefill**) |
| `qwen4-q6k-and-qwen38-nvfp4/` | **Dec 8–16 Updates: Qwen4-35B-A3B `QUASAR-QAT Q6_K` + Qwen3.8-Flash-Next `NVFP4-GPTQ`** (DFlash2 / Dec 7 MTP + BF16 PLE + CPU vision) | Strata `0.2.25` (`q4_lite` & `flash_next`) + Mapping-B `LDG.128` `Q6_K`, `sm_60` `NVFP4` XMAD, L1D 2-row AVX2 `NVFP4` & `Q6_K`/`Q4_K`/`Q5_1`, `G=12` `HFMA2` decode attn, `LR=320` `HFMA2` `HC_Q8`, `Q8_0` `HFMA2` GEMV, `STRATA_MTP_PENALTY`, `STRATA_ZERO_ATTN_HEADS` | **Qwen4 `Q6_K`: 121.6 tok/s greedy avg (130.7 med, 139.6 max) / 116.4 tok/s sampled avg**, **1,075–1,179 tok/s pp**; **Qwen3.8 `NVFP4-GPTQ`: 55.6 tok/s avg (58.9 med, 66.6 max)**, **450–534 tok/s pp** |
| `qwen38-strata-0.2.11-dec11/` | **Dec 8–11 Updates: Qwen3.8-Flash-Next on Strata 0.2.11** | Strata `0.2.11` + `STRATA_Q6_INPLACE=1` (`539 GB/s` `Q6_K` `LDG.128`), `LR=320` `HFMA2` `HC_Q8`, `STRATA_DF2_SPEC_PROB=1` + Viterbi + penalties, `STRATA_L2_PF=1` | Incremental `-p1` & full patches over `looped-qwen38-iq3s/` / pristine `0.2.11` |
| `qwen4 35b a3b patches/` | **Qwen4-35B-A3B `UD-Q4_K_XL`, `UD-Q6_K_XL`, & `Q8_0`** (Unsloth + Engram in RAM + Dec 7 Unsloth MTP `IQ4_NL` or RadixArk DFlash2 + CPU vision) | Strata `0.2.25` (`q4_lite`) + custom `sm_60` XMAD/HFMA2, `Q8_0` in-place, `HFMA2` FlashDecoding int8 attn, & AVX2 `Q6_K`/`Q8_0` kernels | **Q4/Q6: 108–109 tok/s avg**, **Q8 + Dec 7 MTP: ~103–119 tok/s short/code & ~95–96 tok/s sustained at 64K–128K ctx**, **1,125–1,186 tok/s long prompt** (256K ctx) |
| `qwen4-35b-a3b-nariq/` | **Qwen4-35B-A3B NariQ trellis** (nari-labs `2p50-vram-p1-no-ple`, 100% VRAM experts + `IQ4_NL` dense + Dec 7 MTP + BF16 engram in RAM + CPU vision) | Strata `qwen4-p100` (`c84775f`) + all-VRAM `LDG.128` `Q3_NL_256` MoE engine (PRMT/XMAD verify, warp-LUT FP16 dequant + 8-stream HGEMM prefill, region-tail workspace), deferred IQ4_NL head packing, `--prefill 4096` | **130.4–179.7 tok/s greedy (154.5 avg) / 125.2–187.6 sampled (156.0 avg)**, **1229–1234 tok/s long prefill** (256K ctx) |
| `inkling2/` | Inkling-2-Mini, ISTA-DASLab GSQ-RCO IQ3_S (+ DFlash 2) | PolyStrata fork + P100 kernels & FP16 prefill | 55–80 tok/s decode, 378–532 tok/s prompt reading (5.6K–90K) |
| `smart-iq3s/` | Swift 1.5 Qwen3.8-Flash-Next IQ3_S_G8 (UkisAI GSQ-RCO) & UD-Q5_K_XL | Strata 0.2.11 + sm_60 kernels | ~46–80 tok/s decode (62.3 median across tasks with DFlash 2), ~660 tok/s prompt |
| `looped-qwen38-iq3s/` | **Looped-Qwen3.8-Flash-Next (`T=2`)** IQ3_S (ISTA-DASLab GSQ-RCO + `alesha-pro` 268 MB adapter + DFlash 2) | Strata 0.2.11 + custom `sm_60` FP16 loop kernels | 33.2–51.5 tok/s decode (40.8 median / 41.6 avg), ~410–414 tok/s prompt (10K–18K) |

`llama-swap-config.yaml` is the whole llama-swap config these are served from (`smart`, `smart-ista`, `smart-q5`, `smart-abliterated`, `inkling`, `qwen4`, `qwen4-q6`, and `qwen4-q8`). The API key is not in it: it is read from the environment (`${env.STRATA_KEY}`). See `qwen4-q6k-and-qwen38-nvfp4/llama-swap/qwen4-qwen38-entry.yaml` for the newer `qwen3.8-fn-nvfp4` and `qwen4-q6-k` entries.

## `nemochonk-95b-ud-q4-k-xl/` - Mistral 5 NemoChonk Nano 95B `UD-Q4_K_XL` on Tesla P100 (`sm_60`)

Plug-and-play Tesla P100 (`sm_60`) bundle for **[unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) (`UD-Q4_K_XL`)** + **`Q8_0` MTP drafter** + **Pixtral CPU vision (`mmproj-F16.gguf`)** at **256K Elastic CUDA VMM context (`262,144` tokens)**:

- **`patches/strata-nemochonk-p100-ud-q4-k-xl.patch`**: lossless `Q8_0`->`Q8_P` repacking (`KQ_lin=0`), `sm_60` `HFMA2`+`PRMT` `Q8_P`/`Q4_P` GEMV, opt-in `STRATA_NC_TRUNK_Q4=2` (`dense=3.50 GiB`, `123/512` VRAM expert slots vs `105/512` on `UD-Q8_K_XL`), `d_shared_inter` scratch aliasing, `BLK_CHUNK=2` AVX2 Phase 5, and `test_q4p_gemv_and_dequant()`.
- **`src/`**, **`run/nemochonk-nano-95b-ud-q4-k-xl.json`**, **`bin/`**, **`llama-swap/nemochonk-q4-entry.yaml`**, **`build-flags.txt`**, and **`README.md`**.

## `nemochonk-95b-ud-q8-k-xl/` - Mistral 5 NemoChonk Nano 95B `UD-Q8_K_XL` on Tesla P100 (`sm_60`)

Plug-and-play Tesla P100 (`sm_60`) bundle for **[unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) (`UD-Q8_K_XL`)** + **`Q8_0` MTP drafter** + **Pixtral CPU vision (`mmproj-F16.gguf`)** at **256K Elastic CUDA VMM context (`262,144` tokens)**, improving P100 performance from **~27 tok/s decode / ~180 tok/s prefill** to **49.15 tok/s decode (16K output, 87.4% MTP) / 570.67–581.77 tok/s prefill**:

- **`patches/strata-nemochonk-p100-ud-q8-k-xl.patch`**: complete `-p1` patch on `RubenTorney/Strata` (`feat/nemochonk-nano-95b` @ `a4ef6f0`), including `sm_60` `dp4a` (`PRMT`+`XMAD`), native FP16 trunk storage (`STRATA_NC_BF16_AS_F16=1`) + `cublasHgemm` + `k_widen_f16_inplace_sm60`, DSA 4-way stacking, pinned 3-slot zero-copy cold expert staging + calibrated dynamic GPU/CPU split, AVX2 2-row branch-free MXFP4 Q8 + parallel reductions, GGUF `Q8_0` MTP (`blk.40.*`) + KV-only dead-compute skip, `eprof` slot fix, Strata Web Chat (`/`, `/v1/status`, SSE keepalives), and `server.py` (`vision.model` optional).
- **`src/`**, **`run/nemochonk-nano-95b-ud-q8-k-xl.json`**, **`bin/`**, **`llama-swap/nemochonk-entry.yaml`**, **`build-flags.txt`**, **`REPORT.md`**, and **`README.md`**.

## `qwen4-q6k-and-qwen38-nvfp4/` - Dec 8–16 Updates: Qwen4 `QUASAR-QAT Q6_K` & Qwen3.8-Flash-Next `NVFP4-GPTQ` on Strata 0.2.25

Added in a new folder so `qwen4 35b a3b patches/` stays intact:
- **`patches/`**: `01-strata-0.2.25-qwen4-qwen38-dec16-full.patch` (full `-p1` patch on `v0.2.25` `781d7d5`), `02-p100-sm60-qwen4-qwen38-dec16-kernels.patch` (on top of upstream Qwen4 PRs `b21b75e`), and `03-dec08-dec16-incremental-over-dec07.patch` (clean incremental upgrade over `qwen4 35b a3b patches/`).
- **New `sm_60` CUDA & AVX2 CPU kernels:** Pascal `sm_60` `NVFP4` (`type == 40`) XMAD GPU experts + coalesced `__half2` prefill dequant, L1D-prepacked 2-row AVX2 `NVFP4` CPU kernels (`nvfp4_avx2.cpp`), Mapping-B `LDG.128` XMAD `Q6_K` GPU experts (`gu_q6k_kernel_sm60` / `down_q6k_512_kernel_sm60`) + coalesced `Q6_K` dequant, `G=12` `HFMA2` FlashDecoding `int8` decode attention (`qsa_attn_sm60.cuh`), `LR=320, Q8_KC=640` `HFMA2` `HC_Q8` (`fused_gr.cu`), `HFMA2` in-place `Q8_0` dense/head GEMV (`q8_sm60.cuh`), 2-row pre-packed AVX2 `Q6_K`/`Q4_K`/`Q5_1` CPU experts (`kq_dots_avx2.cpp`), `STRATA_MTP_HC_Q8`, `STRATA_MTP_PENALTY=1`, device-`top_k` `coupled_split_part_kernel`, `STRATA_ZERO_ATTN_HEADS`, the multi-GPU `--layer-split` + `--draft dflash2` deferred-draft `df2_win_taps` fix, plus A/B-verified PR #6/#7 ports (`STRATA_ROPE_TABLE_SKIP=1` → `4,681` VRAM slots, `STRATA_KV_STREAM_FAST=1`, `F2I.U8.F16.TRUNC` `sm_60` fix, `STRATA_MTP_PRIORITY=1`, `STRATA_RESIDENT_PLAN_FAST=1`, and fused prefill `STRATA_PF_FUSE_*=1` / `STRATA_GDN_CONVL2=1` yielding `113.0 tok/s` avg & `1,102.3 tok/s` prefill on `qwen4-q6-k`).
- **`run/` & `llama-swap/`**: tuned `qwen4-35b-q6_k.json`, `qwen38-nvfp4-gptq.json`, `qwen4-qwen38-entry.yaml`, `build-flags.txt`, and `REPORT.md`.

## `qwen38-strata-0.2.11-dec11/` - Dec 8–11 Qwen3.8-Flash-Next Updates on Strata 0.2.11

Added separately from `smart-iq3s/` and `looped-qwen38-iq3s/`:
- **`patches/`**: `strata-0.2.11-dec08-dec11-incremental.patch` (on top of `looped-qwen38-iq3s/strata-0.2.11-p100-looped-full.patch`) and `strata-0.2.11-p100-dec11-full.patch` (on pristine `0.2.11`).
- **Includes:** `STRATA_Q6_INPLACE=1` (`kernel_q6p_xmad` `539 GB/s` + `kernel_q6p_hfma2`), `LR=320, Q8_KC=640` `HFMA2` `HC_Q8`, `STRATA_DF2_SPEC_PROB=1` + Viterbi lookahead + penalties, and `STRATA_L2_PF=1`.

## `qwen4 35b a3b patches/` - Qwen4-35B-A3B `UD-Q4_K_XL`, `UD-Q6_K_XL`, & `Q8_0` + Dec 7 MTP / DFlash2 on Strata 0.2.25 (Plug-and-Play)

Plug-and-play Tesla P100 (`sm_60`) bundle for **[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q4_K_XL`, `UD-Q6_K_XL`, & `Q8_0`)** paired with the standalone **engram table locked in RAM** (`--ple-io ram`) and either **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** (`q4_0-selq4.pack`, 213 MiB) or **Unsloth's Dec 7 updated MTP (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` -> `rt-iq4nl`: `IQ4_NL` experts + `--mtp-q4 all` `Q4_0` dense/head)** on **[Niko1221/Strata](https://github.com/Niko1221/Strata) `v0.2.25`** at full 256K context (`262,144` tokens, `int8` KV streaming, and own-tower CPU vision):

- **`setup_qwen4_p100.sh`** & **`README.md`**: one-command plug-and-play installer supporting `--quant q4|q6|q8` and `--drafter auto|mtp|dflash2` (automatically defaults `q8` to Unsloth's Dec 7 MTP `IQ4_NL` + `Q4_0`, upgrades existing P100 checkouts cleanly, and writes ready-to-run JSON configs) + full manual guide with credits to Niko (`Niko1221/Strata`), Unsloth, RadixArk, and Qwen.
- **`patches/`**: `strata-0.2.25-qwen4-p100-full.patch` (single-shot patch against `Niko1221/Strata` `v0.2.25` `781d7d5`), `01-qwen4-upstream-prs-7774-7782-7783-7786.patch`, complete 32-file `02-p100-sm60-q4lite-kernels.patch`, plus incremental patches `03` (DFlash2 + `HFMA2` + AVX2 `Q6_K`), `04` (AVX2 `Q8_0` + `sm_60` `Q8_0`/`IQ2`/`IQ3`), and **`05-qwen4-q8-mtp1207-sm60-hfma2-flashattn.patch`** (zero-VRAM in-place `[qs|d]` `Q8_0` dense & LM/draft head `LDG.128` GEMV `STRATA_Q8_INPLACE=1`, packed `HFMA2` `Q8_0` Hyper-Connections `STRATA_GR_Q8_SM60=12`, software-pipelined `LDG.128` `Q8_0` GPU experts `STRATA_KQ_EXPERT_SM60=1`, and **Pascal `sm_60` `HFMA2` FlashDecoding Split-K `int8` decode attention `STRATA_ATTN_SM60_HFMA2=1`**, reaching **~95.2–95.7 tok/s** sustained decode at **64K–128K context**).
- **`profiles/expert-profile-qwen4-40x256.bin`**: pre-trained 40×256 expert routing profile (82 KB).
- **`run/qwen4-35b-q4kxl.json`**, **`run/qwen4-35b-q6kxl.json`**, **`run/qwen4-35b-q8_0.json`**, **`bin/`**, **`llama-swap/qwen4-entry.yaml`**, **`opencode/qwen4-opencode-snippet.json`**, **`tools/`**, and **`REPORT.md`**: tuned P100 configs (`q8_0.json` pre-configured for Dec 7 Unsloth MTP `rt-iq4nl`, `STRATA_ATTN_SM60_HFMA2=1`, `STRATA_SELECT_LONG_AT=0`, `STRATA_Q8_INPLACE=1`, `STRATA_GR_Q8_SM60=12`, and `--vram-reserve-mib 256` for 0 graph recaptures through 128K–256K ctx).

## `qwen4-35b-a3b-nariq/` - Qwen4-35B-A3B NariQ (100% VRAM experts) on Tesla P100 (`sm_60`)

Plug-and-play Tesla P100 (`sm_60`) bundle for **[nari-labs/Qwen4-35B-A3B-NariQ-GGUF](https://huggingface.co/nari-labs/Qwen4-35B-A3B-NariQ-GGUF)** (`2p50-vram-p1-no-ple`): all 40×256 routed experts transcoded at load into VRAM-resident `LDG.128` `Q3_NL_256` (11.48 GiB, zero expert paging), `IQ4_NL` dense trunk/head, Dec-7 MTP (`--spec 6`), BF16 n-gram engram in RAM, CPU vision, 256K context:

- **`patches/strata-qwen4-nariq-p100-full.patch`**: complete `-p1` patch on `Niko1221/Strata` `qwen4-p100` `c84775f` (61 files, verified to apply clean), including the NariQ MoE engine (`nariq_moe.cu/.hpp`), warp-shared FP16 LUT prefill dequant, 8-stream region-reuse prefill, deferred in-place IQ4_NL head packing, and the v12 VRAM reclaim enabling `--prefill 4096`. Vendored snapshot: [`engine/qwen4-nariq/`](engine/qwen4-nariq/).
- **`src/`** (flat copies of all patched files), **`run/qwen4-35b-nariq.json`**, **`bin/`** (launch + drop-cache), **`llama-swap/qwen4-nariq-entry.yaml`**, **`tools/`** (dense extractors, parity test, bench harness), **`build-flags.txt`**, **`REPORT.md`**, and **`README.md`** (full model-file list with sources/hashes + derived-pack generation steps).

## `inkling2/` - Inkling-2-Mini IQ3_S on the P100


Updated from the earlier UD-Q8_K_XL setup to **ISTA-DASLab GSQ-RCO IQ3_S** with **DFlash 2** speculative decoding, **FP16 split-K prefill (`cublasHgemmStridedBatched`)**, and **long-context `q8_0` decode attention (`inkling_attend_fd_q8_kernel`)**.

- `polystrata-inkling2-p100.patch`: every change to
  [KurrynDev13/PolyStrata-Inkling2](https://github.com/KurrynDev13/PolyStrata-Inkling2) at `fb9880ff` (see `BASE-COMMITS.txt`). Apply it with `git apply` from the repo root. Includes:
  - `src/kernels/cuda/slots_sm60.cuh` and `src/kernels/cuda/kq_dense_sm60.cuh` (Pascal XMAD/shared-memory kernels + column-group fix).
  - `src/poly/hgemm_sm60.{hpp,cu}` (`STRATA_POLY_HGEMM_SM60=1`: FP16 prompt prefill via `cublasHgemmStridedBatched` for batches `>= 896` tokens).
  - `inkling_attend_fd_q8_kernel` (`STRATA_INK_ATTN_FD=1`) and `STRATA_INK_ATTN_ROWS=256` for long-context decode and prompt attention.
  - DFlash 2 drafter support (`STRATA_INK_DF2_FULL=1`, `STRATA_INK_DF2_SPLIT=0`) and Inkling 2 reasoning effort levels (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`).
- `llama.cpp-sm60-xmad-dp4a.patch`: sm_60 `ggml_cuda_dp4a` using PRMT sign-extension + four `XMAD.S16` instructions on the pinned llama.cpp commit (`3cf03257f2`).
- `llama-dflash2-inkling.patch`: llama.cpp DFlash 2 patch for Inkling 2.
- `build-flags.txt`: CMake cache entries (`CMAKE_CUDA_ARCHITECTURES=60`, `STRATA_EXPERIMENTAL_SM60=ON`).
- `run/inkling-iq3s.json`: current served run config (`--max-context 131072 --kv q8_0 --prompt-batch 2048 --window 4` with `inkling2-dflash2-Q8_0.gguf`). `run/inkling-q8.json` is kept from the earlier Q8 setup.
- `bin/inkling-launch`: llama-swap launcher script.
- `llama-swap/inkling-entry.yaml`: the `inkling` model entry.
- `tools/`: `cli.sh`, `forced.sh`, `tok.py`, `topk_compare.py`, `fix_dflash2_vocab.py`, `requant_p100.py`, `gguf_summary.py`, `apply_overlays.sh`, `job-lib.sh`.
- `REPORT.md` and `NOTES-2026-11-29-prefill.md`: full IQ3_S, DFlash 2, and FP16 prefill benchmarks and KL parity measurements.

## `smart-iq3s/` - Swift 1.5 Qwen3.8-Flash-Next IQ3_S_G8 & Q5 on Strata 0.2.11

Updated from ISTA-DASLab Qwen3.8-Flash-Next IQ3_S to **UkisAI Swift 1.5 Qwen3.8-Flash-Next IQ3_S_G8** (with linear-attention matrices in `Q8_0` and DFlash 2 drafting at `--draft-conf 0.8`), plus updated P100 optimizations across `smart`, `smart-q5`, and `smart-abliterated`:

- `strata-0.2.11-p100.patch`: full `diff -ruN` against the pristine Strata 0.2.11 release tree. Includes:
  - sm_60 kernels: `iq_gu_sm60.cuh`, `kq_sm60.cuh`, `kq_dense_sm60.cuh` (with column-group fix), `kq_expert_sm60.cuh`, and `ds4_q5k_sm60.cuh`.
  - Prefill & attention updates: `src/prefill/gemm.cu`, `src/prefill/prefill.cpp`, `src/kernels/cuda/qsa_pattn.cu`, `src/kernels/cuda/dflash2.cu`, `src/kernels/cuda/fused_gr.cu`, `src/kernels/cuda/verify_kernels.cu`.
  - Parity & benchmark tools under `tools/` and `serve/` updates.
  - `CHANGED-FILES.txt` lists all added/modified files.
- `build-flags.txt`: CMake cache entries of `build-sm60` (`CMAKE_CUDA_ARCHITECTURES=60`, `STRATA_EXPERIMENTAL_SM60=ON`).
- `run/swift-iq3s-g8.json`: current served `smart` config (Swift 1.5 IQ3_S_G8, `--kv int8 --kv-resident 32768 --spec 6 --draft dflash2 --draft-conf 0.8 --pcie-frac 0.22 --pool-workers 13`, `STRATA_HGEMM_SM60=3`, `STRATA_GR_V3=1`, `STRATA_PATTN_SM60=1`, `STRATA_QFUSE=1`, `STRATA_SELECT_SIMT=2`, etc.).
- `run/smart-q5.json` and `run/smart-q5-abl.json`: updated `UD-Q5_K_XL` configs (`STRATA_KQ_EXPERT_SM60=1`, `STRATA_KQ256=1`, `STRATA_HGEMM_SM60=2`, `--pcie-frac 0.08`, `--pool-workers 13`). `run/smart-iq3s-0211-kvres.json` is kept from the earlier ISTA IQ3_S setup.
- `llama-swap/smart-entry.yaml`: the `smart` model entry.
- `bin/strata-launch-0211` and `bin/strata-p100-os-tune.sh`: launcher and Linux/PCIe/sysctl tuning helper.
- `notes/`: `Swift-1.5-G8-REPORT.md` (quality & speed vs Smart IQ3_S), `Swift-1.5-DFlash2-AB.md` (drafter A/B sweep), plus earlier `Strata-P100-speedups.md` and `Strata-smart-Q4-notes.md`.

## `looped-qwen38-iq3s/` - Looped-Qwen3.8-Flash-Next (`T=2`) IQ3_S on Strata 0.2.11

Adds [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (268 MB recurrent-depth adapter running 2 passes over core layers `[16, 32)` + coda LoRAs on `[32, 40)`) to `smart-ista` with custom Tesla P100 (`sm_60`) loop-adapter kernels and zero quality loss vs the FP32 looped reference. Completely opt-in behind `--loop-adapter` so stock `smart` is unaffected.

- **`README.md`**: step-by-step instructions to download the adapter, patch Strata 0.2.11, build for `sm_60`, configure standalone or `llama-swap`, and verify parity.
- **`strata-0.2.11-p100-looped-full.patch`**: complete `-p1` patch against pristine Strata 0.2.11 (all P100 kernels + loop adapter).
- **`looped-adapter-sm60.patch`**: incremental `-p1` patch on top of `smart-iq3s/strata-0.2.11-p100.patch` (includes `src/kernels/cuda/loop_adapter_sm60.cuh`, `src/kernels/cuda/loop_adapter.cu`, `include/strata/kernels/loop_adapter.hpp`, `STRATA_LOOP_PROFILE_WEIGHT`, plus the Dec 1 `dp4a.hpp` XMAD / `qsa_select.cu` HFMA2 `STRATA_SELECT_SIMT=3` / `iq_gu_sm60.cuh` updates).
- **`src/`**: standalone copies of `loop_adapter.hpp`, `loop_adapter.cu`, and `loop_adapter_sm60.cuh` (11.2× faster CrossPassMixer on P100, prescaled FP16 2D adapter weights saving 123 MiB VRAM, fused multi-target LoRAs, cached unit `m_prev`, `cublasGemmEx` prefill).
- **`run/ista-iq3s-looped.json`** & **`llama-swap/smart-ista-entry.yaml`**: served `smart-ista` config (`STRATA_LOOP_SM60=1`, `STRATA_LOOP_FP16=1`, `STRATA_LOOP_PROFILE_WEIGHT=1.8`, `--vram-reserve-mib 448` → `4,607` VRAM expert cache slots).
- **`tools/`**: `loop_adapter_sm60_check.cu` (P100 microbenchmark & parity), `loop_bench.py`, and `compare_runs.py`.
- **`REPORT.md`**: full P100 kernel design notes, `quant_quality.py` prefill/decode KL & PPL parity proof (`100.00%` prefill top-1 `KL 0.00267`; `97.08%` decode top-1 `KL 0.00717`, `PPL 4.071` vs ref `4.080`), 6-case floor speedups (`30.9 → 33.2` floor, `36.2 → 40.8` median, `38.3 → 41.6` avg tok/s), and ablations.

Paths in the configs are this machine's (`/home/test/...`, `/mnt/models/...`); change them for yours.

## License & Attribution

This repository is licensed under the **[MIT License](LICENSE)** (matching upstream [Niko1221/Strata](https://github.com/Niko1221/Strata)). Anyone is free to use, modify, and integrate these kernels, patches, and configs into their own projects — please retain the MIT copyright/permission notice and credit this repository (`zzzprojectpage/P100-Strata-Special-Kernels`).
