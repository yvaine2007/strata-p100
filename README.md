# Strata on one Tesla P100 (16 GB) + 32 GB RAM: Docker image, kernels and patches

## 这个仓库是干什么的

**构建一个能在 Tesla P100(sm_60)上直接跑的 Strata Docker 镜像。** 上游官方 Strata 项目([Niko1221/Strata](https://github.com/Niko1221/Strata))的 Docker 镜像对 P100 支持得不够好,本仓库就是补这块的。

上游 Docker 走「预编译引擎组件包」路线——`tools/docker/Dockerfile` 开头写明 **nothing is compiled on the user's side**,镜像里装的是上游预先编好的引擎包,用户侧不编译任何 CUDA 代码。这对 P100 是两层缺口:

| | 上游 Strata Docker | 本仓库 |
|---|---|---|
| 默认镜像 | `ghcr.io/niko1221/strata:0.2.20-cuda13`,`archs` = `75;86;89;120`,**不含 sm_60** | `nvidia/cuda:12.9.1` + `CMAKE_CUDA_ARCHITECTURES=60` |
| cuda12 镜像 | `archs` 含 60,P100 **能跑**,但里面只有上游原生 kernel | 五个**打了 P100 补丁**的引擎树现场编译 |
| P100 专用优化 | 缺——sm_60 HFMA2 / PRMT / XMAD kernel、Q8_P GEMV、FP16 trunk 存储等都没有 | 全部编进镜像 |
| 想用上 sm_60 得做什么 | 改 `Dockerfile.src` 的 `CUDA_IMAGE` + `CUDA_ARCHITECTURES` 从零编一遍 | 拉镜像 + 挂载模型数据 |

一句话:**上游的 cuda12 镜像让 P100「能跑」,本仓库让 P100「跑得好」。**

镜像由 GitHub Actions 自动构建并推到 `ghcr.io/yvaine2007/strata-p100:latest`;配好 secrets 后还会自动同步一份到阿里云 ACR(国内拉取快,地址形如 `registry.<region>.aliyuncs.com/<namespace>/strata-p100`)。

构建步骤、镜像内布局、路径改写、32 GB 内存宿主机的可行性等细节见 **[docker/README-Docker.md](docker/README-Docker.md)**。

### 上游镜像完全没有的 nemochonk 系列

上面那张表说的是 kernel 层面的差距,还有一层在**模型系列**:本镜像支持 **NemoChonk** 系列,上游 Docker 镜像**完全不支持**——不是支持得不好,是上游源码里根本没有这个词。`git grep -i nemochonk -- engine/qwen4` 把 `third_party/` 也算上,**0 命中**;上游自己的模型家族注册表 `terminal/setup.py` 的 `FAMILIES` 只有 qwen / swift / coder / unsloth / gyro / nvfp4,其中那个 `"gyro"` 是 **Qwen3.8-Flash-Next (Gyro)** 的量化档,与 NemoChonk 无关。

镜像为此编了**三套** nemochonk 引擎(三处都带 `-DCMAKE_CUDA_ARCHITECTURES=60`),对应 llama-swap 里的 4 个条目:

| llama-swap 条目 | 引擎树 | 构建 target | 模型 |
|---|---|---|---|
| `nemochonk-q4` / `nemochonk-q8` | `engine/nemochonk`(RubenTorney Strata fork) | `strata-nemochonk` | NemoChonk Nano 95B UD-Q4_K_XL / UD-Q8_K_XL |
| `nemochonk-ncx` | `engine/nemochonk-0.2.42` | `ncx` | Compact.strata v3.1 pack(cleanroom IQ2/IQ3 codec) |
| `nemochonk-gyro-s` | `engine/nemochonk-gyro1`(agentionai/Strata v0.2.40-gyro1) | `ncx` | Gyro-S trellis GGUF(TQ2_T / TQK6 / TQK7 / TQP5..7) |

`engine/nemochonk-gyro1` 是 **trellis 量化 Gyro GGUF 的唯一运行时**,`nemochonk-0.2.42` 那套没有这些 codec,三个引擎名的区别见下文「引擎辨析」一节。Gyro-S 的 21.6 GiB 包在 P100 上实测加载 ~75 s、decode ~12 tok/s,详见 `nemochonk-gyro-s` 一节。**Gyro-M 的 trellis 包还没接进镜像**:引擎已经就位,补一个 run JSON 加一条 llama-swap 条目即可。

## 我的测试环境(Docker 镜像,实测参考)

- **GPU:** Tesla P100 16 GB(sm_60,无 dp4a / tensor core)
- **CPU / 内存:** i5-13500H(12 核 / 16 线程,AVX2,无 AVX512)+ 32 GB DDR4
- **注意**:两个 `nemochonk-95b-*` 条目(Q4_K_XL 与 Q8_K_XL,GGUF + fork 引擎)**均需 64 GB+ 主机内存**,32 GB 机器加载时会被 OOM kill(SIGKILL,2026-12-24 实测);32 GB 请选 Qwen4 系列或 `nemochonk-ncx`(下节:`.strata` v3.1 + ncx 引擎,32 GB 实测可跑)。
- **软件:** Ubuntu 宿主机 + Docker / nvidia-container-toolkit;镜像内 CUDA 12.9 / Ubuntu 24.04
- **服务:** `ghcr.io/yvaine2007/strata-p100` 镜像,llama-swap 单模型热切换(用法见 `docker/README-Docker.md`)

## 已支持运行的模型(P100 sm_60 + 32 GB DDR4-2400 + i5-13500H)

以下模型都在本仓库构建的镜像上、于上述硬件环境中跑通。**体积单位**:Qwen4 一组是 GiB,NemoChonk 与 Signal-2 两组是十进制 GB。

### 1. Qwen4-35B-A3B(agentionai 系列)

| 文件 | 大小 | 说明 |
| --- | --- | --- |
| `Qwen4-35B-A3B-Gyro-L-noPLE.gguf` | 15.73 GiB | Gyro-L 权重;需配合 n-gram 表加载 |
| `Qwen4-35B-A3B-Gyro-M-noPLE.gguf` | 11.36 GiB | Gyro-M 权重,体积更小;需配合相同的 n-gram 表加载 |
| `Qwen4-35B-A3B-Gyro-L-fast-noPLE.gguf` | 15.01 GiB | Gyro-L 权重,解码更快的版本;使用相同的 n-gram 表 |
| `Qwen4-35B-A3B-Gyro-M-fast-noPLE.gguf` | 10.64 GiB | Gyro-M 权重,解码更快的版本;使用相同的 n-gram 表 |
| `Qwen4-35B-A3B-Q8_0-PLE.gguf` | 20.27 GiB | n-gram(PLE)表 |
| `Qwen4-35B-A3B-AP-Q4_K_XL.gguf` | 41.78 GiB | AP 权重 + 内嵌 n-gram 表(21.51 + 20.27 GiB),单文件完整,无需另配表 |
| `Qwen4-35B-A3B-AP-Q4_K_XL-noPLE.gguf` | 21.51 GiB | AP 权重,不含表;需配合表加载 |
| `Qwen4-35B-A3B-AP-Q4_K_XL-fast-noPLE.gguf` | 21.09 GiB | AP 权重,解码更快、体积略小;需配合 n-gram 表加载 |
| `Qwen4-35B-A3B-AP-Q3_K_XL-fast-noPLE.gguf` | 17.97 GiB | AP 权重,最小的文件、解码快;需配合 n-gram 表加载 |

以上均支持**看图**与 **MTP/Dflash2**。

### 2. NemoChonk-Nano-95B-A7B-Preview-Gyro

| 文件 | 大小 | 说明 |
| --- | --- | --- |
| `NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf` | 27.4 GB | Gyro-M 权重,最接近原始模型 |
| `NemoChonk-Nano-95B-A7B-Gyro-S.gguf` | 23.2 GB | Gyro-S 权重,体积更小,适合显存紧张的场景 |

以上均支持**看图**。

### 3. Signal-2-Flash-Next-Gyro

| 档位 | 文件 | 大小 |
| --- | --- | --- |
| Signal 2 Gyro-S | `Signal-2-Flash-Next-Gyro-S-TQ1_0-noPLE.gguf` | 30.7 GB |
| Signal 2 Gyro-M | `Signal-2-Flash-Next-Gyro-M-TQ2_0-noPLE.gguf` | 37.6 GB |

以上均支持**看图**与 **MTP/Dflash2**。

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

> 上游原作者的完整环境配置、九条目实测速度与 llama-swap 配置收录于其仓库,供配置时对照参考:
>
> **<https://github.com/zzzprojectpage/P100-Strata-Special-Kernels>**
>
> Strata 引擎归功于 [Niko1221/Strata](https://github.com/Niko1221/Strata)(引擎与 Qwen4 `q4_lite` 支持),NemoChonk 支持归功于 [RubenTorney/Strata](https://github.com/RubenTorney/Strata)。上游数据测自一台 125 GiB 内存的机器,32 GB 宿主机上大部分条目跑不动——可行性对照见 `docker/README-Docker.md` 的「32 GB 内存宿主机的可行性」。

## License & Attribution

This repository is licensed under the **[MIT License](LICENSE)** (matching upstream [Niko1221/Strata](https://github.com/Niko1221/Strata)). Anyone is free to use, modify, and integrate these kernels, patches, and configs into their own projects — please retain the MIT copyright/permission notice and credit this repository (`zzzprojectpage/P100-Strata-Special-Kernels`).
