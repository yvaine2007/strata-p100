# P100 Strata Docker 镜像说明

Tesla P100(sm_60)专用:把仓库里 5 个引擎构建(strata-nemochonk、ncx、qwen4、qwen38-0.2.11、qwen4-nariq)全部编译成 CUDA 12.9 / sm_60 二进制,
用 llama-swap 在 8080 端口做单模型热切换(16 GB 显存一次只装一个模型);实测数据与
所用模型 JSON 配置记录在根目录 README 的「我的实测」。

## 架构

| 组件 | 说明 |
|---|---|
| 构建阶段 | `nvidia/cuda:12.9.1-devel-ubuntu24.04`,编译 5 个引擎(含 ncx:`.strata` v3.1 pack 运行时)+ 2 份 `strata-vision`(CPU,qwen4 / nemochonk 树各一)+ 共享 venv + llama-swap v286 |
| 运行阶段 | `nvidia/cuda:12.9.1-runtime-ubuntu24.04` + python3,运行 llama-swap |
| 引擎 | `nemochonk`(strata-nemochonk fork + **ncx**/build-ncx-sm60)、`qwen4`(build-q4lite-sm60)、`qwen38-0.2.11`(build-sm60)、`qwen4-nariq`(build-nariq-sm60) |
| 为什么是 CUDA 12.x | CUDA 13 移除了 Pascal(sm_60)支持;P100 驱动最高支持到 R580 分支 |
| 可移植性 | Strata 系引擎用 `STRATA_PORTABLE=ON`(AVX2 基线),在 i5-13500H 这类无 AVX512 的机器上也能跑;也方便在任意 CI runner 上构建 |

镜像内布局(与仓库路径的对应关系由 `docker/path-rules/*.sed` 在启动时改写):

```
/opt/strata/src/engine/<name>/   引擎源码 + build-*/ 产物(二进制在 build-*/ 下)
/opt/strata/.venv/               共享 Python venv(Terminal 依赖)
/opt/strata/config/<bundle>/run/ 各 bundle 的 run JSON(宿主路径,启动时改写)
/opt/strata/docker/              entrypoint / launch-engine / 路径规则 / llama-swap 配置
/opt/strata/bin/llama-swap       llama-swap 二进制
```

**模型权重不在镜像里**:把数据目录挂载到 `/mnt/models/strata-data`(run JSON 的默认约定)。

## 前置条件

1. NVIDIA 驱动:P100 最高支持 580.x 分支(535/550/570 亦可),`nvidia-smi` 正常;
2. [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html):
   `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`;
3. Docker ≥ 20.10(带 buildx)+ compose v2;
4. 内存:跑 `qwen4-nariq` 需 ≥ 48 GB 可用(加载时锁定约 40 GB engram);32 GB 宿主机见下文「32 GB 内存宿主机的可行性」;阈值可用 `STRATA_LAUNCH_MIN_AVAIL_GB` 调整;
5. 磁盘:镜像约 5-6 GB;每套模型数据约 15-70 GB(见各 bundle README)。

## 快速开始

### 1. 构建或拉取镜像

本地构建(首次约 2-4 小时,5 个 CUDA 引擎串行编译):

```powershell
docker build -t strata-p100 .
```

或推送到 GitHub 后由 Actions 自动构建(见下文「GitHub Actions」),然后:

```bash
# <owner> = GitHub 用户名(本仓库为 yvaine2007);分享固定版本时用 :v1.0.0 代替 :latest
docker pull ghcr.io/<owner>/strata-p100:latest
# 下面的 docker run 与 docker compose 都用这个本地标签:
docker tag ghcr.io/<owner>/strata-p100:latest strata-p100:local
```

> 若 pull 返回 denied/unauthorized:执行 `docker login ghcr.io`(用户名 + 带
> `read:packages` 权限的 Personal Access Token),或在仓库 Packages 页面把该
> package 的可见性改为 Public。

> 国内从 GHCR 拉取很慢?仓库自带 `.github/workflows/sync-aliyun.yml`:在 GitHub
> 配好阿里云 ACR 的四个 secrets 后,每次 main 分支构建成功会自动把 `:latest` 同步
> 到你的阿里云仓库(国内拉取快);版本标签用手动触发同步。详见该文件头部说明。

### 2. 准备模型数据

按各 bundle 的 README 从 HuggingFace 下载权重,放进数据目录,例如:

```
<mnt>/strata-data/
├── qwen4-35b-nariq/          # nariq:GGUF + engram + MTP + packs + tokenizer + mmproj
├── qwen4-35b-q4kxl/          # qwen4 35b a3b patches
├── qwen4-35b-q6_k/           # qwen4-q6k bundle
├── qwen38-data/              # smart-iq3s / ista-looped:expert-profile.bin(必需,见下)
├── packs/                    # smart-iq3s/looped 的 tokenizer 等(run JSON 直接引用挂载根)
├── models/                   # smart-iq3s/looped 的 GGUF 分片
├── swift-g8/                 # smart-iq3s 原始布局(如 README 另有说明)
└── nemochonk-nano-95b/       # nemochonk(看图需 mmproj-F16.gguf,见 FAQ 4)
```

⚠️ **smart-iq3s / ista-looped 需要 `expert-profile.bin`**:run JSON 原来引用宿主
`/home/test/Strata/data/expert-profile.bin`,该文件是 IQ3_S 模型专属的,不在仓库里。
请把它放到 `<数据挂载>/qwen38-data/expert-profile.bin`(路径规则已把
`/home/test/Strata/data` 映射到那里;`draft_vocab_en.bin` 则自动映射到引擎树内自带的
`src/split/data/draft_vocab_en.bin`,无需准备)。

目录名若与 run JSON 里的不一致,改 `docker/path-rules/*.sed` 即可(可挂载覆盖,无需重新构建镜像)。

### 3. 运行

```bash
docker run -d --name strata-p100 --gpus all \
  -p 8080:8080 \
  -v /path/to/strata-data:/mnt/models/strata-data \
  -e STRATA_KEY=*** \
  strata-p100:local
```

或用 compose(先编辑 `docker/docker-compose.yml` 里的数据目录路径):

```bash
STRATA_KEY=*** docker compose -f docker/docker-compose.yml up -d
```

### 4. 使用

- 浏览器打开 `http://localhost:8080`(Strata 聊天前端);
- OpenAI 兼容 API:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $STRATA_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen4-nariq", "messages": [{"role": "user", "content": "你好"}]}'
```

- 切换模型:请求里换 `model` 名即可,llama-swap 自动卸载/加载(首次加载数分钟,`healthCheckTimeout: 900`)。

## 可用模型(llama-swap entries)

| model key | 引擎 | 说明 | 数据/文档 |
|---|---|---|---|
| `qwen4-nariq` | qwen4-nariq | NariQ 2.50 no-ple GGUF + BF16 engram(41 GB)+ MTP + dense IQ4_NL + mmproj,262K 上下文 | `qwen4-35b-a3b-nariq/README.md` |
| `qwen4-q4kxl` | qwen4 | Qwen4-35B-A3B QUASAR-QAT UD-Q4_K_XL | `qwen4 35b a3b patches/README.md` |
| `qwen4-q6kxl` | qwen4 | 同上 UD-Q6_K_XL | 同上 |
| `qwen4-q8` | qwen4 | 同上 Q8_0 | 同上 |
| `qwen4-q6-k` | qwen4 | Q6_K pack(qwen4-q6k bundle) | `qwen4-q6k-and-qwen38-nvfp4/README.md` |
| `smart-iq3s` | qwen38-0.2.11 | Swift 1.5 IQ3_S,int8 KV-resident 32768 | `smart-iq3s/README.md` |
| `ista-looped` | qwen38-0.2.11 | ISTA IQ3_S looped | `looped-qwen38-iq3s/README.md` |
| `nemochonk-q4` | nemochonk | NemoChonk Nano 95B UD-Q4_K_XL,256K 弹性上下文(图像输入见 FAQ 4) | `nemochonk-95b-ud-q4-k-xl/README.md` |
| `nemochonk-q8` | nemochonk | 同上 UD-Q8_K_XL(图像输入见 FAQ 4) | `nemochonk-95b-ud-q8-k-xl/README.md` |
| `nemochonk-ncx` | nemochonk(ncx) | NemoChonk Nano 95B A7B Preview,`.strata` v3.1 `Compact.strata`(38.2 GB),**32 GB 宿主机实测可用**;run JSON 在数据卷,看图加 `--vision`(见根 README「我的实测」) | 根 README「我的实测」 |

未纳入默认配置的:`qwen38-nvfp4-gptq`(需要 qwen4 引擎的 `build-flashnext-sm60` 变体构建,
flags 与 q4-lite 不同;如需要请在 Dockerfile 里追加该构建并在 `docker/llama-swap-config.yaml` 加条目)。

## 32 GB 内存宿主机的可行性

以 i5-13500H(12 核/16 线程,AVX2 ✓,`STRATA_PORTABLE` 构建可运行)+ 32 GB DDR4 + P100 16 GB 为例:

**关键开关 `STRATA_PLE_IO`**(compose 默认 `direct`):run JSON 默认 `--ple-io ram`,把 n-gram/engram
表锁进 RAM(qwen4 共享 Q8_0 engram = 21.76 GB;IQ3_S 的 PLE 同理)。引擎解析器只认
`direct|mmap|ram`(bundle README 里写的 "--ple-io ssd" 即 `direct`,见 generate.cpp 的参数校验)。
`direct` = 无缓冲 SSD 读(引擎默认行为,表从不进 RAM,自带 ~90 MB 行缓存 + 256 并发读);
`mmap` = 页缓存承载。内存 64+ GB 的机器可在 `.env` 里设 `STRATA_PLE_IO=ram` 让表常驻 RAM(更快,但占内存)。

| 条目 | 32 GB + direct | 说明(bundle README 标称需求) |
|---|---|---|
| `qwen4-q4kxl` | ✅ 可用(偏紧) | 标称 64+ GiB(~55 GiB 用量,含 21.76 GB engram 锁);direct 释放锁后接近 32 GB 上限,对话缓存由引擎按空闲 RAM 自动缩小/关闭 |
| `qwen4-q6kxl` / `qwen4-q6-k` | ⚠️ 紧张 | 标称 80–96 GiB(~63 GiB 用量) |
| `qwen4-q8` | ❌ | 标称 96–128 GiB(~71–89 GiB 用量) |
| `smart-iq3s` / `ista-looped` | ❌ | direct 只解除 PLE 锁;专家本体按设计驻留 RAM(同模型 Q4 版 77 GB 专家,仓库仅在 125 GiB 内存机器上实测) |
| `qwen4-nariq` | ❌ | BF16 engram 41 GB 常驻;仓库自身条目要求 `STRATA_LAUNCH_MIN_AVAIL_GB=80` |
| `nemochonk-q4` / `nemochonk-q8` | ❌ | 95B 专家驻留 RAM,q8 README 明确 64+ GiB(46+ GiB pinned) |
| `nemochonk-ncx` | ✅ 实测可用 | `.strata` v3.1 Compact pack + ncx 引擎:experts 走 ncx 自己的 RAM 分层(pinned + pageable 溢出),~100 s 加载、32–34 tok/s;看图在 run JSON `args` 加 `--vision`(CPU 编码器,RAM keep 自动 2→5 GiB) |

`direct` 的代价:新 prompt 的 PLE 行走 SSD(引擎自己的数据:RAM 常驻时 4K prompt 快 ~18%);
已缓存的对话不受影响。进一步省内存的另一条官方建议:把 `--ple-gguf` 指向更小的 engram 文件。

这些条目仍保留在配置里(镜像是通用的);32 GB 机器上请求它们会加载失败/被 OOM 杀。
只想跑 qwen4 系列的话,可把 `docker/llama-swap-config.yaml` 里其余条目删掉(或挂载覆盖该文件)。
内存门槛环境变量:`STRATA_LAUNCH_MIN_AVAIL_GB`(compose 默认 20,适配 32 GB 宿主机)。

## 路径改写机制

run JSON 里写的是宿主路径,容器启动时 `docker/launch-engine.sh` 用
`docker/path-rules/<engine>.sed` 改写:

- `/mnt/models/strata/Strata-*` → `/opt/strata/src/engine/*`(引擎树)
- `/home/test/Strata*`、`/path/to/*` → 对应容器路径(不同 bundle 的历史约定)
- `lib_dirs` 里的 `/home/test/cuda-12.9`、`/path/to/cuda-12.9` → `/usr/local/cuda-12.9`
  (运行镜像自带的 CUDA 运行时库目录)
- `/mnt/models/strata/run` → `/var/log/strata`(日志)
- `/mnt/models/strata-data/**` → **保持不动**(你的挂载点)

数据目录结构与默认规则不符时,编辑对应 `.sed` 并挂载覆盖:

```bash
-v ./my-path-rules:/opt/strata/docker/path-rules
```

## GitHub Actions(`.github/workflows/`)

- `build-image.yml`(主镜像):触发为 push 到 `main`/`master` 且改动涉及 `engine/**`、`docker/**`、run JSON、Dockerfile;也可手动 `workflow_dispatch`(只构建不推送,用于验证);产物 `ghcr.io/<owner>/strata-p100:latest`(GHCR 要求 owner 小写,workflow 已自动处理);
- `release.yml`(版本标签):push 一个 `v*` 标签即构建该标签的提交并推送同名镜像标签,如 `git tag v1.0.0 && git push origin v1.0.0` → `ghcr.io/<owner>/strata-p100:v1.0.0`;分享时给别人版本标签地址(不可变),`:latest` 始终指向 main 最新构建;
- 首次构建约 2-4 小时(4 核 runner);之后只要 `engine/` 不变,GHA 层缓存命中,几分钟完成(两个 workflow 共享缓存,main 构建完成后马上打标签也很快);
- 同分支新 push 会取消仍在跑的旧构建(`cancel-in-progress`)。

## 常见问题

1. **容器内 `nvidia-smi` 失败** → 安装 nvidia-container-toolkit 并配置 docker runtime;
2. **卸载模型后显存仍显示占用(如 146 MiB)** → P100/驱动正常现象;启动等待阈值为 1500 MiB(`STRATA_GPU_FREE_MIB`);
3. **引擎因内存不足启动失败** → 提高 `STRATA_LAUNCH_MIN_AVAIL_GB` 或加长等待(`STRATA_RAM_WAIT_MAX_S`);nariq 需要约 40 GB 空闲;
4. **nemochonk 看图** → 镜像已编译 nemochonk 树自带的 CPU 视觉编码器(`strata-vision`,AVX2;路径规则把 run JSON 里的 `strata-vision-pixtral` 自动改写到镜像内);另需下载 `mmproj-F16.gguf`(3.3 GB,[HF 仓库](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)根目录)放到 `<数据>/nemochonk-nano-95b/mmproj-F16.gguf`(run JSON 已写死该路径);qwen4/nariq/smart/looped 的 `strata-vision` 同样已编译;`nemochonk-ncx` 条目看图**不走 mmproj**:run JSON `args` 加 `--vision <数据卷>/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Vision.strata`(ncx 自带 CPU 编码器;勿加顶层 `"vision"` 段),详见根 README「我的实测」;
5. **第一次请求很慢** → 模型加载中(健康检查超时 900 s),`sendLoadingState: true` 会让前端显示加载状态;
6. **开机预加载某个模型** → 编辑 `docker/llama-swap-config.yaml` 的 `hooks.on_startup.preload`(可挂载覆盖)。

## 定制构建

```bash
# 换 CUDA / llama-swap 版本
docker build --build-arg CUDA_VERSION=12.9.0 --build-arg LLAMA_SWAP_VERSION=286 -t strata-p100 .

# 只编译部分引擎:在 Dockerfile 里注释掉对应的 RUN 块,
# 并删除 docker/llama-swap-config.yaml 里对应条目。

# 在目标机上构建、想用全部本机指令集:把 STRATA_PORTABLE=ON 改为 OFF
# (与仓库参考构建一致;默认 ON 是为了 CI 可移植性)。
```
