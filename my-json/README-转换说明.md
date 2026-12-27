# my-json 转换说明 — 14 个主机 run JSON → P100 容器

把旧主机(Strata 0.2.x 部署,数据在 `/data/Strata-data/`)的 14 个 run JSON,
转换成 **strata-p100 容器**可直接加载的 run JSON,并接入 llama-swap。

- 原件:`my-json/Qwen3.8-Flash-Next/`(9 个)、`my-json/Qwen4-35B-A3B/`(5 个)
- 转换产物:`my-json/docker/<key>.json`(14 个)
- 转换脚本:`my-json/convert.py`(可重跑)
- 验证脚本:`my-json/simulate.py` — 在本地复刻 server 的 `engine_args` 序列
  (`user_args.merge` → `drafting.apply`),**14/14 通过**(结果存
  `my-json/_sim_q38.txt`、`my-json/_sim_q4.txt`)
- 部署位置:**数据卷** `/mnt/models/strata-data/run/<key>/<key>.json`
  (不进镜像,升级镜像不丢;llama-swap 配置已指向这些路径)

---

## 1. 14 个条目对照表

| key | 引擎 | drafter | --spec | ctx | kv-resident | 原件(my-json/ 下) |
|---|---|---|---|---|---|---|
| `gyro-m-64k-mtp` | q38 | MTP | 4 | 65536 | 4096 | `Qwen3.8-Flash-Next/strata-gyro-gyro-m.json.v0.2.13_en0.1.59.200261112-64K-mtp-abliterated.json` |
| `gyro-s-100k-dflash2-w4` | q38 | DFlash2 | 4 | 102400 | 28672 | `Qwen3.8-Flash-Next/…20261127-100K-dflash2.json` |
| `gyro-s-100k-mtp` | q38 | MTP | 4 | 102400 | 28672 | `Qwen3.8-Flash-Next/…20261127-100K-mtp-kv_28672.json` |
| `gyro-s-100k-dflash2-w6-62` | q38 | DFlash2 | 6 | 102400 | 28672 | `Qwen3.8-Flash-Next/…0.1.62-20261130-100K-dflash2.json` |
| `gyro-s-100k-dflash2-w6-69` | q38 | DFlash2 | 6 | 102400 | 28672 | `Qwen3.8-Flash-Next/…0.1.69.20261126-100K-dflash2.json` |
| `signal2-gyro-m-100k-mtp` | q38 | MTP | 4 | 102400 | 28672 | `Qwen3.8-Flash-Next/strata-signal2-gyro-m…-100K-mtp-kv-28672.json` |
| `signal2-gyro-s-100k-mtp-28672` | q38 | MTP | 4 | 102400 | 28672 | `Qwen3.8-Flash-Next/strata-signal2-gyro-s…200261112-…-28672.json` |
| `signal2-gyro-s-100k-mtp-16384` | q38 | MTP | 4 | 102400 | 16384 | `Qwen3.8-Flash-Next/strata-signal2-gyro-s…20261201-…-16384.json` |
| `signal2-gyro-s-100k-mtp-8912` | q38 | MTP | 4 | 102400 | **8192** | `Qwen3.8-Flash-Next/strata-signal2-gyro-s…20261201-…-8912.json` |
| `qwen4-ap-q4kxl-dflash2` | q4 | DFlash2 | 6 | 131072 | 16384 | `Qwen4-35B-A3B/strata-Agentionai-Qwen4-35B-A3B-AP-Q4_K_XL-fast-dflash2.json` |
| `qwen4-gyro-l-dflash2` | q4 | DFlash2 | 4 | 131072 | 16384 | `Qwen4-35B-A3B/strata-Agentionai-Qwen4-35B-A3B-Gyro-L-dflash2.json` |
| `qwen4-gyro-l-mtp` | q4 | MTP | 3 | 131072 | 16384 | `Qwen4-35B-A3B/strata-Agentionai-Qwen4-35B-A3B-Gyro-L-mtp.json` |
| `qwen4-gyro-m-dflash2` | q4 | DFlash2 | 6 | 131072 | 16384 | `Qwen4-35B-A3B/strata-Agentionai-Qwen4-35B-A3B-Gyro-M-dflash2.json` |
| `qwen4-gyro-m-mtp` | q4 | MTP | 3 | 131072 | 16384 | `Qwen4-35B-A3B/strata-Agentionai-Qwen4-35B-A3B-Gyro-M-mtp.json` |

llama-swap 条目见 `docker/llama-swap-config.yaml`(14 个新 key,`ttl: 0`,
`capabilities.context` 与各自 `--max-context` 一致)。

---

## 2. 转换规则(convert.py 做了什么)

全部规则都对照仓库代码核实过(qwen38/qwen4 两套 `serve/server.py` +
`strata_control/drafting.py`):

1. **路径重映射**(递归替换所有字符串值):
   - `/data/Strata-data/` → `/mnt/models/strata-data/`
   - `/opt/strata/terminal/data/expert-profile.bin` →
     `/mnt/models/strata-data/qwen38-data/expert-profile.bin`
   - 各种 `vision.exe`(`/opt/strata/components/engine/0.1.x-…/strata-vision`、
     `/opt/strata/components/shapes/q4_lite/…`)→
     `/opt/strata/src/engine/qwen4/build-vision/bin/strata-vision`
   - `exe`/`cwd`:q38 → `/opt/strata/src/engine/qwen38-0.2.11/build-sm60/strata`
     + cwd `…/qwen38-0.2.11`;q4 → `…/qwen4/build-q4lite-sm60/strata` + cwd `…/qwen4`
   - `log` → 一律 `/var/log/strata/<key>.log`(Dockerfile 预建该目录)
2. **arch**:q4 的 `qwen4exp_q4_lite` → `qwen4exp`(`drafting.py` 的
   `TARGET_ARCH`);q38 不设 arch。
3. **删 `args_written`**(两个 server 都不读它)。
4. **DFlash2 文件**:补 `drafting: "dflash2"` + 顶层
   `"dflash2": {"pack": <—-draft-model 值>, "family": …, "tap": …(仅 q4)}`
   + `"user_args": ["--spec", W, "--draft-conf", C, ("--mtp-draft-vocab", …)(仅 q38)]`。
   原因:`drafting.apply` 会先把 args 里的 `--spec`/`--draft-conf` 剥掉再追加
   生成值,**只有放在 `user_args` 里的才能精确保留**(merge 在 apply 之前)。
   q38 的 `--mtp-draft-vocab` 也走 user_args(指向 `mtp/rt/draft_vocab.bin`)。
5. **MTP 文件**:补 `drafting: "mtp"`(l/n 原件已有);args 原样重映射
   (apply 的 mtp 分支只剥 `--draft*` 标志,`--mtp`/`--mtp-q4`/`--mtp-hnorm`/
   `--mtp-draft-vocab`/`--spec`/`--spec-min-p` 全部保留)。
6. **补缺失字段**(缺则加,用户自有字段一律保留):`host: "0.0.0.0"`、
   `reasoning_close_retry`、`tool_call_recovery`、`fit_max_tokens`
   (q4 另加 `cuda: 12`)。
7. **env 注入**:q38 用 9 键(取自 `smart-iq3s/run/smart-iq3s-0211-kvres.json`),
   q4 用 32 键(取自 `qwen4 35b a3b patches/run/qwen4-35b-q4kxl.p100-verified.json`)。

> 转换后 `--draft-rule`/`--spec-min-p` 等被 apply 剥掉的标志与引擎默认值等价,
> 不影响行为(见 `_sim_*.txt` 的最终 args)。

---

## 3. 数据迁移清单(必须放对位置,否则静默降级)

容器内数据根 = `/mnt/models/strata-data/`(NAS 卷,compose 已挂载)。
**主机路径 → 容器路径**,按用途分组:

### A. Qwen3.8 模型文件(q38 组 9 个 key)

| 主机 `/data/Strata-data/…` | 容器 `/mnt/models/strata-data/…` | 用途 |
|---|---|---|
| `models/gyro-Gyro-M/Qwen3.8-Flash-Next-Gyro-M-abliterated-TQ2_0.gguf` | 同名 | `gyro-m-64k-mtp` 的 `--native`/`--ple-gguf` |
| `models/gyro-Gyro-S/Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf` | 同名 | b–e 的 `--native`/`--ple-gguf` |
| `models/Signal-2/Signal-2-Flash-Next-Gyro-M-TQ2_0.gguf` | 同名 | `signal2-gyro-m-100k-mtp` |
| `models/Signal-2/Signal-2-Flash-Next-Gyro-S-TQ1_0.gguf` | 同名 | g–i |
| `models/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf` | 同名 | 全部 9 个 q38 key 的 vision `mmproj` |

### B. Qwen4 模型文件(q4 组 5 个 key)

| 主机 | 容器 | 用途 |
|---|---|---|
| `models/Qwen4-35B-A3B-AP-Q4_K_XL-fast/trunk40.gguf` | 同名 | j 的 `--native`/`--native-dense-gguf` |
| `models/Qwen4-35B-A3B-AP-Q4_K_XL-fast/pack/`(含 `tokenizer/`) | 同名 | j 的 `--pack`/`--tokenizer` |
| `models/Qwen4-35B-A3B-Gyro-L/Qwen4-35B-A3B-gyro-L-trunk40.gguf` | 同名 | k/l 的 `--native` |
| `models/Qwen4-35B-A3B-Gyro-L/gyro-L-pack/`(含 `tokenizer/`) | 同名 | k/l 的 `--pack`/`--tokenizer` |
| `models/Qwen4-35B-A3B-Gyro-M/Qwen4-35B-A3B-gyro-m-trunk40.gguf` | 同名 | m/n |
| `models/Qwen4-35B-A3B-Gyro-M/gyro-m-pack/`(含 `tokenizer/`) | 同名 | m/n |
| `models/qwen4-35b-a3b-ud-iq4_xs/Qwen4-35B-A3B-engram-IQ4_NL.gguf` | 同名 | 全部 q4 key 的 `--ple-gguf` |
| `models/qwen4-35b-a3b-ud-iq4_xs/prepared/UD-IQ4_XS/expert-profile-40x256.bin` | 同名 | 全部 q4 key 的 `--expert-profile` |
| `models/qwen4-35b-a3b-ud-iq4_xs/mmproj-Qwen4-35B-A3B-Q8_0.gguf` | 同名 | 全部 q4 key 的 vision `mmproj` |

### C. packs(q38 组)

| 主机 | 容器 | 用途 |
|---|---|---|
| `packs/gyro-gyro-m/`(含 `tokenizer/`) | 同名 | `gyro-m-64k-mtp` 的 `--pack` |
| `packs/gyro-gyro-s/`(含 `tokenizer/`) | 同名 | b–e 的 `--pack` |
| `packs/signal2_gyro_m/`(含 `tokenizer/`) | 同名 | `signal2-gyro-m-100k-mtp` |
| `packs/signal2_gyro_s/`(含 `tokenizer/`) | 同名 | g–i 的 `--pack` |

### D. drafter 文件(**缺了会静默降级,重点核对**)

| 主机 | 容器 | 谁需要 |
|---|---|---|
| `mtp/rt/experts.bin` | `mtp/rt/experts.bin` | 全部 6 个 q38 **MTP** key(a/c/f/g/h/i)的 `--mtp mtp/rt` |
| `mtp/rt/draft_vocab.bin` | `mtp/rt/draft_vocab.bin` | 3 个 q38 **DFlash2** key(b/d/e)的 `--mtp-draft-vocab` |
| `dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack` | 同名 | b/d/e 的 `--draft-model` |
| `dflash2/qwen4-dflash2.pack` | 同名 | j/k/m 的 `--draft-model` |
| `models/qwen4-35b-a3b-ud-iq4_xs/mtp-rt/experts.bin` | 同名 | 2 个 q4 **MTP** key(l/n)的 `--mtp …/mtp-rt` |
| `models/qwen4-35b-a3b-ud-iq4_xs/draft_vocab.bin` | 同名 | l/n 的 `--mtp-draft-vocab` |

> q4 的 3 个 **DFlash2** key(j/k/m)**不带** vocab 标志 → 引擎 `auto_vocab`
> 兜底,用镜像内自带的 `/opt/strata/src/engine/qwen4/terminal/data/draft_vocab.bin`
> (cjk 子集;若显存吃紧可改 en 子集)。这个文件在镜像里,**无需迁移**。

### E. expert-profile(q38 组)

| 主机 | 容器 | 用途 |
|---|---|---|
| `/opt/strata/terminal/data/expert-profile.bin`(主机侧) | `/mnt/models/strata-data/qwen38-data/expert-profile.bin` | 全部 9 个 q38 key 的 `--expert-profile` |

### F. run JSON ×14

`my-json/docker/<key>.json` → 卷上 `/mnt/models/strata-data/run/<key>/<key>.json`
(每个 key 一个子目录,llama-swap 的 `cmd` 已按此拼路径)。

---

## 4. strata_control 移植(q38 引擎必需)

q38 引擎树(`engine/qwen38-0.2.11/`)**原本没有** `strata_control` 包,而它的
`serve/server.py` 起服务时要调 `drafting.apply`(drafter 决策)。已从 q4 树复制:

- `engine/qwen4/terminal/strata_control/` → `engine/qwen38-0.2.11/strata_control/`
  (105 个 `.py`,纯标准库 + 可选 numpy,**venv 无需新依赖**)
- `engine/qwen4/terminal/data/` → `engine/qwen38-0.2.11/data/`
  (6 个 `draft_vocab*.bin`,供 auto_vocab 兜底)

**进镜像**:`git add engine/qwen38-0.2.11/strata_control/ engine/qwen38-0.2.11/data/`
→ commit → push → GitHub CI 重建(~30min,`Dockerfile` L51 `COPY engine/`
会自动带上)。

**测试期免重建**(二选一):
```bash
# 方式 1:docker cp 直接塞进运行中的容器
docker cp engine/qwen38-0.2.11/strata_control strata-p100:/opt/strata/src/engine/qwen38-0.2.11/
docker cp engine/qwen38-0.2.11/data          strata-p100:/opt/strata/src/engine/qwen38-0.2.11/
# 方式 2:compose 里加 bind-mount(整树覆盖,重启容器生效)
#   - ./engine/qwen38-0.2.11/strata_control:/opt/strata/src/engine/qwen38-0.2.11/strata_control
```

---

## 5. 部署与测试步骤

1. **放数据文件**:按第 3 节清单把模型/packs/drafter/expert-profile 拷到
   NAS 卷 `/mnt/models/strata-data/` 对应子目录。
2. **放 run JSON**:把 `my-json/docker/*.json` 拷到卷上
   `/mnt/models/strata-data/run/<key>/<key>.json`(14 个)。
3. **strata_control 进容器**:见第 4 节(测试期用 `docker cp` 最快)。
4. **更新 llama-swap 配置**:仓库里 `docker/llama-swap-config.yaml` 已加好 14 条。
   测试期可不重建镜像——在 `docker/docker-compose.yml` 取消注释这一行:
   ```yaml
   volumes:
     - /mnt/models/strata-data:/mnt/models/strata-data
     - ./llama-swap-config.yaml:/opt/strata/docker/llama-swap-config.yaml   # ← 取消注释
   ```
   然后 `docker compose -f docker/docker-compose.yml up -d --force-recreate`
   (配置改动要 force-recreate,`restart` 不够)。
   正式上线则走 CI 重建镜像(配置已在 `docker/` 里)。
5. **逐 key 验证**:
   ```bash
   # 看 14 个 key 是否都注册
   curl -s localhost:8080/v1/models | python -m json.tool | grep '"id"'
   # 加载某个 key(触发引擎启动),看日志确认 drafter 没降级
   curl -s localhost:8080/v1/chat/completions -H '…' -d '{"model":"gyro-s-100k-dflash2-w4",…}'
   docker logs -f strata-p100   # 关注下面两条
   ```
   - DFlash2 key 日志应出现 `--draft dflash2 --draft-model …/dflash2/….pack`
     且**没有** "the DFlash2 drafter isn't downloaded yet";
   - MTP key 日志应出现 `--mtp …/mtp/rt`(q38)或 `--mtp …/mtp-rt --mtp-q4 all`(q4)
     且**没有** "no drafter is downloaded yet"。
   - 若要走 webui 直连引擎端口,记得在 compose `ports:` 里发布对应端口,
     run JSON 已带 `host: "0.0.0.0"`。

---

## 6. 已知风险与差异(务必读)

- **drafter 缺失 = 静默降级,不报错**:`decide()` 的逻辑是——DFlash2 的 pack
  不在 → 自动回退 MTP(日志 note "the DFlash2 drafter isn't downloaded yet");
  MTP 的 `experts.bin` 也不在 → 回退 off("no drafter is downloaded yet")。
  所以第 3.D 节的 6 个文件**一个都不能少**,加载后务必按第 5 步核对日志。
- **`gyro-s-100k-dflash2-w6-62` 与 `-w6-69` 转换后参数完全相同**
  (两者只差原件里的 vision 版本号 0.1.62/0.1.69,已统一)。保留两个 key 仅为
  存档;实际用哪个都行。
- **`gyro-s-100k-dflash2-w4` 与 w6 两个只差 `--spec` 4/6**,其余全同。
- **`signal2-gyro-s-100k-mtp-8912`**:key 名写 8912,但原件 args 里
  `--kv-resident` 实为 **8192**(按原件保留,未改)。
- **q38 dflash2 的 `--spec`/`--draft-conf` 经 `user_args` 注入**才能活过
  `drafting.apply` 的剥离;若以后手改这些 JSON,别把 `user_args` 里的值删了。
- **`vram_fit.fit_start`** 在真 P100 上可能微调 auto 值,但**用户显式值保留**
  (server 注释原话),`--spec`/`--draft-conf`/`--kv-resident` 等显式值不受影响。
- **`--resident-budget-gib 27`** 在 32GB 主机上会触发引擎自适应 WARNING,
  属正常(与既有 qwen4/q38 条目一致)。
- **日志在 `/var/log/strata/`** 是容器内临时目录,`docker compose down` 会丢;
  要留档及时 `docker cp` 出来。
- 原件文件名里的 `200261112`(a/f/g 三个)是主机侧的日期笔误,转换后的 key
  不受影响。

---

*生成:2026-12-27。转换与验证脚本可重跑:`python my-json/convert.py`、
`python my-json/simulate.py q38` / `q4`。*