# Qwen4-35B-A3B NariQ (100% VRAM experts) on Tesla P100 (`sm_60`) — Plug-and-Play

Complete plug-and-play Tesla P100 (`sm_60`) setup for **Qwen4-35B-A3B in the NariQ trellis format**: all **40 layers × 256 routed experts (11.48 GiB) live in VRAM** (transcoded at load from the exact NariQ trellis into 16B-aligned `LDG.128` `Q3_NL_256`, decoded with Pascal `PRMT`+`XMAD` kernels — zero expert paging, zero CPU fallback), an `IQ4_NL` dense trunk/head with in-place packed GEMVs, the Dec-7 MTP drafter speculative-decoding at `--spec 6`, the BF16 n-gram engram (PLE) locked in RAM, and CPU vision — serving 256K context through Strata + llama-swap.

Built on **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (`qwen4-p100` @ `c84775f`) with the full P100 `sm_60` patch set in [`patches/`](patches/). Model credit: **nari-labs** (`Qwen4-35B-A3B-NariQ-GGUF`), **ISTA-DASLab** (n-gram engram table), **Unsloth** (Dec-7 MTP sidecar + reference GGUFs). Full credit to Niko for the Strata engine and Qwen4 `q4_lite` support, and to nari-labs for the NariQ trellis format.

## Performance Summary (1× Tesla P100 16GB + Xeon E5-2697 v3, 125 GiB RAM)

| Configuration | Decode | Long Prefill | Context |
| --- | --- | --- | --- |
| **v10** (previous release of this bundle's lineage) | 126.1–179.7 tok/s greedy (148.9 avg) | 937–951 tok/s | 256K |
| **v12 (this bundle, final)** | **130.4–179.7 tok/s greedy (154.5 avg, 160.1 med)**, 125.2–187.6 sampled (156.0 avg) | **1229–1234 tok/s** (10K & 18K prompts) | 256K |

Measured with [`tools/bench_h2h.py`](tools/bench_h2h.py) (4 short greedy + 4 short sampled + 10K/18K). See [`REPORT.md`](REPORT.md) for the v12 breakdown, parity checks, and rejected experiments.

---

## Requirements

- **GPU:** NVIDIA Tesla P100-PCIE-16GB (`sm_60`) — the only tested card; 100% of the expert set must fit in VRAM (11.48 GiB experts + ~4 GiB trunk/graphs/KV leaves only ~146 MiB free)
- **CPU / RAM:** x86_64 with AVX2+FMA; **64 GiB+ RAM** (the 39 GiB BF16 engram is locked in RAM via `--ple-io ram`; the launch script waits for ≥58 GiB available by default, lowered to 40 GiB in the llama-swap entry)
- **CUDA:** **12.9** (CUDA 13+ dropped `sm_60`); matching NVIDIA driver
- **Disk:** ~65 GB for the model files below (+ build trees)
- **Software:** Linux, CMake ≥3.24, Ninja or Make, Python ≥3.10 (`terminal/.venv` from `./setup.sh`, includes numpy for the pack tools); `llama-swap` optional (any OpenAI-compatible front end works)

---

## 1. Download the Model Files

| File | Bytes | Source |
| --- | --- | --- |
| `qwen4-35b-a3b-nariq-2p50-vram-p1-no-ple.gguf` | 11,864,033,280 | [nari-labs/Qwen4-35B-A3B-NariQ-GGUF](https://huggingface.co/nari-labs/Qwen4-35B-A3B-NariQ-GGUF) — sha256 `1ee9e981da65e9d3ec60acefa090b654e172026acdda5251b339f396a8c38e94` (repo `SHA256SUMS`) |
| `Qwen4-35B-A3B-ngram-BF16.gguf` (engram/PLE table) | 40,960,917,696 | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) → `ngram/` (same file the `qwen4-q6-k` bundle in this repo uses) |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` (Dec-7 MTP sidecar) | — | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`MTP/` sidecar) |
| any Qwen4-35B-A3B Q6_K GGUF (reference) | — | Unsloth `UD-Q6_K_XL` — only used to numerically verify step 2 extraction |
| `mmproj-F16.gguf` (vision, optional) | 899,283,200 | Unsloth `Qwen4-35B-A3B-GGUF` |

Suggested layout (the bundled run config assumes exactly this; adjust paths if you differ):

```
/mnt/models/strata-data/qwen4-35b-nariq/
  models/   qwen4-35b-a3b-nariq-2p50-vram-p1-no-ple.gguf
            qwen4-35b-a3b-nariq-dense.gguf          (generated, step 2)
            qwen4-35b-a3b-nariq-dense-iq4nl.gguf    (generated, step 2)
            mmproj-F16.gguf
  packs/nariq/                                      (generated, step 2)
  engram/Qwen4-35B-A3B-ngram-BF16.gguf
  mtp-1207/rt-iq4nl/                                (generated, step 2)
```

## 2. Generate the Derived Files

The dense trunk and the MTP layer are repacked from the files above with tools that ship in the vendored engine / this bundle's `tools/`:

```bash
# Standalone CUDA extractors (decode the NariQ trellis dense tensors on-GPU, verify vs the Q6_K reference):
nvcc -O3 -arch=sm_60 -Wno-deprecated-gpu-targets -o nariq_extract_dense tools/nariq_extract_dense.cu
nvcc -O3 -arch=sm_60 -Wno-deprecated-gpu-targets -o nariq_extract_dense_iq4nl tools/nariq_extract_dense_iq4nl.cu
./nariq_extract_dense         <nariq.gguf> <ref-q6k.gguf> models/qwen4-35b-a3b-nariq-dense.gguf          # 3,932,797,312 B
./nariq_extract_dense_iq4nl   <nariq.gguf> <ref-q6k.gguf> models/qwen4-35b-a3b-nariq-dense-iq4nl.gguf    # 2,990,651,776 B

# Strata pack (dense.bin/index/conversions/tokenizer exported from the dense GGUF):
terminal/.venv/bin/python terminal/tools/iq_pack.py --gguf models/qwen4-35b-a3b-nariq-dense.gguf --out packs/nariq --compat-bf16
#   -> packs/nariq/dense.bin (1,868,714,496 B), index.txt, conversions.json, compat-bf16.json, tokenizer/
#   NOTE: the dense GGUF deliberately carries no routed-expert tensors - NariQ mode loads experts
#   from --nariq-gguf through NariQMoE at startup - so this pack is dense.bin/index/tokenizer
#   only and there is no native_experts.txt by design; the engine falls back to the canonical layout, which the expert path never consults.

# MTP runtime pack (Dec-7 Q8_0 sidecar -> IQ4_NL experts):
terminal/.venv/bin/python terminal/tools/qwen4_mtp_rt.py --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp-1207/rt-iq4nl --experts iq4_nl
#   -> mtp-1207/rt-iq4nl/{dense.bin 67,713,024 B, experts.bin 452,984,832 B, dense.txt, experts.txt}
```

`draft_vocab_en.bin` (MTP draft vocab, 159 KiB) already ships in the vendored engine at `engine/qwen4-nariq/terminal/data/` — nothing to generate. The v12 run config points `--mtp-draft-vocab` at the sibling `qwen4` tree's copy; repoint it at your vendored copy.

## 3. Build the Engine (vendored — recommended)

You no longer need to clone upstream or apply the patch manually. A pre-patched, self-contained source tree is vendored under [`../engine/qwen4-nariq/`](../engine/qwen4-nariq/):

```bash
cmake -S engine/qwen4-nariq/engine -B build-nariq-sm60 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_GEOMETRY=q4_lite
ninja -C build-nariq-sm60 strata -j $(nproc)
# Python env (server + pack tools):  (cd engine/qwen4-nariq && ./setup.sh)   # creates terminal/.venv
```

*(Optional vision: build `strata-vision` from `engine/qwen4-nariq/terminal/tools/vision` — see [`build-flags.txt`](build-flags.txt).)*

### Legacy patch reference

```bash
git clone https://github.com/Niko1221/Strata.git Strata-qwen4-nariq
cd Strata-qwen4-nariq && git checkout c84775f
git apply /path/to/P100-Strata-Special-Kernels/qwen4-35b-a3b-nariq/patches/strata-qwen4-nariq-p100-full.patch
# then build exactly as above (-S engine)
```

*(Standalone copies of every modified/added source file are also in [`src/`](src/) for inspection/cherry-picking; [`CHANGED-FILES.txt`](CHANGED-FILES.txt) lists them; [`build-flags.txt`](build-flags.txt) has the exact reference build.)*

## 4. Configure & Run (plug-and-play)

1. Copy [`run/qwen4-35b-nariq.json`](run/qwen4-35b-nariq.json) to your run dir and adjust the absolute paths (`exe`, `--pack`, `--native`, `--native-dense-gguf`, `--nariq-gguf`, `--ple-gguf`, `--mtp`, `--mtp-draft-vocab`, `tokenizer`, `vision.*`) to your layout from steps 1–3.
2. Copy [`bin/strata-launch-qwen4-nariq`](bin/strata-launch-qwen4-nariq) and [`bin/strata-drop-cache`](bin/strata-drop-cache) to `~/.local/bin/` (`chmod +x`). The launcher finds the vendored engine relative to itself (`../../engine/qwen4-nariq`), or `$STRATA_QWEN4_NARIQ_DIR` if set.
3. Add [`llama-swap/qwen4-nariq-entry.yaml`](llama-swap/qwen4-nariq-entry.yaml) to your llama-swap config — or run standalone:

```bash
STRATA_QWEN4_NARIQ_DIR=$PWD/engine/qwen4-nariq \
  ~/.local/bin/strata-launch-qwen4-nariq /path/to/qwen4-35b-nariq.json 8081
# then: curl http://127.0.0.1:8081/v1/chat/completions -d '{"model":"qwen4-35b-a3b-nariq",...}'
```

### Key tuned settings in `run/qwen4-35b-nariq.json`

- `--prefill 4096` with `STRATA_EMB_REUSE_ACCOUNT=1`: the prompt chunk is 4096 because v12 reclaims ~124 MiB of dead VRAM (region-tail prefill workspace, aliased HC scratch, halved GEMM scratch) and the headroom gate is 180 MiB for NariQ. **Do not raise it to 5120** — measured: it boots but leaves 14 MiB free and the first request OOMs in MTP step capture.
- `STRATA_IQ4NL_INPLACE=1` + deferred head packing: the output head is repacked in-place (`+0 MiB`) **after** `mtp.bind` has gathered its draft rows from the raw GGUF layout. Packing at load (the pre-v12 behavior) silently corrupts the MTP draft head (acceptance 72.5% → 47.9%).
- `STRATA_DEQUANT_SIDE=1` at zero net VRAM cost (16M-element scratch ×2 = the old 32M×1).
- `STRATA_PATTN_SM60=1` (the `=2` HFMA2 variant measured slower); `STRATA_MTP_FUSE_HEAD_GR=1`; `--spec 6 --spec-min-p 0.70`.
- `STRATA_ZERO_ATTN_HEADS=39:9,12`, `--kv int8 --kv-resident 12288`, `--max-context 262144`, `--conversation-cache-mib 16384` (SSD spill), `--vram-reserve-mib 256`.

### Notes / troubleshooting

- `250 MiB of VRAM free … LOW` at startup is **expected** on a 16 GiB P100 with everything resident (~146 MiB left after all 8 verify graphs); it is not a misconfiguration. Decode verified unaffected.
- If the launcher waits on RAM: lower `STRATA_LAUNCH_MIN_AVAIL_GB` (llama-swap entry sets 40; the engram lock itself needs ~40 GiB).
- Vision is optional: without a `strata-vision` binary set `vision.exe`/`gpu` off in the config and text serving is unaffected.

---

## Files in this bundle

- [`patches/strata-qwen4-nariq-p100-full.patch`](patches/) — complete `-p1` patch on `c84775f` (61 files; verified to apply clean and reproduce the vendored tree)
- [`src/`](src/) — flat copies of every modified/added source file · [`CHANGED-FILES.txt`](CHANGED-FILES.txt)
- [`run/qwen4-35b-nariq.json`](run/) — the exact tuned serve config
- [`bin/`](bin/) — launch + drop-cache scripts · [`llama-swap/qwen4-nariq-entry.yaml`](llama-swap/)
- [`tools/`](tools/) — dense extractors, `test_nariq_moe.cu` parity/bench test, `bench_h2h.py` benchmark harness
- [`../engine/qwen4-nariq/`](../engine/qwen4-nariq/) — vendored self-contained engine snapshot
- [`REPORT.md`](REPORT.md) · [`build-flags.txt`](build-flags.txt) · [`BASE-COMMIT.txt`](BASE-COMMIT.txt)
