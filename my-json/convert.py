#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""my-json/convert.py — 把 14 个主机 run JSON 转换成 P100 容器 run JSON。

输出: my-json/docker/<key>.json (复制到数据卷 /mnt/models/strata-data/run/<key>/<key>.json)

转换规则(全部依据仓库代码核实过, 见 my-json/README-转换说明.md):
  * 路径:  /data/Strata-data/            -> /mnt/models/strata-data/
           /opt/strata/terminal/data/expert-profile.bin -> /mnt/models/strata-data/qwen38-data/expert-profile.bin
           vision.exe (任何 /opt/strata/components/...) -> /opt/strata/src/engine/qwen4/build-vision/bin/strata-vision
           exe:  Qwen3.8 -> /opt/strata/src/engine/qwen38-0.11... (见下)   Qwen4 -> .../qwen4/build-q4lite-sm60/strata
           cwd:  Qwen3.8 -> /opt/strata/src/engine/qwen38-0.2.11            Qwen4 -> /opt/strata/src/engine/qwen4
           log:  一律 /var/log/strata/<key>.log (Dockerfile L210 预建该目录; server 打开日志不建父目录)
  * arch:  Qwen4 的 qwen4exp_q4_lite -> qwen4exp (drafting.py TARGET_ARCH); Qwen3.8 不加 arch
  * args_written: 删除 (两个 server 都不读它)
  * dflash2 文件:  drafting=dflash2 + 顶层 "dflash2":{"pack":--draft-model 值,"family":...[, "tap":...]}
                   + "user_args":["--spec",W,"--draft-conf",C(, "--mtp-draft-vocab",...)]
                   (drafting.apply 会剥掉 args 里的 --spec/--draft-conf 再追加生成的; 只有 user_args 里的才保留)
  * mtp 文件:      补 drafting=mtp (l/n 已有); args 原样重映射 (apply 的 mtp 分支只剥 --draft* 标志)
  * 补字段(缺则加): host=0.0.0.0, reasoning_close_retry, tool_call_recovery, fit_max_tokens; Qwen4 另加 cuda=12
  * env: Qwen3.8 <- smart-iq3s run JSON 的 env; Qwen4 <- p100-verified JSON 的 env
"""
import json
import sys
from pathlib import Path

ROOT = Path(r"G:\AI\models\strata\strata-p100")
SRC = ROOT / "my-json"
OUT = SRC / "docker"

ENV_Q38_SRC = ROOT / "smart-iq3s" / "run" / "smart-iq3s-0211-kvres.json"
ENV_Q4_SRC = ROOT / "qwen4 35b a3b patches" / "run" / "qwen4-35b-q4kxl.p100-verified.json"

DATA_OLD = "/data/Strata-data/"
DATA_NEW = "/mnt/models/strata-data/"
PROFILE_OLD = "/opt/strata/terminal/data/expert-profile.bin"
PROFILE_NEW = "/mnt/models/strata-data/qwen38-data/expert-profile.bin"
VISION_EXE = "/opt/strata/src/engine/qwen4/build-vision/bin/strata-vision"
Q38_EXE = "/opt/strata/src/engine/qwen38-0.2.11/build-sm60/strata"
Q38_CWD = "/opt/strata/src/engine/qwen38-0.2.11"
Q4_EXE = "/opt/strata/src/engine/qwen4/build-q4lite-sm60/strata"
Q4_CWD = "/opt/strata/src/engine/qwen4"

# (子目录, 原文件名, 输出 key, 组)
FILES = [
    ("Qwen3.8-Flash-Next", "strata-gyro-gyro-m.json.v0.2.13_en0.1.59.200261112-64K-mtp-abliterated.json",
     "gyro-m-64k-mtp", "q38"),
    ("Qwen3.8-Flash-Next", "strata-gyro-gyro-s.json.v0.2.13_en0.1.59.20261127-100K-dflash2.json",
     "gyro-s-100k-dflash2-w4", "q38"),
    ("Qwen3.8-Flash-Next", "strata-gyro-gyro-s.json.v0.2.13_en0.1.59.20261127-100K-mtp-kv_28672.json",
     "gyro-s-100k-mtp", "q38"),
    ("Qwen3.8-Flash-Next", "strata-gyro-gyro-s.json.v0.2.16_en_0.1.62-20261130-100K-dflash2.json",
     "gyro-s-100k-dflash2-w6-62", "q38"),
    ("Qwen3.8-Flash-Next", "strata-gyro-gyro-s.json.v0.2.22_en0.1.69.20261126-100K-dflash2.json",
     "gyro-s-100k-dflash2-w6-69", "q38"),
    ("Qwen3.8-Flash-Next", "strata-signal2-gyro-m.json.v0.2.13_en0.1.59.200261112-100K-mtp-kv-28672.json",
     "signal2-gyro-m-100k-mtp", "q38"),
    ("Qwen3.8-Flash-Next", "strata-signal2-gyro-s.json.v0.2.13_en0.1.59.200261112-100K-mtp-kv-28672.json",
     "signal2-gyro-s-100k-mtp-28672", "q38"),
    ("Qwen3.8-Flash-Next", "strata-signal2-gyro-s.json.v0.2.13_en0.1.59.20261201-100K-mtp-kv-16384.json",
     "signal2-gyro-s-100k-mtp-16384", "q38"),
    ("Qwen3.8-Flash-Next", "strata-signal2-gyro-s.json.v0.2.13_en0.1.59.20261201-100K-mtp-kv-8912.json",
     "signal2-gyro-s-100k-mtp-8912", "q38"),
    ("Qwen4-35B-A3B", "strata-Agentionai-Qwen4-35B-A3B-AP-Q4_K_XL-fast-dflash2.json",
     "qwen4-ap-q4kxl-dflash2", "q4"),
    ("Qwen4-35B-A3B", "strata-Agentionai-Qwen4-35B-A3B-Gyro-L-dflash2.json",
     "qwen4-gyro-l-dflash2", "q4"),
    ("Qwen4-35B-A3B", "strata-Agentionai-Qwen4-35B-A3B-Gyro-L-mtp.json",
     "qwen4-gyro-l-mtp", "q4"),
    ("Qwen4-35B-A3B", "strata-Agentionai-Qwen4-35B-A3B-Gyro-M-dflash2.json",
     "qwen4-gyro-m-dflash2", "q4"),
    ("Qwen4-35B-A3B", "strata-Agentionai-Qwen4-35B-A3B-Gyro-M-mtp.json",
     "qwen4-gyro-m-mtp", "q4"),
]


def remap_strings(obj):
    """递归替换所有字符串值里的路径。"""
    if isinstance(obj, str):
        return obj.replace(DATA_OLD, DATA_NEW).replace(PROFILE_OLD, PROFILE_NEW)
    if isinstance(obj, list):
        return [remap_strings(x) for x in obj]
    if isinstance(obj, dict):
        return {k: remap_strings(v) for k, v in obj.items()}
    return obj


def flag_value(args, flag):
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return str(args[i + 1])
    return None


def main():
    OUT.mkdir(exist_ok=True)
    env_q38 = json.loads(ENV_Q38_SRC.read_text(encoding="utf-8")).get("env") or {}
    env_q4 = json.loads(ENV_Q4_SRC.read_text(encoding="utf-8")).get("env") or {}
    print(f"env q38: {len(env_q38)} keys from {ENV_Q38_SRC.name}")
    print(f"env q4 : {len(env_q4)} keys from {ENV_Q4_SRC.name}")

    rows = []
    for sub, fname, key, group in FILES:
        src = SRC / sub / fname
        if not src.is_file():
            print(f"!! 缺文件: {src}")
            sys.exit(1)
        cfg = json.loads(src.read_text(encoding="utf-8"))
        q38 = group == "q38"

        # 1) 路径重映射(递归)
        cfg = remap_strings(cfg)
        args = cfg["args"]

        # 2) exe / cwd / vision.exe / log
        cfg["exe"] = Q38_EXE if q38 else Q4_EXE
        cfg["cwd"] = Q38_CWD if q38 else Q4_CWD
        if isinstance(cfg.get("vision"), dict):
            cfg["vision"]["exe"] = VISION_EXE
        cfg["log"] = f"/var/log/strata/{key}.log"

        # 3) arch (仅 Qwen4)
        if not q38 and cfg.get("arch") == "qwen4exp_q4_lite":
            cfg["arch"] = "qwen4exp"

        # 4) args_written 删除
        cfg.pop("args_written", None)

        # 5) drafting: dflash2 或 mtp
        pack = flag_value(args, "--draft-model")
        if pack:  # dflash2 文件
            cfg["drafting"] = "dflash2"
            spec = flag_value(args, "--spec") or "6"
            conf = flag_value(args, "--draft-conf") or flag_value(args, "--spec-min-p") or "0.5"
            tap = flag_value(args, "--draft-tap")
            block = {"pack": pack, "family": "qwen" if q38 else "qwen4"}
            if tap:
                block["tap"] = tap
            ug = ["--spec", spec, "--draft-conf", conf]
            if q38:
                ug += ["--mtp-draft-vocab", DATA_NEW + "mtp/rt/draft_vocab.bin"]
            new = {}
            for k, v in cfg.items():
                if k == "drafting":
                    new[k] = v
                    new["dflash2"] = block
                    new["user_args"] = ug
                else:
                    new[k] = v
            cfg = new
            drafter = "dflash2"
        else:  # mtp 文件
            cfg.setdefault("drafting", "mtp")
            drafter = "mtp"

        # 6) 补字段(缺则加; 用户自有字段一律保留)
        cfg.setdefault("host", "0.0.0.0")
        cfg.setdefault("reasoning_close_retry", True)
        cfg.setdefault("tool_call_recovery", True)
        cfg.setdefault("fit_max_tokens", True)
        if not q38:
            cfg.setdefault("cuda", 12)
        cfg["env"] = env_q38 if q38 else env_q4

        # 7) 写出
        out = OUT / f"{key}.json"
        out.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        rows.append((key, group, drafter, flag_value(args, "--spec"),
                     flag_value(args, "--max-context"), cfg.get("model_name", "")))

    print(f"\n写出 {len(rows)} 个文件到 {OUT}\n")
    print(f"{'key':32s} {'组':4s} {'drafter':8s} {'--spec':6s} {'max-context':11s} model_name")
    for r in rows:
        print(f"{r[0]:32s} {r[1]:4s} {r[2]:8s} {str(r[3]):6s} {str(r[4]):11s} {r[5]}")


if __name__ == "__main__":
    main()