#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""my-json/simulate.py — 在本地复刻 server 的 engine_args 序列, 验证 14 个转换后 JSON 的最终引擎参数。

用法: python simulate.py q38   或   python simulate.py q4   (两组分开跑: strata_control 模块同名, 路径不同)

复刻序列(与 serve/server.py engine_args 一致):
    args = list(cfg["args"])
    args = user_args.merge(args, cfg["user_args"])       # 用户的 flag 组整体替换同名组、追加末尾
    shaped = {**cfg, "args": args}
    backend, archs = drafting.detect_hardware()          # 本机非 P100 -> (None, []) 等价 unknown
    decision = drafting.apply(shaped, klass="other", data_dir=drafting.data_dir_of(args),
                              backend=backend, archs=archs, vram_mib=None, slots=0, engine=None)
    args = shaped["args"]

与真实容器的差异(都不影响本验证的结论):
  * engine=None -> engine_form 返回 None("认不出的引擎, 常见形态"), engine_flags 输出与 FORM_FILE 相同
    (容器里真实 exe 存在, 两引擎二进制都含 --mtp-draft-vocab 标记 -> FORM_FILE, 输出一致)
  * vram_mib=None -> conf_for 走默认; 但 user_args 的 --spec/--draft-conf 会覆盖生成值, 与硬件无关
  * vram_fit.fit_start 跳过(依赖真实显存探测); 它只调 auto 值, 用户显式值保留(server 注释原话)
  * 数据文件用临时目录造假树(mtp/rt/experts.bin、draft_vocab.bin、DF2P 头 pack), 让磁盘探测走"存在"分支
"""
import json
import struct
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(r"G:\AI\models\strata\strata-p100")
OUT = ROOT / "my-json" / "docker"

GROUPS = {
    "q38": {
        "syspath": ROOT / "engine" / "qwen38-0.2.11",
        "files": ["gyro-m-64k-mtp", "gyro-s-100k-dflash2-w4", "gyro-s-100k-mtp",
                  "gyro-s-100k-dflash2-w6-62", "gyro-s-100k-dflash2-w6-69",
                  "signal2-gyro-m-100k-mtp", "signal2-gyro-s-100k-mtp-28672",
                  "signal2-gyro-s-100k-mtp-16384", "signal2-gyro-s-100k-mtp-8912"],
    },
    "q4": {
        "syspath": ROOT / "engine" / "qwen4" / "terminal",
        "files": ["qwen4-ap-q4kxl-dflash2", "qwen4-gyro-l-dflash2", "qwen4-gyro-l-mtp",
                  "qwen4-gyro-m-dflash2", "qwen4-gyro-m-mtp"],
    },
}


def make_fake_tree(group: str) -> Path:
    fake = Path(tempfile.mkdtemp(prefix=f"strata-sim-{group}-"))
    data = fake / "strata-data"

    def fake_pack(p: Path):
        p.parent.mkdir(parents=True, exist_ok=True)
        # DF2P v1: magic + u32 version + u32 index_len + 文本索引("t <name> <dtype> <rows> <cols> <offset> <bytes>") + 张量区
        # custom_pack_ok: size>1MiB, version==1, 0<index_len<=_PACK_INDEX_MAX, 12+index_len+end<=size, end>0
        index = b"t x f32 1 1 0 64\n"
        p.write_bytes(b"DF2P" + struct.pack("<II", 1, len(index)) + index
                      + b"\0" * ((2 << 20) - 12 - len(index)))

    if group == "q38":
        (data / "mtp" / "rt").mkdir(parents=True)
        (data / "mtp" / "rt" / "experts.bin").write_bytes(b"\0" * 16)
        (data / "mtp" / "rt" / "draft_vocab.bin").write_bytes(b"\0" * 16)
        fake_pack(data / "dflash2" / "qwen3.8-flash-next-dflash2.q4_0-selq4.pack")
    else:
        rt = data / "models" / "qwen4-35b-a3b-ud-iq4_xs" / "mtp-rt"
        rt.mkdir(parents=True)
        (rt / "experts.bin").write_bytes(b"\0" * 16)
        (rt / "draft_vocab.bin").write_bytes(b"\0" * 16)
        fake_pack(data / "dflash2" / "qwen4-dflash2.pack")
    return fake


def check(key: str, drafter_want: str, args: list) -> list:
    """返回 FAIL 列表; 空 = 全过。"""
    fails = []
    dup = [f for f, n in Counter(args).items() if n > 1 and f.startswith("--")]
    if dup:
        fails.append(f"重复标志: {dup}")
    if drafter_want == "dflash2":
        if "--draft" not in args or args[args.index("--draft") + 1] != "dflash2":
            fails.append("缺 --draft dflash2")
        if "--draft-model" not in args:
            fails.append("缺 --draft-model")
        if args.count("--spec") != 1:
            fails.append(f"--spec 出现 {args.count('--spec')} 次")
        if args.count("--draft-conf") != 1:
            fails.append(f"--draft-conf 出现 {args.count('--draft-conf')} 次")
        if any(a.startswith("--mtp") for a in args if a not in ("--mtp-draft-vocab",)):
            fails.append("dflash2 args 里残留 --mtp* 标志")
    else:
        if "--mtp" not in args:
            fails.append("mtp 文件缺 --mtp")
        if any(a.startswith("--draft") for a in args):
            fails.append("mtp args 里残留 --draft* 标志")
        if args.count("--spec") != 1:
            fails.append(f"--spec 出现 {args.count('--spec')} 次")
    return fails


def main():
    group = sys.argv[1] if len(sys.argv) > 1 else "q38"
    cfg_group = GROUPS[group]
    sys.path.insert(0, str(cfg_group["syspath"]))
    import strata_control.drafting as drafting          # noqa: E402
    from strata_control import user_args                 # noqa: E402
    print(f"[{group}] strata_control <- {drafting.__file__}")

    fake = make_fake_tree(group)
    fake_s = str(fake / "strata-data").replace("\\", "/")   # JSON 里 /mnt/models/strata-data -> 假树的 strata-data 层
    print(f"[{group}] 假数据树: {fake}\n")

    all_fail = 0
    for key in cfg_group["files"]:
        src = (OUT / f"{key}.json").read_text(encoding="utf-8")
        text = src.replace("/mnt/models/strata-data", fake_s)   # 指到假树
        cfg = json.loads(text)
        drafter_want = cfg.get("drafting")

        # ---- server 序列 ----
        args = list(cfg["args"])
        if cfg.get("user_args"):
            args = user_args.merge(args, cfg["user_args"])
        shaped = {**cfg, "args": args}
        try:
            backend, archs = drafting.detect_hardware()
        except Exception as exc:                          # 本机无 P100: 等价 unknown
            backend, archs = None, []
            print(f"  (detect_hardware: {type(exc).__name__}, 按 unknown 处理)")
        decision = drafting.apply(shaped, klass="other",
                                  data_dir=drafting.data_dir_of(args),
                                  backend=backend, archs=archs,
                                  vram_mib=None, slots=0, engine=None)
        final = shaped["args"]

        fails = check(key, drafter_want, final)
        status = "FAIL" if fails else "ok"
        all_fail += bool(fails)
        print(f"== {key}  drafting={drafter_want} -> {decision.drafter}  [{status}]")
        if decision.note:
            print(f"   note: {decision.note}")
        for f in fails:
            print(f"   !! {f}")
        print("   final args: " + " ".join(final))
        print()

    print(f"[{group}] {'全部通过' if not all_fail else f'{all_fail} 个文件有 FAIL'}")
    sys.exit(1 if all_fail else 0)


if __name__ == "__main__":
    main()