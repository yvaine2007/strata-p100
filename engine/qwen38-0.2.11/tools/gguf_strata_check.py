"""Whether Hugging Face GGUF files would load on Strata's Qwen3.6-35B-A3B engine (src/qwen35), from their headers
alone (HTTP range reads, nothing big downloaded): architecture qwen35moe, the keys check_architecture_qwen35moe
wants (nextn_predict_layers among them: files without the MTP layer lack it), and every routed-expert tensor's type
against STRATA_GU_FMTS / STRATA_D_FMTS of a STRATA_Q6K_EXPERTS build, and the small tensors upload_f32 loads
(F32 / BF16 / F16 / Q8_0 only: norms, ssm_alpha / ssm_beta, routers).
Usage: gguf_strata_check.py REPO/FILE.gguf [...]   (prints one verdict per file)."""
import concurrent.futures as cf
import re
import struct
import sys
import urllib.request
from collections import Counter, defaultdict

TN = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
      13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
      22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16", 39: "MXFP4", 42: "Q2_0"}
GU_OK = {16, 17, 18, 21, 22, 23, 29, 42, 12, 13, 14, 6, 2, 3, 8, 40, 144, 145}
D_OK = {20, 23, 42, 7, 6, 2, 3, 8, 13, 14, 40, 144, 146}
NEED = ["block_count", "embedding_length", "attention.head_count", "attention.head_count_kv", "attention.key_length",
        "attention.value_length", "expert_count", "expert_used_count", "expert_feed_forward_length",
        "expert_shared_feed_forward_length", "ssm.conv_kernel", "ssm.state_size", "ssm.group_count",
        "ssm.time_step_rank", "ssm.inner_size", "full_attention_interval", "nextn_predict_layers"]


class Short(Exception):
    pass


def parse(buf):
    o = [0]

    def r(fmt):
        n = struct.calcsize("<" + fmt)
        if o[0] + n > len(buf):
            raise Short
        v = struct.unpack_from("<" + fmt, buf, o[0])[0]
        o[0] += n
        return v

    def s():
        n = r("Q")
        if o[0] + n > len(buf):
            raise Short
        v = buf[o[0]:o[0] + n].decode("utf-8", "replace")
        o[0] += n
        return v

    sz = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def val(t):
        if t == 8:
            return s()
        if t == 9:
            at, n = r("I"), r("Q")
            if at in sz and n > 64:   # skip a long numeric array
                o[0] += n * struct.calcsize(sz[at])
                if o[0] > len(buf):
                    raise Short
                return f"<{n}>"
            out = [val(at) for _ in range(n)]
            return out if n <= 8 else f"<{n}>"
        return r(sz[t])

    if buf[:4] != b"GGUF":
        raise ValueError("not GGUF")
    o[0] = 4
    r("I")
    nt, nkv = r("Q"), r("Q")
    kv = {}
    for _ in range(nkv):
        k = s()
        kv[k] = val(r("I"))
    types = defaultdict(Counter)
    for _ in range(nt):
        name = s()
        nd = r("I")
        for _ in range(nd):
            r("Q")
        t = r("I")
        r("Q")
        types[re.sub(r"blk\.\d+\.", "blk.N.", name)][t] += 1
    return kv, types


def check(path):
    repo, file = path.split("/", 2)[:2], path.split("/", 2)[2]
    url = f"https://huggingface.co/{'/'.join(repo)}/resolve/main/{file}"
    for mb in (12, 24, 48):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes=0-{mb * 1048576 - 1}"})
            buf = urllib.request.urlopen(req, timeout=120).read()
            kv, types = parse(buf)
            break
        except Short:
            continue
        except Exception as e:   # noqa: BLE001
            return path, f"ERROR {e}"
    else:
        return path, "ERROR header larger than 48 MB"
    arch = kv.get("general.architecture")
    why = []
    if arch != "qwen35moe":
        why.append(f"architecture {arch}")
    else:
        miss = [k for k in NEED if f"qwen35moe.{k}" not in kv]
        if miss:
            why.append("missing " + ", ".join(miss) + (" (no MTP layer)" if "nextn_predict_layers" in miss else ""))
    ex = {k: v for k, v in types.items() if "_exps" in k}
    bad = []
    for k, c in ex.items():
        ok = D_OK if "down" in k else GU_OK
        for t, n in c.items():
            if t not in ok:
                bad.append(f"{k.split('.')[2]} {TN.get(t, t)} x{n}")
    if bad:
        why.append("unsupported expert types: " + "; ".join(sorted(bad)))
    # tensors q36_engine.cu loads with upload_f32: F32, BF16, F16 or Q8_0 only
    f32_names = ("attn_norm", "post_attention_norm", "ssm_alpha", "ssm_beta", "ssm_dt", "ssm_a", "ssm_conv1d",
                 "ssm_norm", "attn_q_norm", "attn_k_norm", "ffn_gate_inp", "nextn.enorm", "nextn.hnorm",
                 "nextn.shared_head_norm", "output_norm")
    badf = []
    for k, c in types.items():
        base = k.replace("blk.N.", "").replace(".weight", "").replace(".bias", "")
        if base in f32_names or base == "ffn_gate_inp_shexp":
            for t, n in c.items():
                if t not in (0, 1, 8, 30):
                    badf.append(f"{base} {TN.get(t, t)} x{n}")
    if badf:
        why.append("small tensors the engine needs as F32/BF16/F16/Q8_0: " + "; ".join(sorted(badf)))
    summary = " | ".join(f"{k.split('.')[2]}: " + ",".join(f"{TN.get(t, t)}x{n}" for t, n in sorted(c.items()))
                         for k, c in sorted(ex.items()))
    mtp = kv.get("qwen35moe.nextn_predict_layers")
    verdict = "LOADS" if not why else "NO: " + "; ".join(why)
    return path, f"{verdict}\n      mtp={mtp} blocks={kv.get('qwen35moe.block_count')} name={kv.get('general.name')!r}\n      {summary}"


with cf.ThreadPoolExecutor(6) as ex:
    for p, v in ex.map(check, sys.argv[1:]):
        print(f"{p}\n   {v}", flush=True)
