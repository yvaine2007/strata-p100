#!/usr/bin/env python3
import base64, json, os, signal, struct, subprocess, sys, time, urllib.request, zlib

PORT = 10099
PROMPT_10K = "/home/test/.gemini/antigravity/scratch/qwen4_10k_prompt.txt"
OUT_DIR = "/mnt/models/strata/run/qwen4-35b-nariq/bench"
os.makedirs(OUT_DIR, exist_ok=True)

def http_json(url, payload=None, timeout=600):
    req = urllib.request.Request(url) if payload is None else urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

def make_4quad_png(w=256, h=256):
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            if y < h // 2:
                rgb = (255, 0, 0) if x < w // 2 else (0, 0, 255)
            else:
                rgb = (0, 255, 0) if x < w // 2 else (255, 255, 0)
            row.extend(rgb)
        rows.append(bytes(row))
    raw = b"".join(rows)
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")

def run_case(model_name, name, messages, max_tokens, greedy, thinking=False):
    payload = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if greedy:
        payload["temperature"] = 0.0
        payload["repetition_penalty"] = 1.0
    else:
        payload["temperature"] = 0.7
        payload["top_p"] = 0.8
        payload["top_k"] = 20
        payload["repetition_penalty"] = 1.05
    t0 = time.monotonic()
    resp = http_json(f"http://127.0.0.1:{PORT}/v1/chat/completions", payload, timeout=600)
    wall = time.monotonic() - t0
    t = resp.get("timings", {})
    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    return {
        "case": name,
        "wall_s": round(wall, 2),
        "prompt_n": t.get("prompt_n", 0),
        "cache_n": t.get("cache_n", 0),
        "prompt_tps": round(t.get("prompt_per_second", 0.0), 1),
        "gen_n": t.get("predicted_n", 0),
        "decode_tps": round(t.get("predicted_per_second", 0.0), 1),
        "draft_acc": t.get("draft_n_accepted", 0),
        "draft_n": t.get("draft_n", 0),
        "acc_pct": round(100.0 * t.get("draft_n_accepted", 0) / max(1, t.get("draft_n", 1)), 1),
        "preview": (content or reasoning)[:200].replace("\n", " "),
    }

def bench_model(tag, cfg_path, model_name, run_vision=False):
    print(f"\n==================== {tag} ====================")
    srv_log = os.path.join(OUT_DIR, f"{tag}.server.log")
    f_srv = open(srv_log, "w")
    proc = subprocess.Popen(
        ["/home/test/.local/bin/strata-launch-qwen4", cfg_path, str(PORT)],
        stdout=f_srv, stderr=subprocess.STDOUT, preexec_fn=os.setsid
    )
    try:
        t0 = time.monotonic()
        health = None
        while time.monotonic() - t0 < 180:
            try:
                health = http_json(f"http://127.0.0.1:{PORT}/health", timeout=2)
                if health.get("status") == "ok":
                    break
            except Exception:
                pass
            if proc.poll() is not None:
                raise RuntimeError(f"{tag} exited early: {proc.returncode}")
            time.sleep(0.5)
        boot_s = time.monotonic() - t0
        vram = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,memory.total", "--format=csv,noheader"]
        ).decode().strip().replace("\n", " | ")
        print(f"READY in {boot_s:.1f}s | max_context={health.get('max_context')} images={health.get('images')} | VRAM: {vram}")

        with open(PROMPT_10K) as f:
            txt10k = f.read()
        txt18k = txt10k + "\n\n---\nPART 2 (EXTENDED CONTEXT):\n" + txt10k[:int(len(txt10k)*0.8)]

        suite_g = [
            ("first answer, code", [{"role": "user", "content": "Write a complete, well-structured Python implementation of an LRU cache using a doubly linked list and hash map, including thread safety, TTL expiration, and unit tests."}], 500, False),
            ("code", [{"role": "user", "content": "Implement a lock-free ring buffer in C++20 with acquire/release atomics, single-producer single-consumer semantics, cache-line padding, and a benchmark harness."}], 500, False),
            ("prose", [{"role": "user", "content": "Write a detailed essay explaining how medieval European trade fairs evolved into modern financial clearing houses, discussing bills of exchange, trust networks, and maritime insurance."}], 500, False),
            ("thinking on, code", [{"role": "user", "content": "Write a Python function to solve the N-Queens problem using bitmasks and return all distinct solutions, then prove its time complexity and compare it to naive backtracking."}], 700, True),
            ("~10K-token prompt", [{"role": "user", "content": txt10k + "\n\nBased on the text above, summarize the 5 most important architectural takeaways in a numbered list with concrete technical details."}], 400, False),
            ("~18K-token prompt", [{"role": "user", "content": txt18k + "\n\nBased on both parts of the document above, synthesize a concise engineering checklist covering the top 6 critical invariants and failure modes."}], 400, False),
        ]
        # Distinct suffix on sampled long prompts so prompt cache does not hide prefill or alter comparison
        suite_s = list(suite_g[:4]) + [
            ("~10K-token prompt", [{"role": "user", "content": "[SAMPLED RUN]\n" + txt10k + "\n\nBased on the text above, summarize the 5 most important architectural takeaways in a numbered list."}], 400, False),
            ("~18K-token prompt", [{"role": "user", "content": "[SAMPLED RUN]\n" + txt18k + "\n\nBased on both parts above, synthesize an engineering checklist of the top 6 invariants."}], 400, False),
        ]

        out = {"tag": tag, "boot_s": round(boot_s, 1), "health": health, "vram_idle": vram}
        for mode, greedy, suite in [("greedy", True, suite_g), ("sampled_rp105", False, suite_s)]:
            print(f"\n--- {tag} [{mode}] ---")
            res = []
            for name, msgs, mt, th in suite:
                r = run_case(model_name, name, msgs, mt, greedy, thinking=th)
                res.append(r)
                print(f"  {name:20s} | pf={r['prompt_n']:5d} ({r['prompt_tps']:6.1f} t/s) | gen={r['gen_n']:3d} @ {r['decode_tps']:5.1f} t/s | acc={r['draft_acc']}/{r['draft_n']} ({r['acc_pct']:.1f}%)")
            sp = [r["decode_tps"] for r in res]
            sps = sorted(sp)
            summ = {"avg": round(sum(sp)/len(sp), 2), "median": sps[len(sps)//2], "floor": min(sp), "max": max(sp), "cases": res}
            out[mode] = summ
            print(f"  ==> {tag} {mode}: avg={summ['avg']:.1f}  med={summ['median']:.1f}  floor={summ['floor']:.1f}  max={summ['max']:.1f} tok/s")

        if run_vision:
            print(f"\n--- {tag} [CPU vision + quality check] ---")
            png_b64 = base64.b64encode(make_4quad_png()).decode("ascii")
            vr = run_case(
                model_name, "vision-4quad",
                [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                    {"type": "text", "text": "Name the exact color of each of the 4 quadrants (top-left, top-right, bottom-left, bottom-right) in one concise line."}
                ]}], 120, True, thinking=False
            )
            qr = run_case(
                model_name, "math-check",
                [{"role": "user", "content": "Compute 347 * 89 and also 2^15 - 1. Give exact numbers."}],
                100, True, thinking=False
            )
            vram_after = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,memory.total", "--format=csv,noheader"]
            ).decode().strip().replace("\n", " | ")
            print("  VISION:", vr["preview"])
            print("  MATH:  ", qr["preview"])
            print("  VRAM AFTER:", vram_after)
            out["vision"] = vr
            out["math"] = qr
            out["vram_after"] = vram_after

        with open(os.path.join(OUT_DIR, f"{tag}.results.json"), "w") as f:
            json.dump(out, f, indent=2)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception: pass
        f_srv.close()
        time.sleep(2.0)

if __name__ == "__main__":
    bench_model("nariq-final", "/mnt/models/strata/run/qwen4-35b-nariq/qwen4-35b-nariq.json", "qwen4-35b-a3b-nariq", run_vision=True)
    bench_model("q6k-h2h", "/mnt/models/strata/run/qwen4-35b-q6_k/qwen4-35b-q6_k.json", "qwen4-35b-a3b-q6_k", run_vision=False)
