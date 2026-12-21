"""The speed floor of a Strata model through its server (port 8095), every request sampled at the model card's defaults
(as chat apps send them): a fresh server, then a first answer (code), code, prose, thinking on, ~10K and ~18K-token
prompts.  Usage: floor.py CONFIG LABEL [ENV=VALUE ...] [--ARG=VALUE ...]  (an --ARG replaces the config's value or is
added; ENV goes to the server and engine besides the config's own env).  The logs (LABEL.engine.log, LABEL.server.log)
and the config used go to $FLOOR_DIR (default /tmp/strata-floor).  Stop strata.service first: one model fits the P100."""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path.home() / "Strata"
OUT = Path(os.environ.get("FLOOR_DIR", "/tmp/strata-floor"))
OUT.mkdir(parents=True, exist_ok=True)
PORT = 8095
cfg_path, label = Path(sys.argv[1]), sys.argv[2]
env_over = dict(a.split("=", 1) for a in sys.argv[3:] if not a.startswith("--"))
arg_over = [a[2:].split("=", 1) for a in sys.argv[3:] if a.startswith("--")]
# smart's llama-swap entry sets these for its engine (the config does not have them)
SMART_ENV = {"STRATA_ADAPT_OVERLAP": "1", "STRATA_ADAPT_OVERLAP_RESIDENT": "1", "STRATA_EXCHANGE_ROTATE": "1",
             "STRATA_DENSE_F32": "1"}
DOCS = "".join((ROOT / "docs" / f).read_text() for f in ("DETAILS.md", "TERMINAL.md"))
FLOOR = [
    ("first answer, code", "Write a Python module with a class LRUCache (get, put, capacity, O(1) operations) and pytest tests for it.", False, 500),
    ("code", "Write a Rust function that parses an INI file into a HashMap<String, HashMap<String, String>>, with error handling and two unit tests.", False, 500),
    ("prose", "Write a 700-word short story about a lighthouse keeper who finds a message in a bottle.", False, 500),
    ("thinking on, code", "Write a Python function that returns the longest palindromic substring, then test it on three inputs.", True, 700),
    ("~10K-token prompt", f"Here is a document:\n\n{DOCS[:30000]}\n\nSummarize what this document says about decode speed, in 8 bullet points.", False, 400),
    ("~18K-token prompt", f"Here is a document:\n\n{DOCS[:56000]}\n\nList every environment variable this document mentions and what each does.", False, 400),
]


def health():
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).status == 200
    except Exception:   # noqa: BLE001
        return False


def ask(text, think, mx):
    body = {"model": "m", "max_tokens": mx, "messages": [{"role": "user", "content": text}],
            "chat_template_kwargs": {"enable_thinking": think}}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(r, timeout=3600).read())
    return d.get("timings", {}), d["choices"][0]["message"]


cfg = json.loads(cfg_path.read_text())
args = list(cfg["args"])
for k, v in arg_over:
    k = "--" + k
    if k in args and v != "":
        args[args.index(k) + 1] = v
    elif k in args:
        pass
    else:
        args += [k] + ([v] if v != "" else [])
cfg["args"] = args
cfg["env"] = {**(cfg.get("env") or {}), **env_over}
cfg["log"] = str(OUT / f"{label}.engine.log")
cp = OUT / f"{label}.json"
cp.write_text(json.dumps(cfg, indent=1))
smart = any(k in cfg_path.name for k in ("unsloth", "q38", "smart"))
env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", **(SMART_ENV if smart else {}), **env_over}
drop = str(Path.home() / ".local/bin/strata-drop-cache")
subprocess.run(["sh", drop])
p = subprocess.Popen([str(ROOT / ".venv/bin/python"), str(ROOT / "serve/server.py"), "--engine", "strata", "--config", str(cp),
                      "--port", str(PORT)], cwd=ROOT, stdout=open(OUT / f"{label}.server.log", "w"),
                     stderr=subprocess.STDOUT, env=env)
t0 = time.time()
try:
    while not health():
        if p.poll() is not None:
            raise SystemExit(f"{label}: the server stopped while loading")
        # keep the model files out of the page cache while the engine loads (a full cache next to DeepSeek's 113 GB
        # of locked RAM means constant reclaim, and systemd-oomd kills the unit for the memory pressure); not for
        # smart, whose PLE table is read through the cache
        if not smart:
            subprocess.run(["sh", drop])
        time.sleep(2)
    print(f"##### {label}: ready in {time.time() - t0:.0f} s", flush=True)
    speeds = []
    for name, text, think, mx in FLOOR:
        t, msg = ask(text, think, mx)
        sp = t.get("predicted_per_second") or 0
        speeds.append(sp)
        print(f"  {name:20s}: prompt {t.get('prompt_n')} at {t.get('prompt_per_second')} tok/s; answer {t.get('predicted_n')} "
              f"at {sp} tok/s, drafts {t.get('draft_n_accepted')} of {t.get('draft_n')} kept", flush=True)
    print(f"FLOOR {label}: {min(speeds):.1f} tok/s", flush=True)
finally:
    p.terminate()
    try:
        p.wait(timeout=120)
    except subprocess.TimeoutExpired:
        p.kill()
