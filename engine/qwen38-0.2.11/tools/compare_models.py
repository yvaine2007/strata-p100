"""Two models through the live llama-swap server (port 8080, the key in ~/Strata/strata-api-key.txt): speed on
floor.py's six prompts, then quality on twelve tasks with checkable answers (thinking on; eight with one exact answer,
four Python functions run against hidden tests in a subprocess).  Usage: compare_models.py MODEL [MODEL ...].
One JSON line per request goes to $CMP_OUT (default ~/Strata-q36/floor-results/compare.jsonl)."""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path.home() / "Strata"
URL = os.environ.get("CMP_URL", "http://127.0.0.1:8080")   # another server: CMP_URL=http://127.0.0.1:8095
KEY = (ROOT / "strata-api-key.txt").read_text().strip()
OUT = Path(os.environ.get("CMP_OUT", Path.home() / "Strata-q36/floor-results/compare.jsonl"))
DOCS = "".join((ROOT / "docs" / f).read_text() for f in ("DETAILS.md", "TERMINAL.md"))
SPEED = [
    ("first answer, code", "Write a Python module with a class LRUCache (get, put, capacity, O(1) operations) and pytest tests for it.", False, 500),
    ("code", "Write a Rust function that parses an INI file into a HashMap<String, HashMap<String, String>>, with error handling and two unit tests.", False, 500),
    ("prose", "Write a 700-word short story about a lighthouse keeper who finds a message in a bottle.", False, 500),
    ("thinking on, code", "Write a Python function that returns the longest palindromic substring, then test it on three inputs.", True, 700),
    ("~10K-token prompt", f"Here is a document:\n\n{DOCS[:30000]}\n\nSummarize what this document says about decode speed, in 8 bullet points.", False, 400),
    ("~18K-token prompt", f"Here is a document:\n\n{DOCS[:56000]}\n\nList every environment variable this document mentions and what each does.", False, 400),
]
FMT = "\n\nEnd your reply with a last line of the form: FINAL ANSWER: <answer>"
EXACT = [
    ("trip minutes", "A train leaves at 9:40 and arrives at 13:15 the same day. How many minutes does the trip take?", ["215"]),
    ("sisters", "Sally has 3 brothers. Each of her brothers has 2 sisters. How many sisters does Sally have?", ["1", "one"]),
    ("weekday", "Today is Wednesday. What day of the week will it be 100 days from today?", ["friday"]),
    ("letter count", "How many times does the letter r appear in the words 'strawberry raspberry'?", ["6", "six"]),
    ("prime sum", "What is the sum of all prime numbers less than 50?", ["328"]),
    ("bat and ball", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost?", ["5", "five"]),
    ("element 74", "Which chemical element has atomic number 74? Answer with its English name.", ["tungsten", "wolfram"]),
    ("power mod", "What is 2^20 mod 1000?", ["576"]),
]
CODE = [
    ("roman_to_int", "Write a Python function roman_to_int(s: str) -> int that converts a Roman numeral (I..MMMCMXCIX) to an integer.",
     "assert roman_to_int('III') == 3\nassert roman_to_int('LVIII') == 58\nassert roman_to_int('MCMXCIV') == 1994\n"
     "assert roman_to_int('MMMCMXCIX') == 3999\nassert roman_to_int('XLIV') == 44\nassert roman_to_int('CDXC') == 490\n"),
    ("merge_intervals", "Write a Python function merge_intervals(intervals: list[list[int]]) -> list[list[int]] that merges overlapping "
     "(or touching) closed intervals and returns them sorted by start.",
     "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
     "assert merge_intervals([]) == []\nassert merge_intervals([[5,7],[1,2],[2,3]]) == [[1,3],[5,7]]\nassert merge_intervals([[1,10],[2,3],[4,5]]) == [[1,10]]\n"),
    ("is_valid_ipv4", "Write a Python function is_valid_ipv4(s: str) -> bool: True only for four decimal numbers 0-255 joined by dots, "
     "with no leading zeros (except '0' itself), no spaces and no signs.",
     "assert is_valid_ipv4('192.168.0.1')\nassert is_valid_ipv4('0.0.0.0')\nassert is_valid_ipv4('255.255.255.255')\n"
     "assert not is_valid_ipv4('256.1.1.1')\nassert not is_valid_ipv4('01.2.3.4')\nassert not is_valid_ipv4('1.2.3')\n"
     "assert not is_valid_ipv4('1.2.3.4.5')\nassert not is_valid_ipv4('1.2.3.a')\nassert not is_valid_ipv4(' 1.2.3.4')\n"
     "assert not is_valid_ipv4('+1.2.3.4')\nassert not is_valid_ipv4('1..3.4')\n"),
    ("spiral_order", "Write a Python function spiral_order(matrix: list[list[int]]) -> list[int] that returns the elements of a "
     "rectangular matrix in clockwise spiral order starting at the top-left.",
     "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]\n"
     "assert spiral_order([]) == []\nassert spiral_order([[1]]) == [1]\nassert spiral_order([[1],[2],[3]]) == [1,2,3]\nassert spiral_order([[1,2,3]]) == [1,2,3]\n"),
]


def ask(model, text, think, mx):
    body = {"model": model, "max_tokens": mx, "messages": [{"role": "user", "content": text}],
            "chat_template_kwargs": {"enable_thinking": think}}
    r = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(r, timeout=7200).read())
    return time.time() - t0, d.get("timings", {}), d["choices"][0]["message"]


def final_answer(text):
    m = re.findall(r"FINAL ANSWER:\s*(.+)", text or "", re.I)
    return re.sub(r"[*`$.\s]+$", "", re.sub(r"^[*`$\s]+", "", m[-1])).strip().lower() if m else ""


def code_ok(text, name, tests):
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", text or "", re.S)
    src = next((b for b in reversed(blocks) if f"def {name}" in b), None)
    if src is None:
        return False, "no code block"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "t.py"
        f.write_text(src + "\n\n" + tests)
        try:
            p = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    return p.returncode == 0, (p.stderr.strip().splitlines() or [""])[-1][:120]


def log(rec):
    with OUT.open("a") as f:
        f.write(json.dumps(rec) + "\n")


for model in sys.argv[1:]:
    print(f"##### {model}", flush=True)
    ask(model, "Say OK.", False, 8)   # load / switch to it first
    sp = []
    for name, text, think, mx in SPEED:
        dt, t, msg = ask(model, text, think, mx)
        sp.append(t.get("predicted_per_second") or 0)
        log({"model": model, "kind": "speed", "case": name, "timings": t, "seconds": dt})
        print(f"  {name:20s}: prompt {t.get('prompt_n')} at {t.get('prompt_per_second')} tok/s; answer {t.get('predicted_n')} at "
              f"{t.get('predicted_per_second')} tok/s", flush=True)
    print(f"  FLOOR {model}: {min(sp):.1f} tok/s", flush=True)
    if os.environ.get("CMP_SPEED_ONLY") == "1":   # the speed part only (tuning A/B)
        continue
    score, total_s = 0, 0.0
    for name, q, ok_answers in EXACT:
        dt, t, msg = ask(model, q + FMT, True, 6000)
        a = final_answer(msg.get("content"))
        ok = a in ok_answers or any(re.fullmatch(rf"{re.escape(o)}\b.*", a) for o in ok_answers)
        score += ok
        total_s += dt
        log({"model": model, "kind": "exact", "case": name, "answer": a, "ok": ok, "seconds": dt, "timings": t,
             "reasoning_chars": len(msg.get("reasoning_content") or "")})
        print(f"  {'PASS' if ok else 'FAIL'} {name:14s} answer {a!r:16s} {dt:6.1f} s, {t.get('predicted_n')} tokens", flush=True)
    for name, q, tests in CODE:
        dt, t, msg = ask(model, q + " Reply with the function in one ```python code block.", True, 8000)
        ok, why = code_ok(msg.get("content"), name, tests)
        score += ok
        total_s += dt
        log({"model": model, "kind": "code", "case": name, "ok": ok, "why": why, "seconds": dt, "timings": t,
             "reasoning_chars": len(msg.get("reasoning_content") or "")})
        print(f"  {'PASS' if ok else 'FAIL'} {name:14s} {why[:40]!r:42s} {dt:6.1f} s, {t.get('predicted_n')} tokens", flush=True)
    print(f"  QUALITY {model}: {score} of {len(EXACT) + len(CODE)} in {total_s:.0f} s", flush=True)
print("ALLDONE", flush=True)
