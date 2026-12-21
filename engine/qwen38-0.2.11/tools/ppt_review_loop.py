"""A model writes the Romanian python-pptx deck (ppt_compare.py's prompt, CMP_PPT picks it), then reviews its own
result before delivering: each round the script is run; an error goes back as text, a working deck goes back as one
screenshot per slide (ppt_compare.py's Pillow renderer: an approximation, no LibreOffice here) plus the slides' text,
and the model either sends a revised complete script or answers GATA.  Up to ROUNDS reviews (CMP_ROUNDS, default 3).
Every round's script, deck and screenshots are kept in OUTDIR/roundN; the delivered deck is OUTDIR/final.pptx.
Usage: ppt_review_loop.py OUTDIR MODEL."""
import base64
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "ppt_compare.py").read_text().split("out = Path(sys.argv[1])")[0]
exec(compile(src, str(HERE / "ppt_compare.py"), "exec"))   # PROMPT, URL, KEY, LIB, render_slide, slide_text, Presentation

ROUNDS = int(os.environ.get("CMP_ROUNDS", "3"))
REVIEW = ("Am rulat scriptul. Mai jos sunt capturile de ecran ale celor {n} slide-uri (o randare aproximativă a fișierului) "
          "și textul lor. Verifică-le cu atenție înainte de a livra: text care iese din slide, se suprapune sau e greu de "
          "citit, aliniere și design, consecvența între slide-uri, corectitudinea informațiilor despre Cluj-Napoca și a "
          "limbii române. Dacă e nevoie de îmbunătățiri, trimite scriptul complet revizuit într-un singur bloc de cod "
          "```python. Dacă rezultatul este bun și nu mai e nimic de corectat, răspunde doar cu: GATA.\n\nTextul "
          "slide-urilor:\n{text}")
FIX = ("Am rulat scriptul și a dat eroare:\n{err}\nCorectează-l și trimite scriptul complet într-un singur bloc de cod "
       "```python.")


def chat(model, messages):
    body = {"model": model, "max_tokens": 16000, "messages": messages, "chat_template_kwargs": {"enable_thinking": True}}
    r = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(r, timeout=7200).read())
    return time.time() - t0, d.get("timings", {}), d["choices"][0]["message"].get("content") or ""


def run_script(code, work):
    work.mkdir(parents=True, exist_ok=True)
    (work / "make.py").write_text(code)
    (work / "slide.pptx").unlink(missing_ok=True)
    p = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(LIB)!r}); "
                        "exec(compile(open('make.py', encoding='utf-8').read(), 'make.py', 'exec'))"],
                       cwd=work, capture_output=True, text=True, timeout=60)
    ok = p.returncode == 0 and (work / "slide.pptx").exists()
    return ok, "\n".join((p.stderr.strip().splitlines() or ["(no output)"])[-6:])


def screenshots(pptx, work):
    prs = Presentation(str(pptx))
    parts = []
    for i, sl in enumerate(prs.slides, 1):
        img = render_slide(prs, sl)
        img.save(work / f"slide{i}.png")
        small = img.resize((1024, int(img.height * 1024 / img.width)))
        buf = io.BytesIO()
        small.save(buf, "PNG")
        parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}})
    return len(prs.slides), parts


out, model = Path(sys.argv[1]), sys.argv[2]
out.mkdir(parents=True, exist_ok=True)
messages = [{"role": "user", "content": PROMPT}]
last_ok = None
log = []
for rnd in range(0, ROUNDS + 1):
    dt, t, reply = chat(model, messages)
    messages.append({"role": "assistant", "content": reply})
    work = out / f"round{rnd}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "reply.md").write_text(reply)
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", reply, re.S)
    if not blocks:
        done = "GATA" in reply.upper()
        print(f"  round {rnd}: {dt:.0f} s, {t.get('predicted_n')} tokens; {'GATA (delivered)' if done else 'no code, no GATA'}", flush=True)
        log.append({"round": rnd, "seconds": dt, "result": "GATA" if done else "no code"})
        break
    ok, err = run_script(blocks[-1], work)
    if not ok:
        print(f"  round {rnd}: {dt:.0f} s, {t.get('predicted_n')} tokens; script FAILED: {err.splitlines()[-1][:160]}", flush=True)
        log.append({"round": rnd, "seconds": dt, "result": "failed", "error": err.splitlines()[-1][:300]})
        if rnd == ROUNDS:
            break
        messages.append({"role": "user", "content": FIX.format(err=err)})
        continue
    (work / "slide.pptx").replace(work / "deck.pptx")
    last_ok = work / "deck.pptx"
    n, parts, notes = slide_text(last_ok)
    text = "\n".join(parts)
    (work / "deck.txt").write_text(text + "\n\nNOTES:\n" + notes)
    render(last_ok, work / "deck.png")
    print(f"  round {rnd}: {dt:.0f} s, {t.get('predicted_n')} tokens; script ran, {n} slide(s); sending screenshots", flush=True)
    log.append({"round": rnd, "seconds": dt, "result": "ran", "slides": n})
    if rnd == ROUNDS:
        break
    n, imgs = screenshots(last_ok, work)
    messages.append({"role": "user", "content": [{"type": "text", "text": REVIEW.format(n=n, text=text)}] + imgs})
if last_ok:
    (out / "final.pptx").write_bytes(last_ok.read_bytes())
    render(out / "final.pptx", out / "final.png")
(out / "log.json").write_text(json.dumps(log, indent=1))
print(f"  delivered: {last_ok if last_ok else 'nothing (no working deck)'}", flush=True)
print("ALLDONE", flush=True)
