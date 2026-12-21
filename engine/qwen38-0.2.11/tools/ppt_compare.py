"""Each model writes a python-pptx script for a Romanian deck (same prompt, thinking on, through the live llama-swap
server or CMP_URL); the script runs in its own folder, the .pptx is kept as <out>/<model>.pptx with a Pillow preview
<model>.png (every slide, stacked; shapes, fills and text approximated: no LibreOffice here) and <model>.txt (the
slides' text, notes and the diacritics count).  CMP_PPT picks the prompt: transilvania (one slide, the default) or cluj
(three slides).  Usage: ppt_compare.py OUTDIR MODEL [MODEL ...]."""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

LIB = Path.home() / "Strata-q36/pptx-lib"
sys.path.insert(0, str(LIB))
from pptx import Presentation  # noqa: E402
from pptx.util import Emu  # noqa: E402

URL = os.environ.get("CMP_URL", "http://127.0.0.1:8080")   # another server: CMP_URL=http://127.0.0.1:8095
KEY = (Path.home() / "Strata/strata-api-key.txt").read_text().strip()
PROMPTS = {
    "transilvania": ("Scrie un script Python complet care folosește biblioteca python-pptx pentru a crea o prezentare "
                     "PowerPoint cu un singur slide, în limba română, și o salvează ca „slide.pptx”. Tema: „De ce să "
                     "vizitezi Transilvania”. Slide-ul trebuie să aibă un titlu, 4-5 puncte scurte și bine formulate, cu "
                     "diacritice corecte (ă, â, î, ș, ț), un design îngrijit (culori de fundal sau forme, fonturi potrivite, "
                     "aliniere bună) și note pentru prezentator. Folosește doar python-pptx (fără imagini externe). "
                     "Răspunde cu scriptul într-un singur bloc de cod ```python."),
    "cluj": ("Scrie un script Python complet care folosește biblioteca python-pptx pentru a crea o prezentare PowerPoint "
             "de exact 3 slide-uri, în limba română, despre orașul Cluj-Napoca, și o salvează ca „slide.pptx”. Slide 1: "
             "titlu și o introducere (de ce merită vizitat orașul). Slide 2: istorie și obiective turistice importante, "
             "cu nume și date concrete. Slide 3: viața culturală, universitățile, evenimentele și gastronomia, cu o scurtă "
             "concluzie. Fiecare slide are un titlu, 3-5 puncte scurte și bine formulate, diacritice corecte (ă, â, î, ș, "
             "ț), un design îngrijit și consecvent pe toate slide-urile (culori, forme, fonturi, aliniere) și note pentru "
             "prezentator. Folosește doar python-pptx (fără imagini externe). Răspunde cu scriptul într-un singur bloc de "
             "cod ```python."),
}
PROMPT = PROMPTS[os.environ.get("CMP_PPT", "transilvania")]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def ask(model):
    body = {"model": model, "max_tokens": 16000, "messages": [{"role": "user", "content": PROMPT}],
            "chat_template_kwargs": {"enable_thinking": True}}
    r = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(r, timeout=7200).read())
    return time.time() - t0, d.get("timings", {}), d["choices"][0]["message"]


def rgb(fill):
    try:
        if fill.type == 1:   # MSO_FILL.SOLID
            return "#" + str(fill.fore_color.rgb)
    except Exception:   # noqa: BLE001 - theme colours etc.
        pass
    return None


def wrap(draw, text, font, width):
    lines = []
    for para in text.split("\n"):
        cur = ""
        for w in para.split(" "):
            t = (cur + " " + w).strip()
            if draw.textlength(t, font=font) <= width or not cur:
                cur = t
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def render(pptx_path, png_path):
    """Every slide drawn, stacked top to bottom with a gap."""
    prs = Presentation(str(pptx_path))
    imgs = [render_slide(prs, sl) for sl in prs.slides]
    gap = 24
    out = Image.new("RGB", (imgs[0].width, sum(i.height for i in imgs) + gap * (len(imgs) - 1)), "white")
    y = 0
    for i in imgs:
        out.paste(i, (0, y))
        y += i.height + gap
    out.save(png_path)


def render_slide(prs, slide):
    sw, sh = prs.slide_width, prs.slide_height
    W = 1280
    k = W / sw
    H = int(sh * k)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    bg = rgb(slide.background.fill) if slide.background is not None else None
    if bg:
        d.rectangle([0, 0, W, H], fill=bg)
    for s in slide.shapes:
        if s.left is None or s.width is None:
            continue
        x0, y0 = int(s.left * k), int(s.top * k)
        x1, y1 = x0 + int(s.width * k), y0 + int(s.height * k)
        f = rgb(s.fill) if hasattr(s, "fill") else None
        if f:
            shape = getattr(getattr(s, "auto_shape_type", None), "name", "") if s.shape_type == 1 else ""
            if "ROUNDED" in str(shape):
                d.rounded_rectangle([x0, y0, x1, y1], radius=int(0.08 * min(x1 - x0, y1 - y0)), fill=f)
            elif "OVAL" in str(shape):
                d.ellipse([x0, y0, x1, y1], fill=f)
            else:
                d.rectangle([x0, y0, x1, y1], fill=f)
        if not s.has_text_frame:
            continue
        y = y0 + 6
        for p in s.text_frame.paragraphs:
            text = "".join(r.text for r in p.runs) or p.text
            if not text.strip():
                y += 10
                continue
            def style(run):   # (font, colour) of a run, falling back to the paragraph's
                size = (run.font.size if run is not None and run.font.size else p.font.size) or Emu(18 * 12700)
                bold = bool((run.font.bold if run is not None else None) or p.font.bold)
                col = None
                for fnt in ([run.font] if run is not None else []) + [p.font]:
                    try:
                        if fnt.color and fnt.color.type:
                            col = "#" + str(fnt.color.rgb)
                            break
                    except Exception:   # noqa: BLE001 - theme colours
                        pass
                return ImageFont.truetype(FONT_B if bold else FONT, max(8, int(size * k))), col or "#202020", size
            runs = [(r.text, *style(r)) for r in p.runs if r.text] or [(text, *style(None))]
            first_bold = "Bold" in runs[0][1].getname()[1]
            if (p.level or (len(s.text_frame.paragraphs) > 2 and not first_bold)) and text.lstrip()[:1] not in "•-–▪●✓":
                runs.insert(0, ("• ", runs[0][1], runs[0][2], runs[0][3]))
            # words with their run's style, wrapped to the shape's width
            toks = [(w, f, c) for t_, f, c, _ in runs for w in re.findall(r"\S+\s*", t_)]
            lh = int(max(r[3] for r in runs) * k * 1.25)
            lines, cur, cw = [], [], 0.0
            for w, f, c in toks:
                tw = d.textlength(w, font=f)
                if cur and cw + tw > max(40, x1 - x0 - 12):
                    lines.append((cur, cw))
                    cur, cw = [], 0.0
                cur.append((w, f, c))
                cw += tw
            if cur:
                lines.append((cur, cw))
            for line, lw in lines:
                x = x0 + 6 if "CENTER" not in str(p.alignment or "") else x0 + (x1 - x0 - lw) / 2
                for w, f, c in line:
                    d.text((x, y), w, font=f, fill=c)
                    x += d.textlength(w, font=f)
                y += lh
    return img


def slide_text(pptx_path):
    prs = Presentation(str(pptx_path))
    parts, notes = [], []
    for i, slide in enumerate(prs.slides, 1):
        parts.append(f"=== slide {i} ===")
        parts += [s.text_frame.text for s in slide.shapes if s.has_text_frame and s.text_frame.text.strip()]
        notes.append(f"[slide {i}] " + (slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else "(none)"))
    return len(prs.slides), parts, "\n".join(notes)


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for model in sys.argv[2:]:
    print(f"##### {model}", flush=True)
    dt, t, msg = ask(model)
    content = msg.get("content") or ""
    (out / f"{model}.reply.md").write_text(content)
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", content, re.S)
    if not blocks:
        print(f"  {model}: no code block ({dt:.0f} s)", flush=True)
        continue
    work = out / f"{model}-run"
    work.mkdir(exist_ok=True)
    (work / "make.py").write_text(blocks[-1])
    p = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(LIB)!r}); "
                        "exec(compile(open('make.py', encoding='utf-8').read(), 'make.py', 'exec'))"],
                       cwd=work, capture_output=True, text=True, timeout=60)
    ok = p.returncode == 0 and (work / "slide.pptx").exists()
    print(f"  {model}: {dt:.0f} s, {t.get('predicted_n')} tokens at {t.get('predicted_per_second')} tok/s; script "
          f"{'ran' if ok else 'FAILED: ' + (p.stderr.strip().splitlines() or ['?'])[-1][:200]}", flush=True)
    if not ok:
        continue
    (work / "slide.pptx").replace(out / f"{model}.pptx")
    n, parts, notes = slide_text(out / f"{model}.pptx")
    alltext = "\n".join(parts) + "\n" + notes
    comma = sum(alltext.count(c) for c in "șțȘȚ")
    cedilla = sum(alltext.count(c) for c in "şţŞŢ")
    other = sum(alltext.count(c) for c in "ăâîĂÂÎ")
    lookalike = sum(alltext.count(c) for c in "ǎǍãÃõÕ")   # wrong look-alikes of ă
    (out / f"{model}.txt").write_text(f"slides: {n}\n\n" + "\n---\n".join(parts) + f"\n\nNOTES:\n{notes}\n\n"
                                      f"diacritics: ș/ț (correct comma) {comma}, ş/ţ (cedilla) {cedilla}, ă/â/î {other}, "
                                      f"look-alikes ǎ/ã/õ {lookalike}\n")
    render(out / f"{model}.pptx", out / f"{model}.png")
    print(f"  {model}: {n} slide(s), ș/ț {comma}, cedilla ş/ţ {cedilla}, ă/â/î {other}, look-alikes {lookalike}; "
          f"preview {model}.png", flush=True)
print("ALLDONE", flush=True)
