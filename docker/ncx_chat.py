#!/usr/bin/env python3
"""ncx_chat.py — readable chat over the ncx (NemoChonk) engine.

The `ncx` binary is a token-id compute engine: it neither tokenizes nor
detokenizes. This wrapper closes that gap. It

  1. renders the model's chat template (Mistral-style: <s> … [INST]…[/INST] …),
  2. encodes the prompt to token ids with the HuggingFace `tokenizers` library
     (tokenizer/tokenizer.json — the canonical HF format shipped with the pack),
  3. drives `ncx --serve` (a persistent stdin/stdout GEN/DONE line protocol, so
     the 35 GB model loads ONCE and every later turn is fast),
  4. collects the generated token ids and decodes them back to text.

Only the pure-Python `tokenizers` package is required (no torch/transformers).

Usage
-----
  # interactive REPL (multi-turn; ncx reuses the conversation prefix)
  python3 ncx_chat.py --model /path/NemoChonk.strata --tokenizer /path/tokenizer

  # one-shot
  python3 ncx_chat.py --model PACK --tokenizer TOKDIR --prompt "Hello, who are you?"

  # sampling instead of greedy
  python3 ncx_chat.py ... --temp 0.7 --min-p 0.05 --top-k 40

  # custom system prompt / reasoning effort
  python3 ncx_chat.py ... --system "Answer tersely." --reasoning-effort low

In the REPL: type a message and press Enter. `/reset` clears the conversation,
`/quit` (or Ctrl-D) exits.
"""
import argparse
import os
import subprocess
import sys

# ---------------------------------------------------------------------------
# Chat template — a faithful, text-only mirror of tokenizer/chat_template.jinja.
# Special-token ids (from tokenizer.json added_tokens):
#   <unk>=0  <s>=1  </s>=2(eos)  [INST]=3  [/INST]=4  [IMG]=10  <pad>=11
#   [SYSTEM_PROMPT]=17  [/SYSTEM_PROMPT]=18  [THINK]=34  [/THINK]=35
#   [MODEL_SETTINGS]=36  [/MODEL_SETTINGS]=37
# ---------------------------------------------------------------------------
BOS = "<s>"
EOS = "</s>"
EOS_ID = 2  # ncx stops generation when it samples token id 2


def _content_text(content):
    """Flatten a message content (str or list of parts) to plain text."""
    if isinstance(content, str):
        return content
    out = []
    for part in content or []:
        if isinstance(part, dict) and part.get("type") == "text":
            out.append(part.get("text", ""))
    return "".join(out)


def render_chat(messages, reasoning_effort="high"):
    """Render `messages` (list of {role, content}) into the model's prompt string.

    Mirrors chat_template.jinja for the text-only case (no tools / images).
    The returned string already begins with the bos token; encode it with
    add_special_tokens=False so the bos is not added twice.
    """
    parts = [BOS]

    system_text = ""
    for m in messages:
        if m.get("role") == "system":
            system_text += _content_text(m.get("content"))
    if system_text:
        parts.append("[SYSTEM_PROMPT]" + system_text + "[/SYSTEM_PROMPT]")

    if reasoning_effort:
        parts.append('[MODEL_SETTINGS]{"reasoning_effort": "%s"}[/MODEL_SETTINGS]'
                     % reasoning_effort)

    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        if role == "user":
            parts.append("[INST]" + _content_text(m.get("content")) + "[/INST]")
        elif role == "assistant":
            body = ""
            reasoning = m.get("reasoning") or m.get("reasoning_content")
            if reasoning:
                body += "[THINK]" + reasoning + "[/THINK]"
            body += m.get("content", "") or ""
            parts.append(body + EOS)
        # role == "tool" and images are out of scope for this wrapper.
    return "".join(parts)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
def load_tokenizer(tok_path):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        sys.exit("ERROR: the `tokenizers` package is missing.\n"
                 "  Install it with:  pip install tokenizers\n"
                 "  (or in the engine venv:  /opt/strata/.venv/bin/pip install tokenizers)")
    if os.path.isdir(tok_path):
        tok_path = os.path.join(tok_path, "tokenizer.json")
    if not os.path.exists(tok_path):
        sys.exit("ERROR: tokenizer.json not found at %s" % tok_path)
    return Tokenizer.from_file(tok_path)


# ---------------------------------------------------------------------------
# ncx --serve client
# ---------------------------------------------------------------------------
class NcxServe:
    def __init__(self, ncx, model, ctx=8192, extra_args=None):
        self.proc = None
        cmd = [ncx, "serve", "--model", model, "--ctx", str(ctx)]
        if extra_args:
            cmd += extra_args
        self.cmd = cmd

    def start(self, verbose=True):
        if verbose:
            print("[ncx_chat] starting engine (this loads ~35 GB, may take ~2 min):",
                  file=sys.stderr)
            print("[ncx_chat]   " + " ".join(self.cmd), file=sys.stderr)
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,  # engine logs go to the terminal
            text=True,
            bufsize=1,  # line buffered
        )
        # Wait for the READY line (INFO ... then READY <max_ctx> stop hold).
        while True:
            line = self.proc.stdout.readline()
            if not line:
                sys.exit("ERROR: ncx exited before READY (is --model/--ctx correct?)")
            line = line.rstrip("\n")
            if line.startswith("READY"):
                if verbose:
                    print("[ncx_chat] engine ready: %s" % line, file=sys.stderr)
                return
            if verbose and line.startswith("INFO"):
                print("[ncx_chat] %s" % line, file=sys.stderr)

    def generate(self, ids, max_new=256, temp=0.0, top_p=1.0, min_p=0.005,
                 top_k=0, seed=None, stream=True):
        """Send one GEN request; yield decoded text deltas; return (ids, finish)."""
        fields = ["GEN", str(max_new)]
        if temp:
            fields.append("temperature=%g" % temp)
        if top_p != 1.0:
            fields.append("top_p=%g" % top_p)
        if min_p:
            fields.append("min_p=%g" % min_p)
        if top_k:
            fields.append("top_k=%d" % top_k)
        if seed is not None:
            fields.append("seed=%d" % seed)
        fields.append(",".join(str(i) for i in ids))
        self.proc.stdin.write(" ".join(fields) + "\n")
        self.proc.stdin.flush()

        out_ids = []
        finish = "?"
        prev_text = ""
        for line in self.proc.stdout:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("T "):
                tid = int(line.split()[1])
                out_ids.append(tid)  # collect eos too; strip it below so the stream stays in sync with DONE
                if stream and tid != EOS_ID:
                    cur = self._decode(out_ids)
                    if cur.startswith(prev_text):
                        sys.stdout.write(cur[len(prev_text):])
                        sys.stdout.flush()
                        prev_text = cur
                    else:  # rare: appending changed earlier bytes; reprint
                        sys.stdout.write("\r" + " " * (len(prev_text) + 4) + "\r")
                        sys.stdout.write(cur)
                        sys.stdout.flush()
                        prev_text = cur
            elif line.startswith("DONE"):
                f = line.split()
                # DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> ...
                if len(f) >= 5:
                    finish = f[5]
                break
            elif line.startswith("ERR"):
                sys.exit("ERROR from engine: %s" % line)
            # RESUME / PP lines are informational; ignore.
        # The engine prints T <eos> right before DONE when it stops at eos; drop it.
        while out_ids and out_ids[-1] == EOS_ID:
            out_ids.pop()
        if stream:
            sys.stdout.write("\n")
            sys.stdout.flush()
        return out_ids, finish

    def _decode(self, ids):
        # decode() strips special tokens (<s>, </s>, [INST], …) to "".
        return self.tok.decode(ids)

    def stop(self):
        if self.proc and self.proc.stdin:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
            except Exception:
                pass
        if self.proc:
            try:
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Readable chat over the ncx engine.")
    ap.add_argument("--model", required=True, help="path to the .strata pack")
    ap.add_argument("--tokenizer", required=True,
                    help="dir containing tokenizer.json, or the tokenizer.json path")
    ap.add_argument("--ncx", default="./ncx", help="ncx binary (default ./ncx)")
    ap.add_argument("--ctx", type=int, default=8192, help="context length (default 8192)")
    ap.add_argument("--system", default=None, help="system prompt")
    ap.add_argument("--reasoning-effort", default="high",
                    help="reasoning_effort for [MODEL_SETTINGS] (high/low/none; default high)")
    ap.add_argument("--max-new", type=int, default=256, help="max tokens to generate")
    ap.add_argument("--temp", type=float, default=0.0, help="sampling temp (0=greedy)")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--min-p", type=float, default=0.005)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--prompt", default=None, help="one-shot prompt (no REPL)")
    ap.add_argument("--no-stream", action="store_true", help="print text only at the end")
    ap.add_argument("extra", nargs=argparse.REMAINDER,
                    help="extra args passed to ncx --serve (after --)")
    args = ap.parse_args()

    tok = load_tokenizer(args.tokenizer)
    eff = None if args.reasoning_effort in ("none", "", "None") else args.reasoning_effort

    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    engine = NcxServe(args.ncx, args.model, args.ctx, extra_args=args.extra)
    engine.start()
    engine.tok = tok

    def ask(user_text):
        messages.append({"role": "user", "content": user_text})
        prompt = render_chat(messages, reasoning_effort=eff)
        ids = tok.encode(prompt, add_special_tokens=False).ids
        print("\033[36massistant>\033[0m ", end="", flush=True)
        out_ids, finish = engine.generate(
            ids, max_new=args.max_new, temp=args.temp, top_p=args.top_p,
            min_p=args.min_p, top_k=args.top_k, seed=args.seed,
            stream=not args.no_stream)
        text = tok.decode(out_ids)
        if args.no_stream:
            print(text)
        messages.append({"role": "assistant", "content": text})
        if finish not in ("length", "stop"):
            print("[ncx_chat] finish=%s (%d tokens)" % (finish, len(out_ids)),
                  file=sys.stderr)

    try:
        if args.prompt is not None:
            ask(args.prompt)
        else:
            print("[ncx_chat] interactive — type a message, /reset or /quit to exit.\n",
                  file=sys.stderr)
            while True:
                try:
                    line = input("\033[32myou>\033[0m ")
                except (EOFError, KeyboardInterrupt):
                    break
                line = line.strip()
                if not line:
                    continue
                if line in ("/quit", "/exit", "/q"):
                    break
                if line == "/reset":
                    messages = [m for m in messages if m["role"] == "system"]
                    print("[ncx_chat] conversation cleared.", file=sys.stderr)
                    continue
                ask(line)
    finally:
        engine.stop()


if __name__ == "__main__":
    main()