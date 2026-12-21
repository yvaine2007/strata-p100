#!/usr/bin/env python3
"""Generate a compact 65,536-token Tekken v15 draft vocabulary shortlist for lossless speculative drafting."""
import argparse
import base64
import json
import struct
from pathlib import Path


def is_ascii_or_common_utf8(tok_bytes: bytes) -> bool:
    try:
        s = tok_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return False
    for ch in s:
        o = ord(ch)
        if o < 0x80:
            continue
        # Latin-1 Supplement / Latin Extended-A / General Punctuation / Arrows / Math / Box Drawing
        if (0x00A0 <= o <= 0x024F) or (0x2000 <= o <= 0x27BF):
            continue
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekken", required=True, help="Path to tekken.json")
    ap.add_argument("--out", required=True, help="Output binary shortlist path")
    ap.add_argument("--size", type=int, default=65536, help="Target shortlist size")
    args = ap.parse_args()

    data = json.loads(Path(args.tekken).read_text())
    cfg = data.get("config", {})
    n_special = int(cfg.get("default_num_special_tokens", 1000))
    vocab = data["vocab"]

    selected = set(range(n_special))
    # First 256 BPE tokens are single bytes
    for r in range(min(256, len(vocab))):
        selected.add(n_special + r)

    # Next, include top-frequency ranks unconditionally (covers most frequent multilingual + code)
    top_uncond = min(len(vocab), args.size // 2)
    for r in range(top_uncond):
        selected.add(n_special + r)

    # Fill remaining budget with ASCII / Latin / punctuation / math / code tokens in rank order
    for r, entry in enumerate(vocab):
        if len(selected) >= args.size:
            break
        tid = n_special + r
        if tid in selected:
            continue
        raw = base64.b64decode(entry["token_bytes"])
        if is_ascii_or_common_utf8(raw):
            selected.add(tid)

    # If still under budget, fill by rank order
    for r in range(len(vocab)):
        if len(selected) >= args.size:
            break
        selected.add(n_special + r)

    ids = sorted(selected)[: args.size]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<I", len(ids)))
        f.write(struct.pack(f"<{len(ids)}I", *ids))
    print(f"Wrote {len(ids)} draft vocab IDs to {out_path} ({out_path.stat().st_size} bytes), max_id={ids[-1]}")


if __name__ == "__main__":
    main()
