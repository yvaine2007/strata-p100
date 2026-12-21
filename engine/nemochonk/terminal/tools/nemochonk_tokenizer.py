"""Pure-Python Tekken v15 tokenizer for Mistral 5 / NemoChonk."""

from __future__ import annotations

import base64
import json
import re
from functools import lru_cache
from pathlib import Path

import regex


class TekkenTokenizer:
    """Tekken v15 BPE tokenizer compatible with Strata's server.py tokenizer interface."""

    def __init__(self, path: str | Path):
        p = Path(path)
        if p.is_dir():
            p = p / "tekken.json"
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)

        cfg = data.get("config", {})
        self.num_special_tokens = int(cfg.get("default_num_special_tokens", 1000))
        self.vocab_size = int(cfg.get("default_vocab_size", 262144))
        if self.num_special_tokens > self.vocab_size:
            self.num_special_tokens = self.vocab_size

        pattern = cfg.get("pattern")
        if not pattern:
            pattern = (
                r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
                r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
                r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
                r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            )
        self._pat = regex.compile(pattern)

        self._id_to_bytes: list[bytes] = [b""] * self.vocab_size
        self._bytes_to_rank: dict[bytes, int] = {}
        self._special_to_id: dict[str, int] = {}
        self._control_tokens: list[str] = []

        for st in data.get("special_tokens", ()):
            rank = int(st.get("rank", -1))
            tstr = st.get("token_str", "")
            if 0 <= rank < self.vocab_size and tstr:
                self._id_to_bytes[rank] = tstr.encode("utf-8")
                self._special_to_id[tstr] = rank
                if st.get("is_control", True):
                    self._control_tokens.append(tstr)

        for entry in data.get("vocab", ()):
            rank = int(entry.get("rank", -1))
            b64 = entry.get("token_bytes", "")
            tid = self.num_special_tokens + rank
            if 0 <= rank and 0 <= tid < self.vocab_size and b64:
                raw = base64.b64decode(b64)
                self._id_to_bytes[tid] = raw
                self._bytes_to_rank[raw] = rank

        specials_sorted = sorted(self._special_to_id.keys(), key=len, reverse=True)
        self._special_re = (
            re.compile("|".join(re.escape(s) for s in specials_sorted))
            if specials_sorted
            else None
        )
        self._max_special_len = max((len(s) for s in specials_sorted), default=0)

    @property
    def control_tokens(self) -> list[str]:
        return self._control_tokens

    @property
    def max_special_len(self) -> int:
        return self._max_special_len

    def token_bytes(self, tid: int) -> bytes:
        if 0 <= tid < len(self._id_to_bytes):
            return self._id_to_bytes[tid]
        return b""

    def decode(self, ids, errors: str = "replace") -> str:
        raw = b"".join(self._id_to_bytes[t] for t in ids if 0 <= t < len(self._id_to_bytes))
        return raw.decode("utf-8", errors=errors)

    @lru_cache(maxsize=65536)
    def _bpe_piece(self, piece: bytes) -> tuple[int, ...]:
        if not piece:
            return ()
        direct = self._bytes_to_rank.get(piece)
        if direct is not None:
            return (self.num_special_tokens + direct,)

        parts = [piece[i : i + 1] for i in range(len(piece))]
        b2r = self._bytes_to_rank
        inf = 1 << 30
        ranks = [b2r.get(parts[i] + parts[i + 1], inf) for i in range(len(parts) - 1)]

        while len(parts) > 1:
            best_rank = min(ranks)
            if best_rank == inf:
                break
            idx = ranks.index(best_rank)
            parts[idx] = parts[idx] + parts[idx + 1]
            del parts[idx + 1]
            del ranks[idx]
            if idx > 0:
                ranks[idx - 1] = b2r.get(parts[idx - 1] + parts[idx], inf)
            if idx < len(parts) - 1:
                ranks[idx] = b2r.get(parts[idx] + parts[idx + 1], inf)

        out: list[int] = []
        base = self.num_special_tokens
        for p in parts:
            r = b2r.get(p)
            if r is not None:
                out.append(base + r)
            else:
                for b in p:
                    r1 = b2r.get(bytes((b,)))
                    out.append(base + r1 if r1 is not None else 0)
        return tuple(out)

    def _encode_plain(self, text: str, out: list[int]) -> None:
        if not text:
            return
        for m in self._pat.finditer(text):
            out.extend(self._bpe_piece(m.group(0).encode("utf-8")))

    def encode_marked(self, text: str, parse_special: bool = False, plain=()) -> tuple[list[int], list[tuple[int, int]]]:
        out: list[int] = []
        marks: list[tuple[int, int]] = []
        if not text:
            return out, marks

        if not parse_special or self._special_re is None:
            self._encode_plain(text, out)
            return out, marks

        # Split text into non-plain and plain spans so specials inside plain are never parsed.
        spans: list[tuple[int, int, bool]] = []
        pos = 0
        for a, b in sorted(plain):
            a = max(pos, min(a, len(text)))
            b = max(a, min(b, len(text)))
            if a > pos:
                spans.append((pos, a, False))
            if b > a:
                spans.append((a, b, True))
            pos = b
        if pos < len(text):
            spans.append((pos, len(text), False))

        for start, end, is_plain in spans:
            seg = text[start:end]
            if is_plain:
                self._encode_plain(seg, out)
                continue
            cur = 0
            for m in self._special_re.finditer(seg):
                if m.start() > cur:
                    self._encode_plain(seg[cur : m.start()], out)
                out.append(self._special_to_id[m.group(0)])
                marks.append((start + m.end(), len(out)))
                cur = m.end()
            if cur < len(seg):
                self._encode_plain(seg[cur:], out)

        return out, marks

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        return self.encode_marked(text, parse_special=parse_special, plain=plain)[0]
