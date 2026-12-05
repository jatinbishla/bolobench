"""Word-level language tagger for code-switch scoring.

Heuristic, documented in docs/metrics.md:
  - digits                                  -> "num" (neutral; ignored when locating switches)
  - Devanagari token in the loanword list   -> "en"  (an English word written in Devanagari)
  - any other Devanagari token              -> "hi"
  - Latin token in the romanised-Hindi list -> "hi"
  - any other Latin token                   -> "en"
No context model: ambiguous words (to, do, me, ...) always tag as English. Good enough for locating switch points;
not a language-ID system.
"""

from __future__ import annotations

from bench.lexicon import HINDI_ROMAN, LOANWORDS_DEV
from bench.textnorm import has_devanagari

HI, EN, NUM = "hi", "en", "num"


def tag_token(tok: str) -> str:
    """Tag one RAW-normalised token (before canonicalisation)."""
    if any(c.isdigit() for c in tok):
        return NUM
    if has_devanagari(tok):
        return EN if tok in LOANWORDS_DEV else HI
    return HI if tok in HINDI_ROMAN else EN


def tag_tokens(toks: list[str]) -> list[str]:
    return [tag_token(t) for t in toks]


def switch_pairs(tags: list[str]) -> list[tuple[int, int]]:
    """(left, right) token indices on either side of each language switch."""
    pairs: list[tuple[int, int]] = []
    prev_idx: int | None = None
    for i, t in enumerate(tags):
        if t == NUM:
            continue
        if prev_idx is not None and tags[prev_idx] != t:
            pairs.append((prev_idx, i))
        prev_idx = i
    return pairs


def switch_window(tags: list[str], radius: int = 2) -> set[int]:
    """Token indices within `radius` words of a switch boundary.

    A boundary sits between tokens l and r. Token j is in the window when |j - boundary| <= radius, with the boundary
    at l + 0.5 for adjacent tokens. With radius 2 and l, r adjacent this gives l-1 .. r+1 (four words); when num
    tokens sit between l and r they are inside the window too.
    """
    window: set[int] = set()
    n = len(tags)
    for left, right in switch_pairs(tags):
        lo = max(0, left - (radius - 1))
        hi = min(n - 1, right + (radius - 1))
        window.update(range(lo, hi + 1))
    return window
