"""Metrics: WER, CER, MER, switch-point error, per-language-span error, entity/number error.

All corpus-level numbers are sum(errors) / sum(reference units), never an average of per-utterance rates.
Definitions are in docs/metrics.md.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from bench.langtag import HI, NUM, switch_window, tag_tokens
from bench.lexicon import NUMBER_WORDS
from bench.textnorm import canon_word, normalise_raw, script_of, skeleton

MATCH, SUB, DEL, INS = "match", "sub", "del", "ins"


@dataclass
class Op:
    kind: str
    ref_idx: int  # index into ref; for INS, the index of the next ref token (clamped to last)
    hyp_idx: int | None = None


def align(ref: list[str], hyp: list[str]) -> list[Op]:
    """Levenshtein alignment (unit costs). Ties prefer match/sub, then deletion, then insertion."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j - 1] + cost, d[i - 1][j] + 1, d[i][j - 1] + 1)
    ops: list[Op] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(Op(MATCH if ref[i - 1] == hyp[j - 1] else SUB, i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(Op(DEL, i - 1))
            i -= 1
        else:
            ops.append(Op(INS, min(i, max(n - 1, 0)), j - 1))
            j -= 1
    ops.reverse()
    return ops


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    return sum(1 for o in align(ref, hyp) if o.kind != MATCH)


def _rate(errors: int, total: int) -> float:
    if total == 0:
        return 0.0 if errors == 0 else float("inf")
    return errors / total


def wer(refs: list[str], hyps: list[str]) -> float:
    """Raw WER (script-sensitive)."""
    errs = tot = 0
    for r, h in zip(refs, hyps, strict=True):
        rt, ht = normalise_raw(r).split(), normalise_raw(h).split()
        errs += edit_distance(rt, ht)
        tot += len(rt)
    return _rate(errs, tot)


def cer(refs: list[str], hyps: list[str]) -> float:
    """Raw CER over characters (spaces removed so word-boundary variants do not dominate)."""
    errs = tot = 0
    for r, h in zip(refs, hyps, strict=True):
        rc, hc = list(normalise_raw(r).replace(" ", "")), list(normalise_raw(h).replace(" ", ""))
        errs += edit_distance(rc, hc)
        tot += len(rc)
    return _rate(errs, tot)


def _canon_tokens(text: str) -> list[str]:
    return [canon_word(w) for w in normalise_raw(text).split()]


def canon_pair(ref: str, hyp: str) -> tuple[list[str], list[str]]:
    """Canonical tokens for a (reference, hypothesis) pair.

    On top of `canon_word`, a hypothesis word that has no canonical match in the reference is replaced by a reference
    word when the two are written in DIFFERENT scripts (Devanagari vs Latin) and share a consonant skeleton of at least
    two letters. This credits "टेक्स्ट" for "text" without crediting a same-script misrecognition, and applies the
    same way to every runner. See docs/metrics.md.
    """
    rraw, hraw = normalise_raw(ref).split(), normalise_raw(hyp).split()
    rt, ht = [canon_word(w) for w in rraw], [canon_word(w) for w in hraw]
    avail: dict[str, list[int]] = {}
    for i, w in enumerate(rraw):
        sk = skeleton(w)
        if len(sk) >= 2 and script_of(w) != "num":
            avail.setdefault(sk, []).append(i)
    present = set(rt)
    for j, w in enumerate(hraw):
        if ht[j] in present or script_of(w) == "num":
            continue
        sk = skeleton(w)
        for i in avail.get(sk, []):
            if script_of(rraw[i]) != script_of(w):
                ht[j] = rt[i]
                break
    return rt, ht


def mer(refs: list[str], hyps: list[str]) -> float:
    """Mixed error rate: WER after script-insensitive canonicalisation of every word."""
    errs = tot = 0
    for r, h in zip(refs, hyps, strict=True):
        rt, ht = canon_pair(r, h)
        errs += edit_distance(rt, ht)
        tot += len(rt)
    return _rate(errs, tot)


def switch_point_error(refs: list[str], hyps: list[str], radius: int = 2) -> dict[str, float | int]:
    """Error rate over reference words within `radius` words of a Hindi<->English switch (canonical tokens)."""
    errs = tot = n_switch = 0
    for r, h in zip(refs, hyps, strict=True):
        raw = normalise_raw(r).split()
        tags = tag_tokens(raw)
        window = switch_window(tags, radius)
        n_switch += sum(1 for i in range(1, len(tags)) if tags[i] != tags[i - 1] and NUM not in (tags[i], tags[i - 1]))
        if not window:
            continue
        rt, ht = canon_pair(r, h)
        ops = align(rt, ht)
        errs += sum(1 for o in ops if o.kind != MATCH and o.ref_idx in window)
        tot += len(window)
    return {"rate": _rate(errs, tot) if tot else 0.0, "errors": errs, "ref_words": tot, "n_switches": n_switch}


def per_language_error(refs: list[str], hyps: list[str]) -> dict[str, dict[str, float | int]]:
    """Canonical-token error rate split by the reference word's language tag (hi / en / num)."""
    acc: dict[str, list[int]] = {}
    for r, h in zip(refs, hyps, strict=True):
        raw = normalise_raw(r).split()
        tags = tag_tokens(raw)
        rt, ht = canon_pair(r, h)
        ops = align(rt, ht)
        for o in ops:
            if o.kind == INS:
                tag = tags[o.ref_idx] if tags else HI
                acc.setdefault(tag, [0, 0])[0] += 1
            elif o.kind != MATCH:
                acc.setdefault(tags[o.ref_idx], [0, 0])[0] += 1
        for t in tags:
            acc.setdefault(t, [0, 0])[1] += 1
    return {t: {"rate": _rate(e, n) if n else 0.0, "errors": e, "ref_words": n} for t, (e, n) in sorted(acc.items())}


_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def extract_numbers(text: str) -> list[str]:
    """Numbers from digits and from number words (Hindi romanised and English), as digit strings."""
    out: list[str] = []
    for w in normalise_raw(text).split():
        if _NUM_RE.fullmatch(w):
            out.append(w)
        elif w in NUMBER_WORDS:
            out.append(NUMBER_WORDS[w])
        elif any(c.isdigit() for c in w):
            out.extend(_NUM_RE.findall(w))
    return out


def entity_error(
    refs: list[str], hyps: list[str], entities: list[list[str]] | None = None
) -> dict[str, float | int]:
    """Fraction of reference entities (numbers + listed names) missing from the hypothesis (multiset recall).

    Names are matched on canonical tokens, so a name written in Devanagari or romanised matches either way.
    Number words are matched as digits.
    """
    miss = tot = 0
    for idx, (r, h) in enumerate(zip(refs, hyps, strict=True)):
        ref_items = Counter(f"#{x}" for x in extract_numbers(r))
        hyp_items = Counter(f"#{x}" for x in extract_numbers(h))
        hyp_words = Counter(canon_pair(r, h)[1])
        for name in (entities[idx] if entities else []):
            key = " ".join(canon_word(w) for w in normalise_raw(name).split())
            if key:
                ref_items[key] += 1
                # a multi-word entity is present when all its canonical words occur in the hypothesis
                if key and all(hyp_words[w] > 0 for w in key.split()):
                    hyp_items[key] += 1
        for item, c in ref_items.items():
            tot += c
            miss += max(0, c - hyp_items.get(item, 0))
    return {"rate": _rate(miss, tot) if tot else 0.0, "missed": miss, "ref_entities": tot}


def compute_all(refs: list[str], hyps: list[str], entities: list[list[str]] | None = None) -> dict:
    sp = switch_point_error(refs, hyps)
    return {
        "wer": wer(refs, hyps),
        "cer": cer(refs, hyps),
        "mer": mer(refs, hyps),
        "switch_point_error": sp["rate"],
        "switch_point_detail": sp,
        "entity_error": entity_error(refs, hyps, entities),
        "per_language_error": per_language_error(refs, hyps),
        "n_utterances": len(refs),
        "ref_words": sum(len(normalise_raw(r).split()) for r in refs),
    }
