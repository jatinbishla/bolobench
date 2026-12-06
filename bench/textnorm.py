"""Text normalisation for scoring. See docs/metrics.md for the rationale.

Two modes:
  raw   - NFC, lowercase, punctuation stripped, Devanagari digits -> ASCII. Script-SENSITIVE: writing a Hindi word in
          Devanagari when the reference is romanised counts as an error. Used for WER and CER.
  canon - raw, then every word is made script-insensitive: Devanagari English loanwords map to English, other
          Devanagari is transliterated to a coarse Latin form, romanised variants are unified, and a coarse phonetic
          key is applied. Used for MER, switch-point error and per-language-span error.

The transliteration and phonetic key are approximate on purpose (documented limitation): they remove most script and
spelling-variant noise but can merge a few distinct words and will miss unusual spellings.
"""

from __future__ import annotations

import re
import unicodedata

from bench.lexicon import LOANWORDS_DEV, ROMAN_VARIANTS

DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DEV_RE = re.compile(r"[ऀ-ॿ]")

# --- Devanagari -> Latin (coarse) -------------------------------------------------------------------------------
_VOWELS = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri", "ए": "e", "ऐ": "ai",
    "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
}
_MATRAS = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e", "ै": "ai",
    "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}
_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "f", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h",
}
_NUKTA = {"ड": "r", "ढ": "rh", "ज": "z", "फ": "f", "क": "k", "ख": "kh", "ग": "g"}
_HALANT, _NUKTA_CH = "्", "़"
_INHERENT = "\x00"


def devanagari_to_latin(word: str) -> str:
    """Coarse ITRANS-like transliteration with word-final schwa deletion. Non-Devanagari characters pass through."""
    word = unicodedata.normalize("NFC", word)
    out: list[str] = []
    i, n = 0, len(word)
    while i < n:
        ch = word[i]
        if ch in _CONS:
            nxt = word[i + 1] if i + 1 < n else ""
            if nxt == _NUKTA_CH:
                out.append(_NUKTA.get(ch, _CONS[ch]))
                i += 1
            else:
                out.append(_CONS[ch])
            out.append(_INHERENT)
        elif ch == _HALANT:
            if out and out[-1] == _INHERENT:
                out.pop()
        elif ch in _MATRAS:
            if out and out[-1] == _INHERENT:
                out.pop()
            out.append(_MATRAS[ch])
        elif ch in _VOWELS:
            out.append(_VOWELS[ch])
        elif ch in "ंँ":
            out.append("n")
        elif ch == "ः":
            out.append("h")
        elif ch == _NUKTA_CH:
            pass
        else:
            out.append(ch)
        i += 1
    while out and out[-1] == _INHERENT:
        out.pop()  # word-final schwa deletion
    return "".join(out).replace(_INHERENT, "a")


def phonetic_key(word: str) -> str:
    """Coarse spelling-insensitive key for a romanised word."""
    w = ROMAN_VARIANTS.get(word, word)
    w = w.replace("ph", "f").replace("w", "v").replace("z", "j")
    w = re.sub(r"(.)\1+", r"\1", w)  # collapse doubles: aa->a, ee->e, tt->t
    w = w.replace("ei", "ai").replace("ey", "ai").replace("ee", "i").replace("oo", "u")
    w = re.sub(r"a(?![iu])", "", w) or w  # drop the (often unwritten) short 'a'
    return w


def script_of(word: str) -> str:
    """'dev' for a word containing Devanagari, 'num' for one containing a digit, else 'lat'."""
    if any(c.isdigit() for c in word):
        return "num"
    return "dev" if has_devanagari(word) else "lat"


_ASPIRATES = (("chh", "C"), ("ch", "C"), ("sh", "S"), ("kh", "k"), ("gh", "g"), ("th", "t"), ("dh", "d"), ("bh", "b"),
              ("jh", "j"), ("ph", "f"))


def skeleton(word: str) -> str:
    """Consonant skeleton used ONLY to pair a word with its other-script spelling (see docs/metrics.md, R1 change).

    Devanagari is transliterated first; then English orthography is folded toward the same coarse sound classes
    (tion -> shn, ck -> k, c -> k/s, qu -> kw, x -> ks, ph -> f, w -> v, aspirates collapsed) and all vowels are dropped.
    Very lossy by design, which is why it is never used on its own: metrics only accept a match between two words
    of different scripts.
    """
    w = devanagari_to_latin(word) if has_devanagari(word) else word
    w = re.sub(r"[^a-z]", "", w.lower())
    w = re.sub(r"^wr", "r", w)  # silent w: writer
    w = re.sub(r"[st]ion", "Sn", w).replace("ck", "k").replace("qu", "kw").replace("x", "ks")
    w = re.sub(r"c(?=[eiy])", "s", w).replace("c", "k").replace("ow", "o").replace("w", "v").replace("z", "j")
    for a, b in _ASPIRATES:
        w = w.replace(a, b)
    w = re.sub(r"[aeiouy]", "", w)
    return re.sub(r"(.)\1+", r"\1", w)


def collapse_repeats(text: str, min_repeats: int = 3, max_ngram: int = 6) -> str:
    """Collapse decoder repetition loops: an n-gram (n <= max_ngram) repeated `min_repeats` or more times in a row becomes one copy.

    Greedy Whisper decoding without temperature fallback can emit hundreds of copies of one word on short or unclear
    audio. Applied to every runner's hypothesis before scoring (docs/metrics.md); ordinary doubled words are untouched.
    """
    toks = text.split()
    out: list[str] = []
    i = 0
    while i < len(toks):
        step = 1
        for n in range(1, min(max_ngram, len(toks) - i) + 1):
            gram = toks[i:i + n]
            reps = 1
            while toks[i + reps * n:i + (reps + 1) * n] == gram:
                reps += 1
            if reps >= min_repeats:
                step, gram_out = reps * n, gram
                out.extend(gram_out)
                break
        else:
            out.append(toks[i])
        i += step
    return " ".join(out)


# --- sentence-level -----------------------------------------------------------------------------------------------
def has_devanagari(s: str) -> bool:
    return bool(_DEV_RE.search(s))


def _strip_punct(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 10,000 -> 10000
    text = text.replace("-", " ").replace("_", " ").replace("/", " ")
    keep_dot = re.sub(r"(?<=\d)\.(?=\d)", "\x01", text)
    chars = []
    for c in keep_dot:
        cat = unicodedata.category(c)
        if c == "\x01":
            chars.append(".")
        elif cat[0] in "PS":
            chars.append(" ")
        else:
            chars.append(c)
    return "".join(chars)


def normalise_raw(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower().translate(DEV_DIGITS)
    text = unicodedata.normalize("NFC", _strip_punct(text))
    return " ".join(text.split())


def canon_word(word: str) -> str:
    if word in LOANWORDS_DEV:
        word = LOANWORDS_DEV[word]
    elif has_devanagari(word):
        word = devanagari_to_latin(word)
    if word.isdigit() or any(c.isdigit() for c in word):
        return word
    return phonetic_key(word)


def normalise_canon(text: str) -> str:
    return " ".join(canon_word(w) for w in normalise_raw(text).split())


def tokens(text: str, mode: str = "raw") -> list[str]:
    if mode == "raw":
        return normalise_raw(text).split()
    if mode == "canon":
        return normalise_canon(text).split()
    raise ValueError(f"unknown mode: {mode}")
