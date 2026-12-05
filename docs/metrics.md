# Metrics and normalisation

All code is in `bench/` (`textnorm.py`, `langtag.py`, `metrics.py`, `lexicon.py`). Corpus-level numbers are
sum(errors) / sum(reference units), never an average of per-utterance rates.

## The script problem

Hinglish has no standard script. The same sentence can be written `main kal office jaunga`, `मैं कल office जाऊंगा`, or
`मैं कल ऑफिस जाऊंगा`. A model that transcribes correctly in a different script from the reference would be punished by
plain WER for something that is not a recognition error. So there are two views, both reported:

| Mode | Used for | What it does |
|---|---|---|
| `raw` | WER, CER | NFC, lowercase, punctuation stripped, Devanagari digits to ASCII, whitespace collapsed. **Script-sensitive**: Devanagari vs romanised counts as an error. This is the conservative number. |
| `canon` | MER, switch-point, per-language | `raw`, then per word: Devanagari English loanword to English (`ऑफिस` to `office`), other Devanagari transliterated to coarse Latin (`मैं` to `main`), romanised variants unified (`nahin`/`nhi` to `nahi`), then a coarse phonetic key (double letters collapsed, `ph` to `f`, `w` to `v`, short `a` dropped). **Script-insensitive.** |

Limits, on purpose and documented: the transliteration is rule-based with word-final schwa deletion only, the loanword
list has about 100 entries, and the phonetic key can merge distinct words (it is lossy by design) and miss unusual
spellings. English words written in Devanagari that are not in the loanword list will not match their Latin spelling.
Numbers written as words in Devanagari are not mapped to digits. All of this errs towards counting a few real matches as
errors, not the reverse. Extend `bench/lexicon.py` as the first real run shows systematic misses; any change should be
re-run on every model, never one.

## Metrics

- **WER**: word error rate on `raw` tokens.
- **CER**: character error rate on `raw` text with spaces removed.
- **MER (mixed error rate)**: edit distance over `canon` tokens divided by reference tokens. Standard MER (for example
  Mandarin-English) scores words for one language and characters for the other; Hindi and English are both
  alphabetic so word units work for both, and the "mixed" part is the script-insensitive canonicalisation.
- **Switch-point error**: each reference word gets a language tag (below). A switch is a Hindi/English change between
  neighbouring words (numbers are skipped when locating switches). For a switch between words l and r the window is
  words l-1 through r+1 (all words within two positions of the boundary). Switch-point error is the share of window words
  that are substituted or deleted, plus insertions attributed to the following reference word, using the same alignment as
  MER. Utterances with no switch contribute no window words.
- **Per-language-span error**: the same alignment errors split by the reference word's tag (hi, en, num).
- **Entity / number error**: reference entities are every number (digits or number words in Hindi or English, mapped to
  digits) plus names listed in the record's `entities`. The rate is the share missing from the hypothesis (multiset
  recall). Names match on canonical tokens, so script does not matter. A limitation: the Hindi word `do` ("give") is
  also the number two.

## Language tagger

Word level, heuristic, no context:

1. digits: `num`
2. Devanagari word in the loanword list: `en`
3. other Devanagari: `hi`
4. Latin word in the romanised-Hindi lexicon (about 430 common words): `hi`
5. other Latin: `en`

Ambiguous words (`to`, `do`, `me`, `or`, `so`) are not in the Hindi list and tag as English. It is good enough to locate
switch points and is not a language-ID model; expect noise on rare words and proper nouns (a romanised Hindi name not in
the lexicon tags as English).

## Conditions

Every metric is computed on clean 16 kHz audio and on telephony-degraded 8 kHz audio: G.711 mu-law, 2/5/10 percent of
20 ms frames dropped, and white noise at SNR 20 and 10 dB (`data/degrade.py`).
