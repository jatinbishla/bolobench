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

## Change after the first real run (R1, 2026-12-06): cross-script pairing in MER

**What the spot-check found.** The MUCS references write English words inconsistently: mostly Latin (`animation`, `click`,
`text`) but sometimes Devanagari (`स्लाइड`). Runners differ in what they emit: Gemini (prompted to use Latin for English)
writes many English words in Latin, Chirp 2/3 and Whisper write almost all of them in Devanagari (`एनीमेशन`,
`क्लिक`, `टेक्स्ट`). The loanword list (about 100 entries) and the coarse transliteration did not map these to the same
token, so on 500 clean utterances the old MER charged Chirp for a script choice, not a recognition error:

| MER, clean 16 kHz | old canon | with cross-script pairing |
|---|---|---|
| chirp_3 | 49.8 | 37.8 |
| chirp_2 | 50.8 | 38.7 |
| gemini-3.8-flash | 43.2 | 36.0 |

The gap between Chirp and Gemini was 7 points under the old rule and about 2 under the new one, so the old rule was
clearly unfair to the Devanagari-writing runners. WER and CER are unchanged (they stay script-sensitive on purpose).

**The fix** (`bench/metrics.py: canon_pair`, `bench/textnorm.py: skeleton`). For each (reference, hypothesis) pair, a
hypothesis word with no canonical match in the reference is replaced by a reference word when (1) the two words are in
different scripts (Devanagari vs Latin), and (2) they share a consonant skeleton of at least two letters. The skeleton
transliterates Devanagari, folds English spelling toward the same coarse sounds (tion to shn, ck to k, c to k or s, qu to
kw, x to ks, w to v, aspirates collapsed, initial wr to r) and drops vowels. Same-script confusions get no credit, numbers
are never paired, and the rule depends only on the pair, so it applies to every runner identically. `okay` is now a
variant of `ok`. All stored hypotheses were re-scored with the new rule; nothing was re-run.

**Limits.** Single-consonant skeletons are excluded (`view` vs `व्यू`, `to` vs `टू`, `new` vs `न्यू` stay errors), a
skeleton can pair two different words that share consonants, plural or case suffixes written differently (`slides` vs
`स्लाइड`) still count as errors, and reference words in Devanagari that the loanword list does not know are tagged Hindi
by the language tagger. MER is therefore still a conservative estimate for runners that transliterate English into
Devanagari. Version numbers differ in the reference convention (`334` in the reference, `3.3.4` from every runner) and are
counted as errors for everyone.

## Whisper decoding settings and repetition-loop collapse (R1)

Local Whisper runs (faster-whisper, CPU, int8, language forced to `hi`) use **greedy decoding with no temperature fallback**
(`beam_size=1, temperature=0`). The library default (beam 5 plus fallback) measured about 2.5x slower on the 16 GB Mac used
for R1, and the full run would not have finished. The cost is that Whisper-small, which is weak on Hindi, falls into
repetition loops on roughly 35 to 40 percent of utterances (hundreds of copies of one word), which would turn every such
utterance into a very large insertion count and say more about the decoder setting than about the model. So `bench/r1.py`
scores every runner's hypothesis after `textnorm.collapse_repeats`: an n-gram (n up to 6) repeated three or more times in a
row is reduced to one copy. Cloud runners are unaffected (no hypothesis changes); Whisper-large-v3-turbo changes on about
5 percent of utterances. Each result file records `n_loop_collapsed` and, when anything changed, the metrics without the
collapse under `metrics_without_loop_collapse`. Whisper-small numbers are therefore "greedy decoding, loops collapsed" and
are not its best achievable score with default decoding.

## Latency in R1 results

R1 latencies are wall-clock per request measured while three cloud runners and two local Whisper processes shared one
slow uplink and one throttled CPU. Cloud latencies include upload queueing (p95 of minutes at times) and local Whisper
latencies include CPU contention. Use them only to see that something was slow, not to compare models; P1 measures
latency properly.

## HO: the author-recorded held-out set

`bench/ho.py` runs the R1 runners and the same metrics on 175 utterances (11.9 minutes, one speaker) recorded by the author
and never used in training. Audio, manifest and hypotheses stay local (`data/heldout/`, `data/ho_cache/`, both git-ignored);
the files in `results/heldout/` hold metrics only and carry `experiment: HO`, `split: author_heldout`. Decoding is as in R1
(Whisper greedy, no fallback, repetition loops collapsed; Chirp 3 in `eu` with `hi-IN` + `en-IN`, Chirp 2 in
`asia-southeast1` with `hi-IN`; Gemini as in `config.yaml`). The fine-tuned model here (`whisper-small-lora-h10-ct2`) is the
merged h10 LoRA exported to CTranslate2 int8 and run with faster-whisper on CPU; the R2-test files for h10 are the HF fp16
adapter, so small differences between the two are expected.

**Normalisation spot-check (10 transcripts per runner, clean).** No change made. The references mix scripts per word
(`kitni der se wait kar raha hoon` romanised, `कितने बजे तक office` mixed), and the cross-script pairing from R1 gives credit
for `ऑफिस`/`office` and `क्लाइंट`/`client`. Residual mismatches affect every runner alike and are recognition-independent:
a Devanagari number word in the reference against digits in the hypothesis (`पंद्रह` vs `15`, every runner writes digits), and
loanword spellings whose consonant skeletons differ (`प्रपोजल` vs `proposal`). Romanised-Hindi references against Devanagari
output (`poocha` vs `पूछा`) are normally matched by the coarse transliteration and sometimes not. None of this was clearly
unfair to one runner, so nothing was re-scored.

**Read WER with care here.** Raw WER and CER are script-sensitive, and this set mixes Latin and Devanagari in the reference
with no fixed convention, so WER is 45 to 65 percent even for runners whose MER is 10 to 14 percent. Use MER and
switch-point for comparisons, as in R1.
