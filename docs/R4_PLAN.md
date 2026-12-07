# R4: does diverse speech plus telephony/noise augmentation close the held-out gap?

Status: designed and unit-tested, **not run**. No cloud spend, nothing was run on a GPU, no dataset was downloaded when this was
written. Licences below were read on 2026-12-06. Code: `train/r4_aug.py` (augmentation), `train/r4_data.py` (mixture and leakage
guards), `train/r4.py` (the Colab job), `train/make_r4_cell.py` (generator of `build/colab_r4_cell.py`, `make r4-cell`),
`tests/test_r4.py`. The resulting R4 adapter is published at https://huggingface.co/jatinbishla/whisper-small-hinglish-lora.

## 1. Question and starting point

R2's `h10` (Whisper-small + LoRA on 10 h of MUCS 2021, spoken tech tutorials) beats the cloud models on the MUCS R1 test subset
but not on the author's held-out recordings (175 read prompts, one speaker, `results/heldout/`):

| MER, percent | clean16k | tel_mulaw (G.711) | tel_loss5 | tel_snr10 | MUCS R1 test clean16k |
|---|---|---|---|---|---|
| h10 (CT2 int8, held-out; HF fp16, MUCS) | 25.6 | 32.9 | 32.0 | 65.6 | 33.9 |
| Gemini | 9.6 | 10.2 | 10.4 | 12.0 | 35.6 |
| Chirp 2 / 3 | 13.3 / 13.6 | 13.4 / 13.6 | 13.6 / 13.8 | 17.2 / 16.5 | 38.7 / 37.8 |

Three explanations are entangled: (a) h10 saw one narrow domain and few speakers (MUCS tutorials), (b) h10 never saw telephone
audio or noise, (c) the held-out text is conversational Hinglish with English words in Latin script, which MUCS barely contains
in that form. R4 tests (a) and (b) together; it cannot fix (c) and the plan says so (section 8). The ablation arm in section 5
separates (b) from (a).

## 2. Data mixture

Target 22 h of training audio. Fetched **inside Colab**; nothing passes through the Mac (about 300 KB/s).

| Source | Licence (card read 2026-12-06) | Train hours | Dev | How it is fetched in Colab | Why |
|---|---|---|---|---|---|
| MUCS 2021 Hindi-English **train** (OpenSLR SLR104) | CC BY-SA 4.0 | 10.0 (6040 utts, the **same utterances as R2's h10**) | 300 utts, same dev ids as R2 (digest `a1b31e32ab80`, asserted) | `train/colab_prep.py` as in R2: curl with mirror fallback (7.3 GB), extract, cut. About 40 min | The MUCS gain must survive; reusing h10's exact set makes R4 = h10 + new data, so the comparison is clean |
| IndicVoices Hindi (`ai4bharat/IndicVoices`, config `hindi`) | CC BY 4.0; **gated** (agree to share contact info; token required) | 6.0 (about 3000 utts; at most 25 per speaker; read-aloud scenarios skipped) | 300 utts from the `valid` split, at most 10 per speaker, train speakers excluded | `datasets.load_dataset(..., streaming=True, token=...)`, `Audio(decode=False)`, shuffled shard order plus a 2000-row buffer; stops at the target. Hindi is 445k train rows / 40 GB, so only a few GB are read | Spontaneous and conversational speech from many speakers (the nearest public thing to the held-out register); natural code-mixing exists but is not labelled |
| Kathbath Hindi (`ai4bharat/Kathbath`) | Card metadata CC BY 4.0, card text also says the "packaging" is CC0 (permissive either way); **gated** | 2.0 (about 1200 utts; at most 15 per speaker) | 200 utts from `valid`, speaker-disjoint | same streaming path | Read speech on phone microphones from many speakers: the held-out set is read speech too, and phone mics are close to telephony |
| FLEURS `hi_in` (`google/fleurs`) | CC BY 4.0; not gated | 4.0 (about 1200 utts of the 2120 train utts) | 200 utts from the official `validation` split | `load_dataset("google/fleurs", "hi_in", streaming=True)` (parquet branch, 16 kHz; 2 GB for all of hi_in) | Clean read speech, a second recording condition; no speaker ids, so disjointness rests on the official split (stated in the report) |
| DEMAND noise (Zenodo 1227121) | CC BY 4.0 | noise only, 8 environments (about 0.9 GB zipped) | none | `curl` of `<NAME>_16k.zip` from zenodo.org, resumable, about 4 min | Real environment noise for the augmentation |

Total about 22 h train, about 11.5k utterances, about 1.1k dev utterances over 4 sources.

**Excluded, with reason.**
- Common Voice Hindi: since October 2025 it is distributed only through the Mozilla Data Collective (the Hugging Face repo
  `mozilla-foundation/common_voice_17_0` carries a notice and no data), which needs an account and a click-through. Not fetchable
  without manual steps.
- MUSAN (CC BY 4.0 per OpenSLR 17): the noise part is only available inside one 11 GB archive that also holds music and speech;
  DEMAND gives the same benefit for about 1 GB.
- Everything `data/DATASETS.md` already marks `excluded: licence` (HiACC non-commercial, scraped YouTube sets, unverified gated sets).
- The author's own recordings: never in any training, dev or Colab step.

**Attribution and share-alike.** MUCS is CC BY-SA 4.0: a model trained on it inherits the same unsettled "adapted material"
question as R2; release adapters with that caveat. All other sources are attribution-only. Cite IndicVoices (arXiv 2403.01926),
Kathbath (arXiv 2208.11761), FLEURS and DEMAND in any release.

**Why 22 h.** (1) Compute is per utterance, not per hour, because Whisper pads to 30 s: R2 measured 6.3 utt/s (6040 x 3 epochs in
47.8 min), so about 11.5k utterances x 3 epochs is about 100 min of training with a 10 percent allowance for CPU augmentation.
(2) A free T4 session is not guaranteed past 4 to 5 h; the whole job (fetches, training, three evaluations) is forecast at 3.3 h.
(3) More hours of MUCS was not the question, so MUCS stays at h10 and the 12 new hours are all new speakers, rooms and microphones.
(4) R2 showed returns flattening around 10 h for one domain; the new hours are worth more as variety than as volume.
The mix is by hours (about 45 percent MUCS), not rebalanced; if the MUCS dev score drops more than 2 points the report says so and
the next step is MUCS upweighting, not a silent change now.

## 3. Augmentation (on the fly, `train/r4_aug.py`)

Applied to about 50 percent of training samples per draw, on the 16 kHz waveform in the data-loader workers, never to dev or test:

| Step | Setting |
|---|---|
| Whether to augment | 50 percent of samples |
| Telephony chain | 60 percent of augmented samples: 16 to 8 kHz (101-tap windowed sinc), G.711-style mu-law (mu 255, 8-bit), back to 16 kHz; length and sample rate preserved |
| Frame drops | in 50 percent of telephony samples: zero a uniform 0 to 10 percent of whole 20 ms frames (160 samples at 8 kHz), same model as `data/degrade.py` |
| Additive noise | 60 percent of augmented samples, SNR uniform 5 to 20 dB over the clip. Types: DEMAND 40, babble (3 to 6 other training utterances at equal level) 20, white 20, pink 20 percent. DEMAND and babble are added before the codec (the room), white and pink after it (the line), like `degrade.add_noise` |
| Guarantee | an augmented sample always gets at least one effect |

Noise falls back to white, pink and babble if DEMAND cannot be downloaded (the report records it).

Fidelity: the codec is a numpy re-implementation (so it can run in workers without ffmpeg), not ffmpeg's. A test compares it with
the repo's ffmpeg G.711 path when ffmpeg is installed (correlation above 0.99). **Caveat stated up front:** the benchmark's
telephony conditions (mu-law, 5 percent loss, 10 dB white noise) are inside this augmentation family on purpose, because the
question is whether augmenting for telephony closes the telephony gap. Results on `tel_*` are therefore "in-family" and must be
reported as such; they do not show robustness to an unseen codec or noise.

## 4. Training arm

**Main arm A: from base Whisper-small, same LoRA as h10, on the mixture, with augmentation.** r 32, alpha 64, dropout 0.05 on
`q_proj`/`v_proj`, lr 1e-3, 3 epochs, batch 16 x accumulation 2, fp16, gradient checkpointing, greedy decoding with loop
collapse. Only the data and the augmentation differ from h10, so every difference is attributable to them.

Why not continue from h10: continuing mixes a second training run's schedule into the comparison, inherits h10's MUCS
specialisation, and makes the result depend on an adapter that lives in Drive. It would likely be cheaper, but the point of R4 is
the clean comparison. Not planned.

**Optional arm B (ablation): same mixture, no augmentation** (`NO_AUGMENT = True`, a second session of the same cell, about
2.5 h; adapter in `bolobench_r4/adapter_noaug`). It answers whether any held-out gain comes from the data or from the
augmentation. Run it only if arm A improves, or if A improves clean but not telephony. The cell does not run it automatically.

Checkpoints go to Drive every 200 steps (about 17 min); an interrupted run resumes from the last one.

## 5. Evaluation

| Set | Where | What |
|---|---|---|
| Dev per source (MUCS, IndicVoices, Kathbath, FLEURS), speaker-disjoint | Colab | MER/WER of R4 and (if `bolobench_r2/h10` is on Drive) h10 on the same utterances, so a regression on any source is visible. Written to `dev_r4.json` |
| R1 test subset (500 utts, 4 conditions: clean16k, tel_mulaw, tel_loss5, tel_snr10) | Colab | Same code as the R2 follow-up (`train/eval_r2.py`: rebuilt from the OpenSLR test archive, ids asserted equal to `mucs_r1_ids.json`, R1 degradations). Result files in the R1 schema, runner `whisper-small-lora-r4`, experiment `R4-test`, with seen/unseen-text blocks |
| Held-out (175 utts, 4 conditions) | **Local Mac only**, after the cloud export | CTranslate2 int8 + faster-whisper, the same path as `bench/ho.py` for h10: `python -m bench.ho transcribe --runner r4 --r4-model-dir data/models/r4-int8` then `score --runners r4 ...`; runner name `whisper-small-lora-r4-ct2`. His audio never goes to Colab |

h10 fp16 versus CT2 int8: the held-out h10 numbers are int8, the MUCS ones are fp16, so part of any R4 minus h10 difference could be
quantisation. When R3's results exist (`results/r3/`, int8 versus float16 on the same subset) the report states the R3 delta next
to the R4 comparison. If the held-out gap between h10 and R4 is smaller than the R3 int8 effect, say so. The held-out set cannot
be run in fp16 without sending audio to a cloud GPU, which this plan does not do.

Noise in the held-out numbers: 175 utterances, one speaker. Treat differences under about 3 MER points as unresolved unless a
paired bootstrap over utterances says otherwise (compute it locally from the cached hypotheses).

## 6. Success criteria (fixed before any run)

All MER, percent, relative to h10 (`results/heldout/` and `results/r2/eval/`):

1. Held-out clean16k: **at most 20.0** (h10 25.6; closes about a third of the gap to Gemini 9.6). Stretch: at most 15.
2. Held-out tel_mulaw: at most 25.0 (h10 32.9) and tel_snr10 at most 45.0 (h10 65.6), reported as in-family.
3. MUCS: R1 test clean16k MER at most **35.9** (h10 33.9 plus 2 points) and the MUCS dev MER at most 2 points worse than h10's 23.6
   measured on the same dev ids.
4. No source's dev MER worse than zero-shot Whisper-small (sanity), no systematic empty or looping outputs (`n_empty_hyp`,
   `n_loop_collapsed` printed).

Verdict: **success** = 1, 2 and 3. **Partial** = 1 or 2 met but 3 failed (a trade-off; report both numbers and recommend
upweighting MUCS or a model-merging step as follow-up). **Failure** = neither 1 nor 2.

**If it fails we report it as is.** The README/REPORT section says: R4 did not close the held-out gap, here are all 4 conditions
for h10 and R4 next to Gemini and Chirp, and the leading remaining explanation is (c): none of these sources contains
conversational Hinglish with English in Latin script. The honest next experiment is then data of that kind (the author's own
speech for a speaker-disjoint split, or a licensed code-mixed corpus), not more of the same. A failure of criterion 3 alone is also
reported, with the per-source dev table showing where the loss is.

## 7. Leakage and hygiene guarantees (asserted in code, not promised)

| Guarantee | Mechanism |
|---|---|
| No R1 test utterance in any manifest | `colab_prep.select_records` (as R2: the train archive is a different split from the test archive, recordings of R1 utterances dropped, id assert) and `r4_data.assert_split_hygiene` over the whole mixture |
| MUCS dev ids equal R2's and never in train | digest compared with `results/r2/sweep.json`; `assert_split_hygiene` |
| No held-out prompt text in train or dev | `filter_prompt_leaks` drops any training or dev text equal (script-insensitive canonical form) or near (difflib at least 0.85) to a line of `data/prompts/hinglish_prompts.txt`; then `assert_no_prompt_leak` checks both directions and raises. The dropped ids are listed in `prep_report.json`. Test: every real prompt is caught when planted |
| No speaker in two splits | speaker ids prefixed by source; dev built first and its speakers excluded from train; `check_speaker_disjoint`. FLEURS has no speaker ids: placeholders per split, disjointness from the official split |
| Held-out transcripts versus training text, exactly | the zip contains `train_texts.txt`; locally `python -m train.r4_data --texts results/r4/train_texts.txt` compares it with the real held-out transcripts and prompts (they never go to Colab) |
| R1 test text overlap with training text | not removed (R2's h10 had 9.2 percent exact and 13.4 percent with near duplicates, and R4 reuses those MUCS utterances, so removing would break the comparison). Measured against the full R4 text, reported in `leakage_r4.json`, with MER on the unseen-text subset next to the full score as in R2 |
| The token never touches disk | `getpass` (or Colab Secrets) -> passed as an argument to `datasets`/`huggingface_hub`; no `login()`, no env var, not in logs, Drive or the zip (test greps the code) |

## 8. Known limits and risks

- None of the four sources is Hinglish with Latin-script English; IndicVoices transcribes whatever its guidelines say (the cell
  prints a Latin-word share per source and sample lines so this is visible). R4 may help acoustics and not the text style.
- The IndicVoices `text` field may contain annotation tags; they are stripped (`[...]`, `<...>`, `{...}`). The scenario values are
  not documented on the card; rows whose scenario contains "read" are skipped and the report lists what was dropped.
- Streaming shuffles shard order and a 2000-row buffer, so a source is a sample of a few shards, not of all 83. The speaker cap
  limits clustering; the report prints speakers and max utterances per speaker.
- Time and speed numbers are forecasts: fetch speeds from Hugging Face, the MUCS archive and Zenodo are guesses; training speed is
  R2's measured 6.3 utt/s times an assumed 0.9. The cell prints the forecast before and after the fetch and the measured speed.
- A single seed; R2's variation across seeds was not measured. Do not read a 1 to 2 point difference as real.

## 9. What the author must do

1. On huggingface.co, signed in as the account that will own the token: open https://huggingface.co/datasets/ai4bharat/IndicVoices
   and https://huggingface.co/datasets/ai4bharat/Kathbath and accept each dataset's conditions yourself (the click is the
   consent; the cell cannot and should not do it). FLEURS needs nothing.
2. Create a **read-only** token (Settings, Access Tokens, type Read). Do not paste it anywhere except the hidden prompt in
   Colab, or store it in Colab Secrets as `HF_TOKEN` (then enable notebook access). Revoke it when the run is done.
3. `make r4-cell`, open Colab on a T4 runtime, paste `build/colab_r4_cell.py` into one cell, run, approve the Drive popup, paste the
   token at the prompt. If Colab disconnects, run the cell again.
4. Leave `bolobench_r4.zip` in `~/Downloads` and tell the maintainer: it unzips to `results/r4/`, runs the local text check against the
   held-out transcripts, exports the adapter from Drive (the existing cloud export job, then CT2 int8), and scores the held-out
   set locally.

## 10. Forecast for a free T4 (assumptions, not measurements)

| Step | Minutes |
|---|---|
| Setup (pip, models) | 4 |
| MUCS train archive (download, extract, cut) | 40 |
| Hugging Face streaming of three sources | 25 |
| DEMAND | 4 |
| R1 test archive and degradation | 8 |
| Training: about 11.5k utts x 3 epochs at 6.3 x 0.9 utt/s | 102 |
| Dev decoding (R4 and h10, about 1.1k utts each) | 9 |
| R1 test decoding (4 conditions) | 8 |
| **Total** | **about 200 (3.3 h)** |

The optional no-augmentation arm repeats everything except the MUCS fetch cost if the disk survives (about 2.5 h).

## 11. Dry-run coverage (CPU, no network, no GPU)

`tests/test_r4.py` (37 tests in the plain venv, 2 more with torch): augmentation keeps length, dtype and rate for lengths 0 to 48000;
band limit and passband of the codec; mu-law 8-bit quantisation; agreement with ffmpeg G.711; exact SNR of `add_at_snr`;
frame-drop counts; augmentation rate (about 50 percent), SNR range 5 to 20 and noise mix; DEMAND/babble/white/pink bank;
mixture builder (stops at the hours target, measured hours, filters, speaker cap, dev-first speaker-disjoint, sources without speaker
ids, FLAC and resampled decoding); hours per source; the stated budget (15 to 25 h, forecast under 5 h); prompt guard on the real
prompts file; split hygiene asserts; local held-out check; cell generation (parses, embeds every module byte for byte, import
closure, expectations from `sweep.json`, token never stored, zip contains small files only). With
`BOLOBENCH_TINY_WHISPER` set (needs torch, transformers, peft, librosa): whisper-tiny trains 2 steps with the augmenter in the
loop, resumes from a checkpoint, scores dev per source with cached hypotheses, and writes an R1-schema result through
`eval_r2.run_all` with an adapter plan item. Streaming from Hugging Face itself (`hf_rows`, `preflight`) and the DEMAND download are
not exercised offline.
