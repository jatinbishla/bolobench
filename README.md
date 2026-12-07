# BoloBench

Benchmark and fine-tuning study for Hinglish (code-mixed Hindi and English) speech recognition: a LoRA-tuned Whisper-small compared with Gemini Flash and Google Chirp 2 and 3, then served and load-tested on Google Cloud.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
[![CI](https://github.com/jatinbishla/bolobench/actions/workflows/ci.yml/badge.svg)](https://github.com/jatinbishla/bolobench/actions/workflows/ci.yml)
[![Model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-whisper--small--hinglish--lora-yellow.svg)](https://huggingface.co/jatinbishla/whisper-small-hinglish-lora)

![Clean-audio MER on the MUCS test subset and on the held-out set, R4 and h10 against zero-shot Whisper-small, Gemini and Chirp](report/charts/at_a_glance.png)

*MER (mixed error rate, percent, lower is better), clean 16 kHz audio. R4 and h10 are the fine-tuned LoRA adapters; the other bars are the base model and cloud APIs. Definition: [docs/metrics.md](docs/metrics.md).*

- **MUCS test (tutorial speech, 500 utterances):** the 244M-parameter fine-tuned model has the lowest error on clean, telephone (G.711) and telephone-with-packet-loss audio, 3 of 4 conditions (32.5% vs Gemini 35.6% on clean). In heavy noise (10 dB) all three cloud models beat it.
- **Held-out set (175 read prompts, one speaker, never seen in training):** R4 cut error from 43% (zero-shot) to 19%, but Gemini (about 10%) and Chirp (about 14%) still win clearly here.
- **Served on one L4 on Cloud Run:** about $0.09 per audio hour when fully busy, int8 model half the size of float16, and a canary gate that rolls back a faulty release.

> **Read this before quoting a number.** The held-out set is one speaker reading prompts. MUCS is spoken tutorials, not phone calls. Every setting was run once, with no confidence intervals. See [Limits](#limits).

## Results

### MUCS 2021 Hindi-English test subset (500 utterances)

MER in percent, lower is better; best per row in bold. R4 and h10 are HF Transformers fp16; Gemini and Chirp are API runs.

| Condition | R4 | h10 | Gemini | Chirp 2 | Chirp 3 |
|---|---|---|---|---|---|
| clean16k | **32.5** | 33.9 | 35.6 | 38.7 | 37.8 |
| tel_mulaw | **33.6** | 36.0 | 37.7 | 39.5 | 38.0 |
| tel_loss5 | **34.7** | 38.9 | 37.7 | 39.7 | 38.0 |
| tel_snr10 | 44.5 | 53.0 | **37.8** | 42.2 | 40.4 |

![MUCS test MER by condition: R4, h10, Gemini, Chirp 2, Chirp 3](report/charts/headline_mer.png)

### Held-out set (175 utterances, one speaker, recorded by the author)

MER in percent, lower is better; best per row in bold. R4 and h10 are CTranslate2 int8 on CPU, so this table is not on the same precision as the MUCS table above.

| Condition | R4 | h10 | Zero-shot Whisper-small | Gemini | Chirp 2 | Chirp 3 |
|---|---|---|---|---|---|---|
| clean16k | 19.0 | 25.6 | 43.2 | **9.6** | 13.3 | 13.6 |
| tel_mulaw | 21.0 | 32.9 | 48.4 | **10.2** | 13.4 | 13.6 |
| tel_loss5 | 22.4 | 32.0 | 54.9 | **10.4** | 13.6 | 13.8 |
| tel_snr10 | 51.3 | 65.6 | 78.5 | **12.0** | 17.2 | 16.5 |

![Held-out MER by condition: R4, h10, zero-shot, Gemini, Chirp 2, Chirp 3](report/charts/r4_heldout_mer.png)

Conditions: `clean16k` is 16 kHz audio; `tel_mulaw` is a G.711 mu-law round trip at 8 kHz; `tel_loss5` adds 5% dropped 20 ms frames; `tel_snr10` adds white noise at 10 dB SNR (details in [data/degrade.py](data/degrade.py)).

The R4 plan's pre-registered verdict is **partial**: the clean-audio, tel_mulaw and MUCS criteria passed, the tel_snr10 criterion (at most 45.0%) failed at 51.3%. See the R4 section of [REPORT.md](REPORT.md).

When comparing with these numbers, match the normalisation, the metric and the precision (see [docs/metrics.md](docs/metrics.md)); the local Whisper runs use greedy decoding with repetition loops collapsed.

## What is in this repo

- A **benchmark harness**: dataset fetchers with licence checks, a normaliser, telephony and noise degradation, runners for Chirp, Gemini and Whisper, and metrics (WER, CER, MER, switch-point and entity error).
- **Four experiments** (R1 to R4) and a held-out set, with a pre-registered plan and verdict for R4.
- A **serving path**: FastAPI + faster-whisper on Cloud Run with one L4, a load test, and a canary with automated rollback.
- A **report generator**: `make report` rebuilds [REPORT.md](REPORT.md), every chart in `report/charts/` and the Findings block at the end of this file from `results/*.json` only.
- Written but **not applied**: a Vertex AI release-gate pipeline (`pipelines/`) and Terraform modules (`infra/`).

## Quickstart

### Run the model

The R4 adapter and an int8 CTranslate2 export of the merged model are published at [jatinbishla/whisper-small-hinglish-lora](https://huggingface.co/jatinbishla/whisper-small-hinglish-lora) on Hugging Face (model card with the full results, licence and limits).

```python
from huggingface_hub import snapshot_download
from faster_whisper import WhisperModel

path = snapshot_download("jatinbishla/whisper-small-hinglish-lora", allow_patterns=["ct2-int8/*"])
model = WhisperModel(f"{path}/ct2-int8", device="cpu", compute_type="int8")
segments, _ = model.transcribe("audio.wav", language="hi", task="transcribe", beam_size=1, temperature=0.0)
print(" ".join(s.text.strip() for s in segments))
```

The PEFT adapter (`openai/whisper-small` plus LoRA) is at the repo root of the same model page; see its card for the transformers snippet. Note that `transcribe` returns a lazy generator; the text is produced as you iterate. The service in [serve/app.py](serve/app.py) uses the same call.

### Reproduce the benchmark tables

Requires Python 3.12 and ffmpeg.

```bash
make setup     # .venv + pinned dev dependencies
make test      # unit tests, every cloud call mocked
make lint      # ruff
make report    # REPORT.md, charts and the Findings block, from results/*.json only
```

This needs no GPU, no cloud account and no API key. The committed `results/*.json` are the only input.

## Experiments

| ID | Question | Where |
|---|---|---|
| R1 | How do Chirp 2 and 3, Gemini and zero-shot Whisper do on code-mixed speech under telephony and noise? | [REPORT.md](REPORT.md) |
| R2 | How much does LoRA fine-tuning help, and how much data is enough? | [REPORT.md](REPORT.md) |
| R3 | What does int8 cost in accuracy versus latency and memory? | [REPORT.md](REPORT.md) |
| R4 | Does diverse data plus telephony and noise augmentation close the held-out gap? | [REPORT.md](REPORT.md), [docs/R4_PLAN.md](docs/R4_PLAN.md) |
| HO | Held-out set: 175 read prompts from one speaker, never in any training set | [REPORT.md](REPORT.md) |
| P1, P2 | Serving: load test and canary rollback | below |

### R2: data size (MUCS dev set)

Whisper-small zero-shot MER 69.2% (WER 81.5%) becomes 23.6% (WER 28.6%) after LoRA on 10.0 h of MUCS train. The gain is steep to about 5 h and flattens after. The dev set is held-out speakers from the MUCS train archive, so it is not comparable to the test-subset numbers above.

![R2: MER and WER against training hours, with the zero-shot baseline](report/charts/r2_wer_vs_hours.png)

On the 500-utterance MUCS test subset, h10 (33.9%) already beats Gemini (35.6%) on clean audio; R4 (32.5%) improves on that on clean and telephone audio. h10 was trained on MUCS text, which partly overlaps its test set (see Limits).

### R4: diverse data plus augmentation

R4 trains on a 22 h mixture (MUCS 10 h as in h10, IndicVoices, Kathbath, FLEURS) with on-the-fly telephony and noise augmentation. On the held-out set it improves on h10 in every condition (clean 25.6% to 19.0%, tel_mulaw 32.9% to 21.0%) but not enough to close the gap to Gemini or Chirp, and it misses its own noise criterion. Charts: [MUCS test](#mucs-2021-hindi-english-test-subset-500-utterances) and [held-out](#held-out-set-175-utterances-one-speaker-recorded-by-the-author) above.

## Serving on Google Cloud

Whisper-small plus the h10 adapter, exported to CTranslate2 and served by FastAPI + faster-whisper on Cloud Run with one NVIDIA L4 in asia-southeast1, scale to zero. Details and caveats: [REPORT.md](REPORT.md); costs: [docs/SPEND_LOG.md](docs/SPEND_LOG.md).

### R3: int8 against float16

int8 vs float16 MER difference in points: clean16k +1.3, tel_mulaw +2.4, tel_loss5 +0.0, tel_snr10 +0.4. Clean p50 latency 282 vs 256 ms (int8 is not faster at this size), GPU memory 564 vs 852 MB, model size 250 vs 489 MB. One run per variant on one GPU, so sub-point differences are within noise.

![R3: MER, p50 latency, GPU memory and model size for float16, int8 and int8_float16](report/charts/r3_accuracy_latency.png)

### P1: cost and saturation

$0.091 per audio hour at concurrency 2 (18.6x real time, p95 1050 ms, instance price $1.705/h). Throughput saturates near 19x real time; p95 passes 3 s by concurrency 10, and 249 of 400 requests failed at concurrency 100. The cost is price divided by throughput for a fully busy single instance (no idle time, cold start or egress). GKE was not measured.

![P1: p95 latency with the 3 s SLO line, and throughput, against concurrency](report/charts/p1_loadtest.png)

### P2: canary rollback

A fault-injected canary (30% HTTP 500, same checkpoint) was rolled back on error-budget burn at both loads tried (4 workers: fast burn 65.7x >= 14.4x after 1 window; 16 workers: 47.8x after 2). The healthy control is the part that needed care. At 16 client workers it also rolled back (p95 4467 ms against a 3000 ms SLO) because one L4 is saturated: the gate could not tell a bad release from an overloaded instance. Re-run at 4 workers, below the P1 saturation point, the healthy canary was promoted through 10, 50 and 100% (six healthy 240 s windows; worst canary p95 2396 ms, at the 50% step). So the gate passes a healthy release and blocks a faulty one when the single L4 is not overloaded, but its p95 rule is tight for that hardware, and the drill shows rollback mechanics, not detection of a worse model.

![P2: canary traffic share, error ratio and p95 per window at 4 workers, healthy promoted and faulty rolled back](report/charts/p2_canary_timeline.png)

The 16-worker run is in [REPORT.md](REPORT.md) and `report/charts/p2_canary_timeline_16w.png`.

## Architecture

```mermaid
flowchart LR
  subgraph data[data]
    D1[public datasets<br/>licence-checked] --> N[normalise 16k / 8k]
    H[held-out recorder<br/>audio stays local] --> N
    N --> DG[telephony and noise degradation<br/>G.711, packet loss, 10 dB noise]
  end
  subgraph bench[bench]
    R[runners: Chirp, Gemini,<br/>Whisper, fine-tuned] --> MET[WER CER MER<br/>switch-point, entity]
    MET --> J[results/*.json]
  end
  subgraph train[train]
    CO[Colab T4 LoRA] --> EX[merge + int8 export<br/>CTranslate2, Cloud Build]
  end
  subgraph serve[serve and loadtest]
    API[FastAPI + faster-whisper<br/>Cloud Run L4, scale to zero] --> LT[load test<br/>cost per audio hour]
    API --> CAN[canary 10 / 50 / 100<br/>rollback on SLO burn]
  end
  N --> R
  DG --> R
  N --> CO
  EX --> API
  J --> REP[report/build_report.py<br/>REPORT.md, charts, README findings]
  LT --> J
  CAN --> J
```

`pipelines/` (a Vertex AI release gate) and `infra/` (Terraform) are written and unit-tested but were not applied; the cloud results above come from Cloud Build and Cloud Run only.

## Reproduce everything

Everything in this README comes from the committed `results/*.json`. To redo the experiments:

1. **Data.** Licences and fetchers are in [data/DATASETS.md](data/DATASETS.md); `python -m data.fetch <id> --execute`. The held-out set is recorded with `python -m data.recorder.server` (about 30 minutes, 175 prompts); the audio is not published.
2. **R1 and held-out baselines** (Chirp and Gemini API calls cost money): `bench/r1.py`, `bench/ho.py`. Cost per run is stored in each result file.
3. **R2 and R4 training** on a free Colab T4: `make train-colab` prints the notebook path; `make r4-cell` generates the R4 cell. Plans: [docs/R4_PLAN.md](docs/R4_PLAN.md).
4. **Serving** (R3, P1, P2): [docs/SERVING_PLAN.md](docs/SERVING_PLAN.md) has the commands, the teardown order and the cost estimate. Cloud targets only print a plan unless `EXECUTE=1`, and refuse estimates above $25 without `APPROVE=1`.
5. **Rebuild the report:** `make report`.

## Limits

- **One held-out speaker, reading prompts.** The 175 held-out utterances are one speaker reading prompts. "Conversational" describes the vocabulary and code-mixing, not spontaneous speech, and one speaker cannot show how the model does across speakers.
- **MUCS is tutorial speech.** The only public code-mixed test set cleared here is spoken technical tutorials, not phone calls.
- **Text overlap.** 9.2% of the 500 MUCS test references appear verbatim in the h10 training text (13.4% counting near duplicates). R4's MER on the unseen-text subset is reported next to the full score (for example clean16k 33.3% on 433 utterances vs 32.5% on all 500). 0 of 175 held-out texts appear in the R4 training text.
- **Precision differences.** MUCS numbers for R4 and h10 are HF fp16; held-out numbers are CTranslate2 int8 on CPU. The two tables are not on the same precision, and the Gemini and Chirp numbers are API runs.
- **Noise failure.** On tel_snr10 (noise at 10 dB) R4 is at 44.5% on MUCS and 51.3% on the held-out set, worse than Gemini and Chirp, and it missed its own 45.0% criterion. The telephony conditions are inside the augmentation family, so the tel_* results are in-family, not proof of robustness to an unseen codec.
- **One run per setting.** No seeds, no confidence intervals. Small differences, especially under 1 to 2 points, should not be read as ranking.
- **Fault injection is not model quality.** The canary drill injects HTTP 500s into the same checkpoint; it tests rollback mechanics, not detection of a worse model.

## Repo map

```
config.yaml / config.example.yaml   model IDs, project, region, buckets, prices
common/        config loader, cost guard, cloud wrappers
data/          dataset registry and fetchers, normaliser, degradation, manifests, recorder, prompts
bench/         runners, metrics, results writer, R1/R3/held-out/R4 harnesses
train/         LoRA script, Colab notebook generators, int8 export, R4 data and augmentation
serve/         FastAPI app, Dockerfile, Cloud Run and GKE manifests, canary logic
loadtest/      load driver, canary drill, cost calculator
scripts/       R3 job script, canary traffic actuator
pipelines/     KFP pipeline and release gate (not applied)
infra/         Terraform modules (not applied)
leaderboard/   submission scorer and static site
report/        build_report.py: REPORT.md, charts (report/charts/), README Findings block
results/       every result JSON the report reads
docs/          metrics, plans, serving plan, spend log, references, README research notes
```

## Licence and data

- Code: Apache-2.0 ([LICENSE](LICENSE)).
- MUCS 2021 Hindi-English (OpenSLR SLR104) is CC BY-SA 4.0. The LoRA adapters are trained on it, so they are treated as derived material and carry the same share-alike terms (the published model, https://huggingface.co/jatinbishla/whisper-small-hinglish-lora, is CC BY-SA 4.0); whether model weights count as adapted material is legally unsettled, so this is the cautious reading.
- IndicVoices, Kathbath and FLEURS (used in the R4 mixture) are CC BY 4.0. DEMAND noise (used for augmentation) is CC BY 4.0.
- Attribution and per-dataset notes: [data/DATASETS.md](data/DATASETS.md).

## Cost

About $17 in total.

- Cloud serving path (Cloud Build, R3, P1, P2, R4 export): USD 8.654 of the USD 12 cap, itemised with start and stop times in [docs/SPEND_LOG.md](docs/SPEND_LOG.md). Computed from wall-clock durations and list prices, not read from an invoice.
- R1 and held-out API runs (Chirp 2, Chirp 3, Gemini): USD 8.50, the sum of the `cost_usd` field in the result files under `results/r1` and `results/heldout` (estimates from usage and list prices; the local Whisper runs are 0).
- Training and the R2/R4 experiments ran on free Colab.

## Citation

The model is on Hugging Face: https://huggingface.co/jatinbishla/whisper-small-hinglish-lora.

```bibtex
@misc{bishla2026bolobench,
  author = {Bishla, Jatin},
  title  = {BoloBench: Hinglish speech recognition benchmark, LoRA fine-tuning and serving},
  year   = {2026},
  howpublished = {\url{https://github.com/jatinbishla/bolobench}}
}
```

## Acknowledgements

Built on public datasets and models: MUCS 2021 (OpenSLR SLR104), IndicVoices and Kathbath (AI4Bharat), FLEURS (Google), DEMAND (noise recordings), and OpenAI Whisper, CTranslate2 and faster-whisper, Hugging Face PEFT and Transformers. Colab provided the free T4 training time.

## Findings

Generated by `make report` from the committed result files. Any experiment without a result file says pending.

R1 ran on a seeded 500-utterance subset of the MUCS 2021 Hindi-English test set (49 min, `data/manifests/mucs_r1_ids.json`). Whisper-large-v3-turbo ran on clean and G.711 only (CPU time); local Whisper uses greedy decoding with repetition loops collapsed (see `docs/metrics.md`).

<!-- FINDINGS:START -->
- R1: lowest clean16k MER on `test` is gemini at 35.6% (switch-point error 28.1%).
- On a held-out set of 175 utterances recorded by the author (12 min, one speaker): on clean16k by MER: gemini 9.6%, chirp_2 13.3%, chirp_3 13.6%, whisper-small-lora-r4-ct2 19.0%, whisper-small-lora-h10-ct2 25.6%, whisper-small 43.2%; on tel_mulaw by MER: gemini 10.2%, chirp_2 13.4%, chirp_3 13.6%, whisper-small-lora-r4-ct2 21.0%, whisper-small-lora-h10-ct2 32.9%, whisper-small 48.4%.
- R2 (dev set, held-out train speakers): Whisper-small zero-shot MER 69.2% (WER 81.5%) becomes 23.6% (WER 28.6%) after LoRA on 10.0 h of MUCS train.
- R2 leakage caveat: 9.2% of the 500 R1-test references appear verbatim (normalised) in the h10 training text, 13.4% counting near duplicates; for the R2 dev set it is 8.0% and 11.33%. Scores on the unseen-text subset are reported next to the full ones.
- R2 on the R1 test subset (clean16k, 500 utterances, same metric as R1): Whisper-small MER 81.1% zero-shot -> 33.9% with h10 LoRA; cloud models: chirp_2 38.7%, chirp_3 37.8%, gemini 35.6%.
- R2 whisper-small-lora-h10 under telephony degradation, MER: tel_mulaw 36.0% (zero-shot 81.5%); tel_loss5 38.9% (zero-shot 84.0%); tel_snr10 53.0% (zero-shot 92.1%).
- R2 whisper-small-lora-h10 on the R1 test utterances whose text is NOT in the training set (n=433): MER 34.5% vs 33.9% on all 500.
- R3 (CTranslate2 on a Cloud Run L4 in asia-southeast1, 500 MUCS test utterances, concurrency 1): int8 vs float16 MER difference in points: clean16k +1.3, tel_mulaw +2.4, tel_loss5 +0.0, tel_snr10 +0.4; clean p50 latency 282 vs 256 ms (int8 is not faster at this size), GPU memory 564 vs 852 MB, model 250 vs 489 MB. The int8_float16 variant (the serving default) gives clean MER 35.2% and p50 276 ms. Caveat: one run per variant, single GPU, so sub-point MER differences are within noise; latency is per request, not under load.
- P1 (cloud_run_l4: Cloud Run GPU, one L4, 8 vCPU / 32 GiB, asia-southeast1, int8_float16 model as per the serving default, MUCS tel_mulaw clips): $0.091 per audio hour at concurrency 2 (18.6x real time, p95 1050 ms, instance price $1.705/h, prices verified: True). Throughput saturates near 19x real time; p95 passes 3 s by concurrency 10 and 249 of 400 requests failed at concurrency 100. Caveats: cost is price divided by throughput for a fully busy single instance (no idle time, cold start or egress); 20 to 400 requests per level, one run; GKE L4 was not measured, so there is no GKE comparison; one region only (asia-southeast1), client in the same region, so no cross-region network time is included.
- P2 (fault-injected canary (30% HTTP 500), 4 client workers; Cloud Run revisions, 10/50/100% traffic steps): outcome `rolled_back` after 1 observation windows, worst canary error ratio 0.33, rollback reason: fast burn 65.7x >= 14.4x.
- P2 (healthy canary, 4 client workers (below saturation); Cloud Run revisions, 10/50/100% traffic steps): outcome `promoted` after 6 observation windows, worst canary error ratio 0.00.
- P2 (fault-injected canary (30% HTTP 500), 16 client workers; Cloud Run revisions, 10/50/100% traffic steps): outcome `rolled_back` after 2 observation windows, worst canary error ratio 0.29, rollback reason: fast burn 47.8x >= 14.4x.
- P2 (healthy canary, 16 client workers (saturating load); Cloud Run revisions, 10/50/100% traffic steps): outcome `rolled_back` after 5 observation windows, worst canary error ratio 0.00, rollback reason: p95 4467 ms > SLO 3000 ms.
- P2 caveats: the faulty canary is the same checkpoint with 30% of requests made to fail (fault injection), not a worse model, so it shows the rollback mechanics rather than quality-regression detection. The healthy control at 16 workers also rolled back (p95 4467 ms > SLO 3000 ms): at that load one L4 is saturated, so the gate could not tell a bad release from an overloaded instance. At 4 workers (below the saturation point measured in P1) the healthy canary was promoted through 10, 50 and 100%, so the p95 gate passes a good release when the single L4 is not overloaded; its p95 at the 50% step is the closest approach to the 3 s SLO. The earlier 8-worker control was lost (its result file was written to the job's ephemeral disk); the drill now uploads after every window.
- R4 on the MUCS R1 test subset (clean16k, fp16): MER 32.5% vs h10 33.9%; Gemini 35.6%.
- R4 on the 175-utterance held-out set, MER (h10 in brackets, both CT2 int8): clean16k 19.0% (h10 25.6%), tel_mulaw 21.0% (h10 32.9%), tel_loss5 22.4% (h10 32.0%), tel_snr10 51.3% (h10 65.6%); Gemini clean16k 9.6%.
- R4 leakage: 0 of 175 held-out texts appear in the R4 training text.
- R4 verdict against docs/R4_PLAN.md: partial (criteria not met: 2b).
<!-- FINDINGS:END -->
