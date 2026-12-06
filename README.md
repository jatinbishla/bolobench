# BoloBench

A benchmark and fine-tuning study of Hinglish (code-mixed Hindi and English) speech recognition, with the fine-tuned model served and load-tested on Google Cloud.

## Headline

A 244M-parameter Whisper-small, LoRA-tuned on free Colab, beats Gemini Flash and Chirp on the code-mixed MUCS benchmark on clean and telephone audio (MER 32.5% vs Gemini 35.6% on clean audio; tel_mulaw and tel_loss5 follow the same ordering; the table below has every number). Adding diverse data plus telephony and noise augmentation (R4) cut error on a held-out speaker's everyday Hinglish sentences (175 read prompts, never seen in training) from 43% (zero-shot) to 19%. Gemini (about 10%) and Chirp (about 14%) still win clearly on that set, and all three cloud models beat the fine-tuned model in heavy noise (tel_snr10).

![MER by condition, MUCS test and held-out](report/charts/headline_mer.png)

MER (mixed error rate, percent, lower is better) is defined in [docs/metrics.md](docs/metrics.md). R4 and h10 are the LoRA adapters: h10 is trained on 10 h of MUCS, R4 on a 22 h mixture with augmentation ([docs/R4_PLAN.md](docs/R4_PLAN.md)). The MUCS columns use the HF fp16 adapters; the held-out columns use the CTranslate2 int8 export. Both comparisons are like-for-like within a table, but the two tables are not on the same precision.

### Results

MUCS 2021 Hindi-English test subset (500 utterances), MER in percent:

| Condition | R4 | h10 | Gemini | Chirp 2 | Chirp 3 |
|---|---|---|---|---|---|
| clean16k | 32.5 | 33.9 | 35.6 | 38.7 | 37.8 |
| tel_mulaw | 33.6 | 36.0 | 37.7 | 39.5 | 38.0 |
| tel_loss5 | 34.7 | 38.9 | 37.7 | 39.7 | 38.0 |
| tel_snr10 | 44.5 | 53.0 | 37.8 | 42.2 | 40.4 |

Held-out set (175 utterances, one speaker, recorded by the author), MER in percent:

| Condition | R4 | h10 | Zero-shot Whisper-small | Gemini | Chirp 2 | Chirp 3 |
|---|---|---|---|---|---|---|
| clean16k | 19.0 | 25.6 | 43.2 | 9.6 | 13.3 | 13.6 |
| tel_mulaw | 21.0 | 32.9 | 48.4 | 10.2 | 13.4 | 13.6 |
| tel_loss5 | 22.4 | 32.0 | 54.9 | 10.4 | 13.6 | 13.8 |
| tel_snr10 | 51.3 | 65.6 | 78.5 | 12.0 | 17.2 | 16.5 |

The R4 plan's pre-registered verdict is **partial**: the clean-audio, tel_mulaw and MUCS criteria passed, the tel_snr10 criterion (at most 45.0%) failed at 51.3%. See the R4 section of [REPORT.md](REPORT.md).

## Serving on Google Cloud

Whisper-small plus the h10 adapter, exported to CTranslate2 and served by FastAPI + faster-whisper on Cloud Run with one NVIDIA L4 in asia-southeast1, scale to zero. Details and caveats: [REPORT.md](REPORT.md), costs: [docs/SPEND_LOG.md](docs/SPEND_LOG.md).

- **int8 trade-off (R3).** int8 vs float16 MER difference in points: clean16k +1.3, tel_mulaw +2.4, tel_loss5 +0.0, tel_snr10 +0.4. Clean p50 latency 282 vs 256 ms (int8 is not faster at this size), GPU memory 564 vs 852 MB, model size 250 vs 489 MB. One run per variant on one GPU, so sub-point differences are within noise.
- **Cost and saturation (P1).** $0.091 per audio hour at concurrency 2 (18.6x real time, p95 1050 ms, instance price $1.705/h). Throughput saturates near 19x real time; p95 passes 3 s by concurrency 10, and 249 of 400 requests failed at concurrency 100. The cost is price divided by throughput for a fully busy single instance (no idle time, cold start or egress). GKE was not measured.
- **Canary (P2).** A fault-injected canary (30% HTTP 500, same checkpoint) was rolled back on error-budget burn at both loads tried (4 workers: fast burn 65.7x >= 14.4x after 1 window; 16 workers: 47.8x after 2). The healthy control is the part that needed care. At 16 client workers it also rolled back (p95 4467 ms against a 3000 ms SLO) because one L4 is saturated: the gate could not tell a bad release from an overloaded instance. Re-run at 4 workers, below the P1 saturation point, the healthy canary was promoted through 10, 50 and 100% (six healthy 240 s windows; worst canary p95 2396 ms, at the 50% step). So the gate passes a healthy release and blocks a faulty one when the single L4 is not overloaded, but its p95 rule is tight for that hardware, and the drill shows rollback mechanics, not detection of a worse model.
## Limits

- **One held-out speaker, reading prompts.** The 175 held-out utterances are one speaker reading prompts. "Conversational" describes the vocabulary and code-mixing, not spontaneous speech, and one speaker cannot show how the model does across speakers.
- **MUCS is tutorial speech.** The only public code-mixed test set cleared here is spoken technical tutorials, not phone calls.
- **Text overlap.** 9.2% of the 500 MUCS test references appear verbatim in the h10 training text (13.4% counting near duplicates). R4's MER on the unseen-text subset is reported next to the full score (for example clean16k 33.3% on 433 utterances vs 32.5% on all 500). 0 of 175 held-out texts appear in the R4 training text.
- **Precision differences.** MUCS numbers for R4 and h10 are HF fp16; held-out numbers are CTranslate2 int8 on CPU. The two tables are not on the same precision, and the Gemini and Chirp numbers are API runs.
- **Noise failure.** On tel_snr10 (noise at 10 dB) R4 is at 44.5% on MUCS and 51.3% on the held-out set, worse than Gemini and Chirp, and it missed its own 45.0% criterion. The telephony conditions are inside the augmentation family, so the tel_* results are in-family, not proof of robustness to an unseen codec.
- **One run per setting.** No seeds, no confidence intervals. Small differences, especially under 1 to 2 points, should not be read as ranking.
- **Fault injection is not model quality.** The canary drill injects HTTP 500s into the same checkpoint; it tests rollback mechanics, not detection of a worse model.

## Architecture

```mermaid
flowchart LR
  subgraph data[data/]
    D1[public datasets<br/>licence-checked] --> N[normalise 16k / 8k]
    H[held-out recorder<br/>audio stays local] --> N
    N --> DG[telephony and noise degradation<br/>G.711, packet loss, 10 dB noise]
  end
  subgraph bench[bench/]
    R[runners: Chirp, Gemini,<br/>Whisper, fine-tuned] --> MET[WER CER MER<br/>switch-point, entity]
    MET --> J[results/*.json]
  end
  subgraph train[train/]
    CO[Colab T4 LoRA] --> EX[merge + int8 export<br/>CTranslate2, Cloud Build]
  end
  subgraph serve[serve/ and loadtest/]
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

## Reproduce

Requires Python 3.12 and ffmpeg.

```bash
make setup          # .venv + pinned dev deps
make test           # unit tests, all cloud calls mocked
make lint           # ruff
make report         # REPORT.md, charts and the Findings block below, from results/*.json only
```

Everything in this README comes from the committed `results/*.json`. To redo the experiments:

1. **Data.** Licences and fetchers are in [data/DATASETS.md](data/DATASETS.md); `python -m data.fetch <id> --execute`. The held-out set is recorded with `python -m data.recorder.server` (about 30 minutes, 175 prompts); the audio is not published.
2. **R1 and held-out baselines** (Chirp, Gemini API calls, cost money): `bench/r1.py`, `bench/ho.py`; cost per run is stored in each result file.
3. **R2 and R4 training** on a free Colab T4: `make train-colab` prints the notebook path; `make r4-cell` generates the R4 cell. Plans: [docs/R4_PLAN.md](docs/R4_PLAN.md).
4. **Serving** (R3, P1, P2): [docs/SERVING_PLAN.md](docs/SERVING_PLAN.md) has the commands, the teardown order and the cost estimate. Cloud targets only print a plan unless `EXECUTE=1`, and refuse estimates above $25 without `APPROVE=1`.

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
report/        build_report.py: REPORT.md, charts, README Findings block
results/       every result JSON the report reads
docs/          metrics, plans, serving plan, spend log, references
```

## Licences

- Code: Apache-2.0 ([LICENSE](LICENSE)).
- MUCS 2021 Hindi-English (OpenSLR SLR104) is CC BY-SA 4.0. The LoRA adapters are trained on it, so they are treated as derived material and carry the same share-alike terms; whether model weights count as adapted material is legally unsettled, so this is the cautious reading.
- IndicVoices, Kathbath and FLEURS (used in the R4 mixture) are CC BY 4.0. DEMAND noise (used for augmentation) is CC BY 4.0.
- Attribution and per-dataset notes: [data/DATASETS.md](data/DATASETS.md).

## Cost so far

- Cloud serving path (Cloud Build, R3, P1, P2, R4 export): USD 8.654 of the USD 12 cap, itemised with start and stop times in [docs/SPEND_LOG.md](docs/SPEND_LOG.md). Computed from wall-clock durations and list prices, not read from an invoice.
- R1 and held-out API runs (Chirp 2, Chirp 3, Gemini): USD 8.50, the sum of the `cost_usd` field in the result files under `results/r1` and `results/heldout` (estimates from usage and list prices; the local Whisper runs are 0).
- Training and the R2/R4 experiments ran on free Colab.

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
