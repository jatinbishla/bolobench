# BoloBench

Hinglish (code-mixed Hindi and English) speech recognition: a public benchmark, a fine-tuned model that tries to close
the gap, and a production serving platform on Google Cloud.

**Status: offline build complete, nothing has been run against real data or the cloud yet.** Every result in this
README is generated from `results/*.json` by `make report`; until those files exist it says "pending first run".

## Why

- **Research question:** where do today's speech models fail on code-mixed speech (especially at the words around a
  language switch, on numbers, and on phone-quality audio), and can a cheap LoRA fine-tune of Whisper-small fix it?
- **Platform question:** can that model be trained, gated, canaried and served on GKE with Terraform, keyless CI/CD, SLOs
  and a known cost per audio hour?

Datasets are public only, with licences checked and recorded before any fetcher may run ([data/DATASETS.md](data/DATASETS.md)),
plus a small held-out set recorded by the author with the included recorder page.

## Architecture

```mermaid
flowchart LR
  subgraph data[data/]
    D1[public datasets<br/>licence-checked] --> N[normalise 16k / 8k]
    H[held-out recorder] --> N
    N --> DG[telephony degradation<br/>G.711, packet loss, noise]
    N --> M[manifests<br/>train / dev / test / held-out]
  end
  subgraph bench[bench/]
    R[runners: Chirp, Gemini,<br/>Whisper, fine-tuned] --> MET[WER CER MER<br/>switch-point, entity]
    MET --> J[results JSON] --> BQ[(BigQuery)]
  end
  subgraph train[train/]
    CO[Colab T4 LoRA] --> EX[int8 export<br/>CTranslate2]
    VJ[Vertex custom job] --> EX
  end
  subgraph pipe[pipelines/ Vertex AI]
    P1[train] --> P2[bench] --> P3{gate} --> P4[register] --> P5[canary]
  end
  subgraph serve[serve/]
    API[FastAPI + faster-whisper] --> GKE[GKE Autopilot L4<br/>HPA, primary]
    API --> CR[Cloud Run GPU<br/>scale to zero]
    CAN[canary 10 / 50 / 100<br/>rollback on SLO burn]
  end
  M --> R
  DG --> R
  M --> CO
  EX --> API
  J --> P3
  BQ --> LB[leaderboard/<br/>GKE batch scorer + static site]
  GKE --> LT[loadtest/<br/>1 to 100 streams, cost per audio hour]
  TF[infra/ Terraform<br/>services, VPC, IAM, WIF, registry,<br/>storage, BigQuery, SLOs, budget] -.-> GKE
  TF -.-> CR
```

## Quickstart (offline, no cloud, no spend)

Requires Python 3.12 and ffmpeg (`brew install python@3.12 ffmpeg`).

```bash
make setup          # .venv + pinned dev deps (+ kfp to compile the pipeline)
make test           # unit tests, all cloud calls mocked
make lint           # ruff (+ terraform/tofu fmt if installed)
make data           # synthetic sample: ffmpeg tones + made-up Hinglish pairs (proves plumbing, says nothing about models)
make degrade        # 16k/8k normalise + telephony degradation of the sample
make bench          # offline: mock runner on the sample -> results/_offline (never reported)
make report         # REPORT.md + charts from results/*.json only
```

Record the held-out set (about 30 minutes, 175 prompts, audio stays on your machine):

```bash
.venv/bin/python -m data.recorder.server    # open http://127.0.0.1:8765
```

Cloud and GPU targets exist but only print a plan and a cost estimate unless you pass `EXECUTE=1`, and refuse any
estimate above $25 without `APPROVE=1`:

```bash
make train-colab    # prints the Colab notebook path (free T4); open it, Run all: it downloads MUCS train inside Colab, nothing is uploaded; save results/r2/sweep.json
make train-vertex   # Vertex custom-job twin (dry run by default)
make export-int8 ADAPTER=adapters/run1 OUT=models/hinglish-int8
make pipeline       # compile the KFP v2 pipeline; submit with EXECUTE=1
make deploy         # render GKE / Cloud Run manifests into build/
make serve-local    # FastAPI + faster-whisper on CPU
make loadtest       # concurrency ladder against ENDPOINT
make leaderboard    # static site from results
```

Infrastructure (`infra/`, Terraform >= 1.6): `terraform init -backend=false && terraform validate` in `infra/envs/dev`.
Applying it is step 2 of [PLAN.md](PLAN.md) and needs a project, billing and your explicit go-ahead.

## Experiments

| # | Question | Where | Status |
|---|---|---|---|
| R1 | Chirp, Gemini audio, Whisper sizes on Hinglish; where do they fail? | `bench/`, `make bench` | pending first run |
| R2 | Does LoRA on Whisper-small close the gap; how much data is enough? | `train/`, Colab notebook | pending first run |
| R3 | What does int8 cost in accuracy vs latency and memory? | `train/export_int8.py` | pending first run |
| P1 | Throughput, p95, cost per audio hour: GKE L4 vs Cloud Run GPU | `loadtest/` | pending first run |
| P2 | Canary catches a bad model and rolls back | `serve/canary.py` | logic tested offline; live run pending |

Metric definitions (WER, CER, MER, switch-point error, entity/number error, script normalisation) are in
[docs/metrics.md](docs/metrics.md). Doc references and the findings that changed the plan are in
[docs/references.md](docs/references.md).

## Findings

Filled in by `make report` from committed result files. R1 ran on a seeded 500-utterance subset of the MUCS 2021 Hindi-English test set (49 min, `data/manifests/mucs_r1_ids.json`). Whisper-large-v3-turbo ran on clean and G.711 only (CPU time); local Whisper uses greedy decoding with repetition loops collapsed (see `docs/metrics.md`). Other experiments are still pending:

<!-- FINDINGS:START -->
- R1: lowest clean16k MER on `test` is gemini at 35.6% (switch-point error 28.1%).
- On a held-out set of 175 utterances recorded by the author (12 min, one speaker): on clean16k by MER: gemini 9.6%, chirp_2 13.3%, chirp_3 13.6%, whisper-small-lora-h10-ct2 25.6%, whisper-small 43.2%; on tel_mulaw by MER: gemini 10.2%, chirp_2 13.4%, chirp_3 13.6%, whisper-small-lora-h10-ct2 32.9%, whisper-small 48.4%.
- R2 (dev set, held-out train speakers): Whisper-small zero-shot MER 69.2% (WER 81.5%) becomes 23.6% (WER 28.6%) after LoRA on 10.0 h of MUCS train.
- R2 leakage caveat: 9.2% of the 500 R1-test references appear verbatim (normalised) in the h10 training text, 13.4% counting near duplicates; for the R2 dev set it is 8.0% and 11.33%. Scores on the unseen-text subset are reported next to the full ones.
- R2 on the R1 test subset (clean16k, 500 utterances, same metric as R1): Whisper-small MER 81.1% zero-shot -> 33.9% with h10 LoRA; cloud models: chirp_2 38.7%, chirp_3 37.8%, gemini 35.6%.
- R2 whisper-small-lora-h10 under telephony degradation, MER: tel_mulaw 36.0% (zero-shot 81.5%); tel_loss5 38.9% (zero-shot 84.0%); tel_snr10 53.0% (zero-shot 92.1%).
- R2 whisper-small-lora-h10 on the R1 test utterances whose text is NOT in the training set (n=433): MER 34.5% vs 33.9% on all 500.
- R3 (int8 accuracy vs latency): pending first run
- P1 (serving load test): pending first run
- P2 (canary rollback): pending first run
<!-- FINDINGS:END -->

## Layout

```
config.yaml / config.example.yaml   all model IDs, project, region, buckets, prices (nothing hard-coded)
common/        config loader, cost guard, thin cloud wrappers (the only place cloud SDKs are imported)
data/          dataset registry + fetchers, normaliser, degradation, manifests, recorder, prompts
bench/         runners, metrics, language tagger, results writer, BigQuery loader
train/         LoRA script, generated Colab notebook, Vertex job, int8 export
pipelines/     KFP v2 pipeline, release gate, model registration
serve/         API, Dockerfile, GKE and Cloud Run manifests, canary logic
leaderboard/   submission scorer, batch Job spec, static site
loadtest/      load driver and cost calculator
infra/         Terraform modules and envs/dev
report/        REPORT.md and charts from results only
```

## Licence

Apache-2.0 for the code. Datasets keep their own licences; see [data/DATASETS.md](data/DATASETS.md).
