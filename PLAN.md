# BoloBench — Build Plan & Architecture

Hinglish (code-mixed Hindi–English) speech recognition: a public benchmark, a fine-tuned model
that closes the gap, and a production serving platform on Google Cloud.

- **Research story (Data & AI roles):** where do today's speech models fail on code-mixed speech, and can a
  cheap LoRA fine-tune fix it?
- **Platform story (Infra & AI roles):** the fine-tuned model is trained, gated, canaried and served on GKE
  with Terraform, keyless CI/CD, SLOs and cost per audio hour.

Datasets: public only, licences checked and recorded before use. Plus a small held-out set recorded by Jatin.
No employer code, data or names anywhere.

## 1. Architecture

```
 ┌──────────────────────────── infra/ (Terraform) ─────────────────────────────┐
 │ project services · VPC · least-priv SAs · Artifact Registry · Secret Manager│
 │ Workload Identity Federation (GitHub) · budget alerts · GKE Autopilot (L4)  │
 │ Cloud Run (GPU) · GCS buckets · BigQuery (results) · Monitoring dashboards  │
 └──────────────────────────────────────────────────────────────────────────────┘

 data/  public datasets ─► normalise (16k/8k) ─► GCS ─► manifests (train/dev/test/held-out)
         + Jatin held-out set     + telephony degradation (G.711 8 kHz, packet loss, noise)

 bench/ runners: Chirp (STT v2) · Gemini native audio · Whisper (base→large) · fine-tuned model
        metrics: WER, CER, MER (mixed error rate), switch-point error, entity/number error,
                 per-language-span error ─► results JSON ─► BigQuery ─► leaderboard

 train/ Whisper-small LoRA: Colab notebook (free T4) + Vertex AI custom job twin
        int8 export (CTranslate2 / faster-whisper)

 pipelines/ Vertex AI Pipelines: train ─► benchmark ─► gate (WER, p95 latency) ─► register ─► canary

 serve/ FastAPI + faster-whisper container
        GKE Autopilot GPU deployment (HPA on queue depth / GPU util) — primary
        Cloud Run GPU, scale to zero — cheap path
        canary: 10% traffic ─► auto-promote or rollback on SLO burn

 leaderboard/ submit a model ─► GKE batch Job scores it ─► results to BigQuery ─► static site

 loadtest/ 1→100 concurrent streams: throughput, p50/p95 latency, cost per audio hour
```

## 2. Repo layout

```
bolobench/
  README.md  REPORT.md (generated)  Makefile  config.yaml  LICENSE (Apache-2.0)
  infra/            modules + envs/dev, gke/ manifests
  data/             dataset fetchers (licence-checked), normaliser, degradation, recorder page
  bench/            model runners, metrics, code-switch span tagger
  train/            colab notebook, vertex job, export
  pipelines/        Vertex AI (KFP) pipeline + gate
  serve/            API, Dockerfile, canary config
  leaderboard/      submission job + static site
  loadtest/         locust/k6-style driver + cost calc
  report/           REPORT.md + charts from results/*.json only
  results/          committed result files
  tests/            all cloud calls mocked
  .github/workflows ci.yml, bench.yml (WIF), deploy.yml
```

## 3. Metrics

- WER / CER overall; **MER** (mixed error rate) for code-mixed scoring
- **Switch-point error**: errors within ±2 words of a language switch
- Script handling: Devanagari vs romanised output normalised before scoring (documented)
- Entity / number error rate
- All metrics on clean 16 kHz and telephony-degraded 8 kHz

## 4. Experiments

| # | Question | Output |
|---|---|---|
| R1 | How do Chirp, Gemini audio, Whisper sizes do on Hinglish? Where do they fail? | WER table, switch-point chart, error taxonomy |
| R2 | Does a LoRA fine-tune of Whisper-small close the gap? How much data is enough? | WER vs training hours curve |
| R3 | What does int8 cost in accuracy vs latency/memory? | accuracy–latency chart |
| P1 | Serving: throughput, p95, cost per audio hour on GKE L4 vs Cloud Run GPU | load-test charts |
| P2 | Canary: bad model is caught and rolled back automatically | rollout timeline |

## 5. Gates & release

- `make bench` runs the benchmark; CI fails if the served model's WER regresses >0.5 pt or p95 > budget.
- Tag `v1.0` → `results/v1.0/*.json` → `make report`. Every resume number traces to a committed file.

## 6. Cost guardrails

- Free-trial credits; budget alert $50; scripts refuse estimated spend > $25 without `--approve`.
- Training on free Colab first; Vertex job only if needed. GPU nodes only during load tests, then scaled to 0.
- Prices checked from Google rate pages before each paid run.

## 7. Order of work

1. Offline build (no cloud, no spend): everything above with mocks, tiny local sample, tests. ← now
2. GCP ready: terraform apply → data to GCS → R1 benchmark.
3. Jatin: Colab run (R2), held-out recording (~30 min). Then R3, serving, P1, P2.
4. Final bench → report → README → Jatin reviews → repo public → Hugging Face leaderboard.

Next project after this ships: phone-channel voice-deepfake detection (English vs Hindi clones).
