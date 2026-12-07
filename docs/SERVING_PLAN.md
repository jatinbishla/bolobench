# Serving plan: R3 (int8 vs fp16), P1 (load test), P2 (canary rollback)

The R4 adapter and its CTranslate2 int8 export are on Hugging Face: https://huggingface.co/jatinbishla/whisper-small-hinglish-lora.

Written 2026-12-06. Planning only: nothing in this document has been run, no cloud resource was created. Read-only
`gcloud` calls were used for quota and billing facts; prices come from the Cloud Billing Catalog API (the machine-readable
source behind the pricing pages, queried with the project's own credentials, USD). Prices are inputs: re-check before
the first paid command (section 5 lists the SKU ids).

## 0. Decisions in one screen

| Question | Recommendation |
|---|---|
| Adapter to GCS | 3-line Colab cell, Drive -> GCS, runs on Google's network (adapter folder is about 17 MB) |
| Merge + int8 export | Cloud Build, CPU (`train/cloudbuild_export.yaml`), base whisper-small pulled from Hugging Face inside the cloud |
| Image build | Cloud Build -> Artifact Registry asia-south1 (`serve/cloudbuild.yaml`) |
| Primary serving target | Cloud Run GPU (L4), `asia-southeast1`, scale to zero, one revision per model |
| GKE Autopilot L4 | Optional stretch, P1 only, after Cloud Run is done; P2 on GKE needs a quota increase and a public Gateway |
| R3 | Cloud Run job on an L4, same image |
| P1 / P2 load generator | Cloud Run job (CPU) in the same region as the service. Never the Mac (100-200 KB/s upload cannot drive 100 streams) |
| Spend (Cloud Run path) | best about $3.5 (about Rs 320), worst about $12 (about Rs 1,100); forgotten instance adds $41/day |

## 1. Adapter to GCS with the least effort

Size, from the LoRA config in `train/lora_whisper.py` (r=32, alpha=64, `q_proj` and `v_proj`):
whisper-small has 12 encoder self-attention, 12 decoder self-attention and 12 decoder cross-attention blocks, so the
suffix match hits 36 blocks x 2 = 72 Linear layers of 768 x 768. LoRA adds r x (in + out) = 32 x 1,536 = 49,152
parameters per layer, 72 layers = 3,538,944 parameters, fp32 = **14.2 MB** for `adapter_model.safetensors`. The
processor files saved next to it (`tokenizer.json`, vocab, merges, preprocessor config) add roughly 3 MB, so the
`h10` folder is about **17 MB**. Training used `save_strategy="no"`, so there are no checkpoint or optimizer folders in
it. (If Drive shows hundreds of MB, something else is in the folder: send only the files listed below.)

Option A (recommended, about 1 minute, no Mac bandwidth). Jatin opens any Colab notebook, runs this one cell, and
signs in with the Google account that owns the `bolobench` project when the auth popup appears:

```python
from google.colab import auth, drive; auth.authenticate_user(); drive.mount("/content/drive")
!gcloud storage cp -r /content/drive/MyDrive/bolobench_r2/h10 gs://bolobench-bolobench-models/adapters/ --project=bolobench
!gcloud storage ls -l gs://bolobench-bolobench-models/adapters/h10/
```

Expected listing: `adapter_config.json`, `adapter_model.safetensors` (about 14.2 MB), tokenizer and preprocessor files.
Colab's `auth.authenticate_user()` hands the notebook the user's own credentials; they never reach this repo or the
agent. Option B (fallback): download the `h10` folder from Drive in the browser (17 MB, about 1 minute at 300 KB/s) and
tell me the local path; I run `gcloud storage cp -r <path> gs://bolobench-bolobench-models/adapters/` (about 2 minutes at
150 KB/s). Either way the 1 GB base model is never moved: it is downloaded in section 2 inside Google Cloud.

## 2. Merge + int8 export in the cloud, and the image build path

Both are CPU Cloud Build jobs; no GPU is needed (CTranslate2 conversion is a CPU operation).

1. **Export** (`train/cloudbuild_export.yaml` -> `train/export_cloud.py`): downloads the adapter from
   `gs://bolobench-bolobench-models/adapters/h10`, loads `openai/whisper-small` from Hugging Face inside the build,
   `merge_and_unload()`, saves an HF checkpoint, then runs `ct2-transformers-converter` three times and uploads
   `gs://bolobench-bolobench-models/serve/h10-{int8,int8_float16,float16}/`. Machine E2_HIGHCPU_8, 6-10 minutes. Runs as
   the `bolobench-trainer` service account, which already has objectAdmin on the models bucket (infra/envs/dev/main.tf).
2. **Image** (`serve/cloudbuild.yaml`): `docker build -f serve/Dockerfile` on the default e2-standard-2 pool, pushes
   `asia-south1-docker.pkg.dev/bolobench/bolobench/serve:<git sha>`. 8-15 minutes (2 GB CUDA layer plus pip). The same
   image holds the API, `bench/r3.py`, `loadtest/` and `scripts/r3_job.sh`, so there is one build for everything.
3. Models are not baked into the image. `serve/app.py` downloads `MODEL_GCS_URI` into `MODEL_PATH` on start-up (about 250
   MB for int8, a few seconds in-region), so changing or swapping the model (the "bad" canary) needs no rebuild.

`.gcloudignore` keeps the upload to about 1 MB and excludes `data/` (so `data/heldout` can never be uploaded).

## 3. Serving target: Cloud Run GPU primary, GKE Autopilot optional

| | Cloud Run GPU (L4) | GKE Autopilot (L4) |
|---|---|---|
| Region | asia-southeast1 (Singapore). asia-south1 (Mumbai) is invitation-only for Cloud Run GPU, so the extra India -> Singapore latency (about 60-80 ms RTT, to be measured in P1) is the price | asia-south1 |
| Price while running | $1.705/h (8 vCPU/32 GiB; minimum shape 4 vCPU/16 GiB = $1.256/h), per second | about $0.74/h pod (4 vCPU/16 GiB), up to about $0.90/h if Autopilot picks a g2-standard-8 node, plus cluster fee $0.10/h |
| Idle cost | zero (scale to zero; instance lingers about 15 min after last request) | zero GPU, but cluster fee $0.10/h while it exists (covered by the monthly $74.40 credit for one cluster) |
| Cold start | image pull + model download + load, 2-5 min; first request waits | node provisioning 3-6 min + pull + load; cluster create 8-10 min |
| Effort | `gcloud run deploy` x2, revisions give the canary traffic split for free | cluster via Terraform toggle, Gateway API, HPA, in-cluster load Job; weighted canary needs a Gateway with a public IP |
| Story value | cheap, serverless, revision canary | Kubernetes platform skills (the Warsaw story) |

GKE per-hour cost is about 40% lower than Cloud Run, but Cloud Run wins on total cost of the experiment because it has no
cluster to create, no public Gateway to secure, and bills only while requests are in flight plus the idle tail.

**Recommendation:** do R3, P1 and P2 entirely on Cloud Run. If Jatin wants the Kubernetes line on the CV, add a GKE
**P1-only** run afterwards (about $1-3.5 extra, section 5): the existing manifests (`serve/k8s`) work, driven by an
in-cluster `Job` against the ClusterIP service, so nothing GPU-backed is exposed publicly. A GKE **P2** needs the Gateway
(`serve/k8s/gateway.yaml`, an external L7 load balancer; it would have to be locked down because the API has no
authentication) and two GPUs at once, so only do it if the CV story needs it.

**Quota (read-only checks, 2026-12-06):**
- Compute Engine (applies to GKE Autopilot GPU pods): `NVIDIA_L4_GPUS` limit **1**, usage 0, in asia-southeast1,
  asia-south1, europe-west4 and us-central1. One L4 pod at a time. GKE P1 fits; **GKE P2 (stable + canary) needs 2, so a quota
  increase to at least 2 in asia-south1 is required** (Jatin submits it: Console -> IAM & Admin -> Quotas, filter
  "NVIDIA L4 GPUs", region asia-south1, new limit 2; small requests are usually decided within hours to 2 days).
- Cloud Run GPU is a separate quota ("Total Nvidia L4 GPU allocation, without zonal redundancy, per project per region").
  It could not be read: the Cloud Quotas API is disabled in the project and enabling it is a project change I did not make.
  `docs/references.md` records the documented default of 3 per region with billing enabled, which covers P1 (1 instance)
  and P2 (2 instances). Verify before spending anything: Console -> Quotas, filter by that name, region asia-southeast1. If
  it shows 0, Jatin requests 3 there; the first `gcloud run deploy` fails fast and free if the quota is missing.
- Free-trial billing accounts block GPUs; the compute quota of 1 suggests the account is already on a paid footing, but if
  deploy says the quota is 0 after the request, that is the cause.

## 4. Exact run order, durations, teardown

Commands use `REGION_GPU=asia-southeast1`, `IMG=asia-south1-docker.pkg.dev/bolobench/bolobench/serve:<tag>`,
`SA_SERVE=bolobench-serve@bolobench.iam.gserviceaccount.com`, `SA_BENCH=bolobench-bench@bolobench.iam.gserviceaccount.com`.
Flags for `gcloud run jobs ... --gpu` should be confirmed with `--help` on the day (GPU flags on jobs have changed between
releases). Wall-clock total is about 2.5-3 h of attended work, GPU running time about 1.5-2 h.

| # | Step | Where | Duration | GPU on? |
|---|---|---|---|---|
| 1 | Adapter Drive -> GCS (section 1) | Colab, Jatin | 2 min | no |
| 2a | `gcloud builds submit --config serve/cloudbuild.yaml --region asia-south1 --substitutions _TAG=<sha> .` | Cloud Build | 8-15 min | no |
| 2b | `gcloud builds submit --config train/cloudbuild_export.yaml --region asia-south1 --service-account projects/bolobench/serviceAccounts/bolobench-trainer@bolobench.iam.gserviceaccount.com .` (parallel with 2a) | Cloud Build | 6-10 min | no |
| 3 | Verify: `gcloud storage ls -l gs://bolobench-bolobench-models/serve/**` (3 folders, `model.bin` about 250-480 MB) | local | 1 min | no |
| 4 | **R3 GPU leg**: create and execute job `bolobench-r3` (image `$IMG`, `--gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy --cpu 4 --memory 16Gi --max-retries 0 --task-timeout 3600 --service-account $SA_BENCH --set-env-vars MODELS_URI=gs://bolobench-bolobench-models/serve,ROOT_URI=gs://bolobench-bolobench-data/mucs,OUT_URI=gs://bolobench-bolobench-results/r3 --command sh --args scripts/r3_job.sh`). Step 0 inside prints ctranslate2 version and L4 compute types: if it fails, stop (CUDA risk, section 7). Output: 9 JSONs (3 variants x clean16k, tel_mulaw, tel_snr10) with WER/CER/MER, p50/p95 latency, RTF, GPU memory, load time, size | Cloud Run job | 25-60 min | **yes, ends by itself** |
| 5 | R3 CPU leg (optional): same image, `region asia-south1`, `--cpu 8 --memory 32Gi`, `LEG=cpu` | Cloud Run job | 15-45 min | no |
| 6 | Copy results home: `gcloud storage cp 'gs://bolobench-bolobench-results/r3/*' results/r3/` (tiny) | local | 1 min | no |
| 7 | **P1 deploy**: `python -m serve.render serve/cloudrun/service.yaml --set IMAGE=$IMG --set MODEL_GCS_URI=gs://bolobench-bolobench-models/serve/h10-int8 --set CONCURRENCY=16 --set MAX_SCALE=1 > build/svc.yaml && gcloud run services replace build/svc.yaml --region asia-southeast1`; grant `roles/run.invoker` on the service to `$SA_BENCH` and to Jatin's account. Service is private. | local | 5-8 min (cold start) | yes |
| 8 | **P1 run**: Cloud Run job `bolobench-p1` (CPU only, 4 vCPU/8 GiB, asia-southeast1, SA_BENCH): `python -m loadtest.driver --endpoint $URL --audience $URL --audio-dir gs://bolobench-bolobench-data/mucs/degraded/tel_mulaw --platform cloud_run_l4 --execute --out /tmp/p1 --upload-to gs://bolobench-bolobench-results/p1`. Ladder 1,2,5,10,25,50,100 streams (800 requests) | Cloud Run job | 6-20 min | yes |
| 9 | **P2 deploy canary**: second revision with `MODEL_ID=canary`, `CHAOS_ERROR_RATE=0.3`, no traffic, tag `canary`: `gcloud run deploy bolobench --image $IMG --region asia-southeast1 --no-traffic --tag canary --update-env-vars MODEL_ID=canary,CHAOS_ERROR_RATE=0.3` (revision names from `gcloud run revisions list`) | local | 5 min | yes (2nd instance) |
| 10 | **P2 bad canary run**: job `bolobench-p2` runs `python -m loadtest.canary_drill --endpoint $URL --audience $URL --audio-dir gs://.../degraded/tel_mulaw --service bolobench --region asia-southeast1 --stable <rev-a> --canary <rev-b> --warm-url <tag-url> --execute --upload-to gs://.../p2`. Expected: 10% split, window 1 shows burn about 60x (30% errors against a 0.5% budget) which is over the 14.4x threshold, controller sets canary weight 0 and the timeline JSON records it. | Cloud Run job | 3-5 min | yes |
| 11 | **P2 control (healthy canary)**: redeploy canary without chaos (`--update-env-vars CHAOS_ERROR_RATE=0`), rerun step 10: expect 10 -> 50 -> 100 over nine 60 s windows, then promotion | Cloud Run job | 12-15 min | yes |
| 12 | **Teardown (mandatory, below)** | local | 3 min | no |

The "bad model" is a fault-injected canary (30% HTTP 500s, optionally `CHAOS_LATENCY_MS` for a p95 breach), not a worse
checkpoint; REPORT.md must say so. A real degraded checkpoint (for example the zero-shot model) would not trip a
latency/error SLO and needs the WER gate in `pipelines/gate.py` instead.

**Teardown, guaranteed order** (run even if a step failed; each command is idempotent):

```bash
gcloud run services delete bolobench --region asia-southeast1 --quiet          # removes every revision and instance
gcloud run jobs delete bolobench-r3 bolobench-p1 bolobench-p2 --region asia-southeast1 --quiet
gcloud run jobs delete bolobench-r3-cpu --region asia-south1 --quiet
# only if the GKE stretch was done:
gcloud container clusters delete bolobench --region asia-south1 --quiet        # or: tofu destroy with enable_gke=false
# image and model cleanup (stops the storage meter; optional):
gcloud artifacts docker images delete asia-south1-docker.pkg.dev/bolobench/bolobench/serve --delete-tags --quiet
```

Verification (all must print nothing or "Listed 0 items"):

```bash
gcloud run services list --region asia-southeast1
gcloud run jobs list --region asia-southeast1 ; gcloud run jobs list --region asia-south1
gcloud run jobs executions list --region asia-southeast1 --filter="status.runningCount>0"
gcloud container clusters list
gcloud compute instances list ; gcloud compute forwarding-rules list     # nothing GPU or LB behind GKE
gcloud builds list --ongoing
```

Safety nets that exist before any step: services use `minScale=0` (never set `--min-instances`), Cloud Run jobs have
`--max-retries 0` and `--task-timeout 3600` so a hung job stops billing at one hour, and the project budget alert (Rs 4,500,
about $50) emails once spend nears it (alert only: it does not stop spend). Add a calendar reminder 30 minutes after step 7 to
run teardown.

## 5. Cost table

Sources (queried 2026-12-06, Cloud Billing Catalog API, `currencyCode=USD`; the web pages for these products were
unreadable by the fetch tool, so the API, which backs them, is the source):
Cloud Run https://cloud.google.com/run/pricing (service 152E-C115-5142), GKE https://cloud.google.com/kubernetes-engine/pricing
(CCD8-9BF1-090E), Compute Engine GPU/G2 https://cloud.google.com/compute/gpus-pricing (6F81-5844-456A),
Cloud Build https://cloud.google.com/build/pricing (8B5D-EF7D-EB12), Artifact Registry
https://cloud.google.com/artifact-registry/pricing (149C-F9EC-3994), Cloud Storage https://cloud.google.com/storage/pricing
(95FF-2EF5-5EA1), network https://cloud.google.com/vpc/network-pricing (E505-1604-58F8).
**INR rate: Rs 92.44 per USD**, the ratio of Google's own INR to USD price for the same SKU (L4 GPU Mumbai: 53.891 / 0.58298).
Indian invoices add 18% GST on top: multiply INR by about 1.18 for the real bill.

Unit prices used:

| Item | Price (USD) |
|---|---|
| Cloud Run L4 GPU, asia-southeast1, no zonal redundancy | 0.00022404 per second (0.8065/h) |
| Cloud Run service vCPU / memory, instance-based billing, asia-southeast1 | 0.0000216 per vCPU-s, 0.0000024 per GiB-s |
| => L4 instance 8 vCPU / 32 GiB (the shipped manifest) | 0.000473 per s = **$1.705/h** (minimum 4 vCPU/16 GiB: $1.256/h) |
| Cloud Run job CPU / memory, asia-southeast1 | same as services: 0.0000216 per vCPU-s, 0.0000024 per GiB-s (4 vCPU/8 GiB = $0.380/h) |
| Cloud Run job CPU / memory, asia-south1 | 0.000018 per vCPU-s, 0.000002 per GiB-s (8 vCPU/32 GiB = $0.749/h) |
| GKE Autopilot L4 pod, asia-south1: node hardware at Compute Engine rates + Autopilot premium | L4 0.58298/h + G2 vCPU 0.02601/h + RAM 0.003047/GiB-h + premium (0.00008 L4, 0.0000036/vCPU-h, 0.00042/GiB-h). 4 vCPU/16 GiB = **$0.743/h**; 8 vCPU/32 GiB node = $0.902/h. This reading of the SKUs (premium on top of Compute Engine hardware) is inferred from their names; confirm once in the Pricing Calculator |
| GKE Autopilot cluster fee | $0.10/h, offset by the $74.40/month free credit per billing account (one cluster) |
| Cloud Build e2-standard-2 | $0.006/min, first 2,500 min/month free |
| Cloud Build E2_HIGHCPU_8, asia-south1 | 8 x 0.001664 + 8 x 0.000364 = $0.0162/min (not covered by the free minutes) |
| Artifact Registry storage | $0.10/GiB-month after 0.5 GiB free |
| Network: Artifact Registry / Cloud Storage to a service in another Asian region | $0.12/GiB (inter-region within Asia); same region free |
| Cloud Storage Standard, Mumbai | $0.023/GiB-month |

Per step, Cloud Run path (best = everything goes right, free minutes available, instances deleted promptly; worst = every
step takes its upper duration, free tier already used, idle tails, one retry of the GPU sessions):

| Step | Basis | Best USD | Worst USD |
|---|---|---|---|
| 1 Adapter to GCS | Colab free; 17 MB at $0.023/GiB-month | 0.00 | 0.00 |
| 2a Image build | 12 min / 30 min e2-standard-2 | 0.00 (free minutes) | 0.18 |
| 2b Export build | 10 min / 25 min E2_HIGHCPU_8 | 0.16 | 0.41 |
| Artifact Registry storage | image about 3.5 GiB, deleted same day / 10 GiB kept a month | 0.01 | 0.95 |
| 4 R3 GPU job | 0.5 h / 1.25 h at $1.256/h (4 vCPU shape) | 0.63 | 1.57 |
| 5 R3 CPU leg (optional) | 0 / 45 min at $0.749/h | 0.00 | 0.56 |
| 7-8 P1 GPU service | cold 4 + ladder 5 + 15 min idle tail = 24 min / 60 min at $1.705/h | 0.68 | 1.71 |
| 8 P1 driver job | 12 min / 60 min at $0.380/h | 0.08 | 0.38 |
| 9-11 P2 two GPU instances | bad run only about 25 min each / bad + control 70 min each | 1.42 | 3.98 |
| 10-11 P2 driver jobs | 5 / 30 min | 0.03 | 0.19 |
| Network (image pull into Singapore 3.5 GiB x 1 / x 4 revisions; model download 0.25 GiB x 3 / x 12 instance starts; R3 audio 0.3 GiB) | $0.12/GiB | 0.51 | 1.80 |
| Results and model storage in GCS | about 1.5 GiB for a month | 0.04 | 0.04 |
| **Total** | | **3.56 = Rs 329** | **11.77 = Rs 1,088** |

(Each driver and GPU line uses the vCPU/memory shapes above. Rs figures use 92.44; add 18% GST for the invoice: best about
Rs 388, worst about Rs 1,284.)

Optional GKE Autopilot P1 (added to the above): cluster create/delete 25 min of cluster fee ($0.04 before the credit), one
L4 pod for 30 min / 75 min = 0.37 / 1.13 at $0.743-0.902/h, in-cluster CPU driver Job about 0.05 / 0.15, image pull inside
asia-south1 free, Gateway not used. **Total add-on: best about $0.5 (Rs 45), worst about $1.5 (Rs 135)**; with the Gateway and
P2 (needs the quota increase) best about $1.5, worst about $5.

**Forgotten-instance worst cases (24 h):**

| What is left running | USD per 24 h | Rs per 24 h |
|---|---|---|
| One Cloud Run L4 instance pinned with `--min-instances 1` (not in any manifest; scale-to-zero removes it by itself) | 40.92 | 3,783 |
| Two such instances (stable + canary) | 81.84 | 7,565 |
| One GKE Autopilot L4 pod (8 vCPU shape) plus cluster fee | 24.05 | 2,223 |
| GKE stable + canary pods plus cluster fee | 45.70 | 4,224 |
| A Cloud Run job that hangs: capped by `--task-timeout 3600` | 1.71 | 158 |

One forgotten Cloud Run instance would take about 80% of the Rs 4,500 budget in a day. Hence the teardown order, the
reminder, and verifying with the commands in section 4 before ending the session.

## 6. What needs Jatin, and what he does himself

Needs his explicit approval before I run it (all are cloud spend or changes in his project; I will state the estimate
and ask once per phase): (1) the Cloud Build runs (2a, 2b: $0-0.6); (2) R3 GPU job, optionally the CPU leg (up to about
$2.1); (3) P1 deploy and run (up to about $2.2); (4) P2 (up to about $4.2); (5) creating the Cloud Run service and jobs and
granting `roles/run.invoker` on them to the bench service account and himself; (6) the optional GKE add-on; (7) the
optional IAM tweak if Cloud Build lacks permission to push to Artifact Registry (risk 6).

He does himself: (a) the Colab cell in section 1 (Google sign-in popup, Drive mount); (b) any quota request (Cloud Run L4 in
asia-southeast1 if the console shows 0; Compute L4 = 2 in asia-south1 only for a GKE P2); (c) any billing-console action
(raising the budget, confirming GPU access on the account); (d) the final go/no-go on the GKE stretch.

I do not need his credentials: all commands run under the already-authenticated `gcloud` account on this Mac and the
project's service accounts. I will not touch `data/heldout` or the recorder on port 8765.

## 7. Risks and mitigations

| # | Risk | Mitigation |
|---|---|---|
| 1 | **CUDA/cuDNN image tag.** The old base `12.3.2-cudnn9-runtime-ubuntu22.04` exists but ships Python 3.10, and `serve/requirements.txt` pins `numpy==2.5.5` (needs Python >= 3.12), so the image would not build. Fixed in `serve/Dockerfile`: `12.6.3-cudnn-runtime-ubuntu24.04` (tag exists, Python 3.12, cuDNN 9, 2.1 GB amd64), venv install. Cloud Run's L4 driver is 535-series (CUDA 12.2): CUDA 12.x runs on it by minor-version compatibility, but this is untested here | R3 step 0 prints `ctranslate2.get_supported_compute_types('cuda')` and fails fast and cheap (first minutes of a job). Fallback: `12.4.1-cudnn-runtime-ubuntu22.04` plus Python 3.12 from deadsnakes, or relax the numpy pin |
| 2 | Cold start of a 3.5-4 GB image plus model download: 2-5 min, first request blocked | Warm the canary through its tag URL before shifting traffic (`--warm-url`), startup probe allows 10 min (`failureThreshold 60 x 10 s`), driver warm-up request excluded from timing, models downloaded in-region not baked into the image. Cloud Run image streaming is not relied on |
| 3 | Quota denial or 0 (Cloud Run L4; Compute L4 limit 1) | Check in the console before step 4; request ahead (Jatin). Deploy fails fast and free. Fallback region `europe-west1/4` or `us-central1` (config `gcp.gpu_region`; Compute quota there is also 1) |
| 4 | Colab/Drive auth: Drive mount popup, or the signed-in Google account lacks write access to the bucket | Use the same account as `gcloud` (`bishlajatin@gmail.com`, project owner). Fallback is option B (browser download, then upload from the Mac, 17 MB) |
| 5 | Single-threaded decoding hid concurrency: the original `/transcribe` ran the model on the event loop, serialising streams and freezing `/readyz` and `/metrics` under load | Fixed: model call runs in a worker thread (`asyncio.to_thread`); `NUM_WORKERS` env for CTranslate2. P1 reports per-concurrency throughput, so a flat curve would be a finding, not a bug in the harness |
| 6 | Cloud Build permissions: default build identity may lack Artifact Registry write or logs access (org policies on new projects) | First build is a 2-minute smoke test; if it 403s, grant `roles/artifactregistry.writer` to the build identity (needs Jatin's OK), or build with `--service-account` for the `ci` SA after adding `logging.logWriter` |
| 7 | Client-side measurement artifacts: P1 driver in a different region adds RTT | Driver runs as a Cloud Run job in the same region as the service. Results report server-side `latency_ms` from the API next to client latency |
| 8 | "Bad model" is simulated | Said explicitly in the report. Fault injection is controlled by env vars and defaults to off, so production revisions cannot enable it by accident |
| 9 | Public data in `eu`/Singapore regions | Only MUCS public test audio is used; held-out recordings are not read by any step |
| 10 | Prices drift (Gemini intro price ends 2026-12-31 but is irrelevant here; GPU SKUs change) | Re-run the catalog queries before step 4; `config.yaml prices.*` updated for L4 so the cost guard uses verified values |

## 8. Code changes made to unblock this plan

- `serve/app.py`: model download from `MODEL_GCS_URI`; blocking decode moved off the event loop; `NUM_WORKERS`;
  `x-model-id` response header on every response; `CHAOS_ERROR_RATE` and `CHAOS_LATENCY_MS` fault injection (default off).
- `serve/Dockerfile`: working Python 3.12 / CUDA 12.6 / cuDNN 9 base; image also contains `bench/`, `common/`, `loadtest/`,
  `scripts/`. `serve/requirements.txt`: `google-cloud-storage`, `httpx`, `PyYAML`.
- `serve/cloudbuild.yaml`, `train/cloudbuild_export.yaml`, `train/export_cloud.py`, `.gcloudignore`: cloud build path.
- `serve/canary.py`: Cloud Run traffic-split command (`cloudrun_set_weights`); `loadtest/canary_drill.py`: P2 driver that
  attributes outcomes to stable vs canary by response header and drives `run_rollout`.
- `loadtest/driver.py`: ID-token auth for private Cloud Run, `gs://` audio input, result upload.
- `bench/r3.py`, `scripts/r3_job.sh`: R3 harness (accuracy, latency, RSS and GPU memory per variant).
- `serve/render.py`, `serve/cloudrun/service.yaml`, `serve/k8s/deployment.yaml`: `MODEL_GCS_URI`, concurrency, max scale
  and chaos placeholders. `config.yaml`: verified L4 prices replace the 1.0 placeholders.
