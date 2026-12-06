# Spend log (Cloud Run serving path)

Hard cap approved: USD 12 total. Stop rule: if ledger + next-phase estimate > USD 11, stop and report.
INR figures use Rs 92.44 per USD. Prices are the verified ones in `config.yaml` (docs/SERVING_PLAN.md section 5).
Times are UTC. Costs are computed from wall-clock durations, not read from the invoice (billing export lags by a day).

| # | Resource | Start | Stop | Shape | Computed USD |
|---|---|---|---|---|---|
| 1 | Cloud Build image `serve:7b90b66` (build 0f10aa57) | 12:37:51 | 12:43:49 | e2-standard-2 (default pool), 5.97 min | 0.00 (inside the 2,500 free min/month; list price 0.036) |
| 2 | Cloud Build image `serve:c26a5a3` (rebuild with actuator script) | 12:47:53 | 12:52:01 | e2-standard-2, 4.13 min | 0.00 (free minutes; list price 0.025) |
| 3 | Cloud Build export attempt 1 (trainer SA, failed at source access, no build ran) | 13:36 | 13:36 | n/a | 0.00 |
| 4 | Cloud Build export attempt 2 (faef41c0, failed: missing preprocessor_config.json) | 13:37:27 | 13:40:01 | E2_HIGHCPU_8, 2.57 min x 0.0162 | 0.042 |
| 5 | Cloud Build export attempt 3 (7c42ca00, success, 3 variants in models bucket) | 13:44:05 | 13:46:31 | E2_HIGHCPU_8, 2.44 min x 0.0162 | 0.040 |
| 6 | Cloud Build images f6c3055 (13:47:45-13:51:57) and 2f46545 (14:00:16-14:04:21) | | | e2-standard-2, 4.2 + 4.1 min | 0.00 (free minutes; list 0.05) |
| 7 | Cloud Run job `bolobench-r3` execution 1 (failed: av 19 incompatible with faster-whisper; CUDA check passed) | 13:53:09 | 13:58:02 | L4, 4 vCPU / 16 GiB, 4.88 min x $1.256/h | 0.102 |
| 8 | Cloud Run job `bolobench-r3` execution 2 (success, 12 JSONs: 3 variants x 4 conditions x 500 utt) | 14:05:04 | 14:52:24 | L4, 4 vCPU / 16 GiB, 47.33 min x $1.256/h | 0.991 |
| 9 | P1 serving instance, revision `bolobench-00001-hjh` (service created 14:53:30; instance started 14:53:34, ready 14:53:48; load test job ran 14:55-14:58) | 14:53:34 | 15:01:14 | L4, 8 vCPU / 32 GiB, cpu-throttling off, 7.67 min x $1.705/h (billed for instance lifetime, not request time) | 0.218 |
| 10 | P1 client job `bolobench-p1` (CPU only, 4 vCPU / 8 GiB) | 14:55:25 | 14:58:46 | 201 s x (4 x 0.0000216 + 8 x 0.0000024) | 0.021 |
| 11 | P2 serving: stable revision `-00001-hjh` instance, continuing | 15:01:14 | 16:22:02 | L4, 80.80 min x $1.705/h | 2.296 |
| 12 | P2 serving: canary revision `-00003-tad` instance (fault-injected canary; shut down on revision swap) | 15:00:34 | 15:39:31 | L4, 38.95 min x $1.705/h | 1.107 |
| 13 | P2 serving: canary revision `-00010-rid` instance (healthy canary; stopped by service delete) | 15:39:10 | 16:22:02 | L4, 42.87 min x $1.705/h | 1.218 |
| 14 | P2 client jobs `bolobench-p2` x 5 executions (2 failed on actuator-ack bugs, 3 completed; CPU only, 4 vCPU / 8 GiB) | 15:01:54 | 16:21:03 | 3,555 s x (4 x 0.0000216 + 8 x 0.0000024) | 0.376 |
| 15 | Cloud Build export of the R4 adapter (86ef5e51, success, 3 variants r4-int8 / r4-int8_float16 / r4-float16 in the models bucket; a first submit failed at source access, no build ran; retried with the source staged in the models bucket via `--gcs-source-staging-dir`) | 20:28:59 | 20:31:05 | E2_HIGHCPU_8, 2.09 min x 0.0162 | 0.034 |

Notes on rows 9-14:
- The service shape was read from the CreateService / ReplaceService audit entries: 8 vCPU / 32 GiB, 1 L4, cpu-throttling off, maxScale 1 (per revision), minScale 0, containerConcurrency 16. That is the `config.yaml` `cloud_run_l4_usd_per_hour: 1.705` shape (0.00022404 + 8 x 0.0000216 + 32 x 0.0000024 USD/s). It is not the 4 vCPU / 16 GiB shape ($1.256/h) used by the R3 job in rows 7-8, so service rows use $1.705/h.
- Each revision ran its own L4 instance (up to 3 overlapped during rollouts; 15:39:10-15:39:31 had two canary instances). Start and stop come from Cloud Logging ("Starting new instance", "Application startup complete", "Shutting down user disabled instance", and the DeleteService audit entry at 16:22:02).
- There is no explicit shutdown entry for `-00001-hjh`. Request gaps were under 10 minutes (longest 15:05-15:15), shorter than the 15-minute idle window, and requests continued until 16:20:39, so it is treated as up from start until the service delete at 16:22:02. The conservative "last request + 15 min" rule would give 16:35:39, but the delete ended it earlier, so the delete time is used.
- Rows 9 and 11 split one continuous instance at the P2 start (15:01:14, `bolobench-p2` CreateJob).
- Five `bolobench-p2` executions: wxvkg and s9zd2 exited 1 (actuator-ack read bugs, fixed in commits af31176 and 3c253d5); 5xmrk (fault-injected), 82klj (healthy, 16 workers) and 4hvgm (healthy, 8 workers) exited 0. The 4hvgm result (healthy_c8) was written to the job's ephemeral /tmp and was not retained, so it has no results file. Its cost is in rows 13 and 14.
- Client job rates use the instance-based CPU/memory prices from `config.yaml` (0.0000216 per vCPU-s, 0.0000024 per GiB-s). The job configs (4 vCPU / 8 GiB, maxRetries 0, no GPU) were read from the CreateJob audit log. If the free tier applies they cost less.

## Total

| Item | USD |
|---|---|
| Rows 1-8 (builds, export, R3) | 1.175 |
| Row 15 (R4 export, Cloud Build CPU, counted under the same USD 12 cap) | 0.034 |
| Rows 9, 11, 12, 13 (P1 + P2 L4 service instances, 170.28 instance-min at $1.705/h) | 4.839 |
| Rows 10, 14 (P1/P2 client jobs) | 0.397 |
| **Total computed** | **6.445** |
| **Total in INR at Rs 92.44** | **Rs 595.8** |

This is computed from wall-clock durations and published prices. It is not an invoice; the billing export lags by about a day, so reconcile against the actual bill when it appears. It is under the USD 12 hard cap and the USD 11 stop threshold.

## Teardown verification (2026-12-06 16:25 UTC, read-only, `--project=bolobench`)

Service `bolobench` deleted 16:22:02 UTC; jobs `bolobench-p1`, `bolobench-p2` deleted 16:22:06-16:22:08 UTC; `bolobench-r3` deleted earlier.

```
asia-southeast1 services: Listed 0 items.   jobs: Listed 0 items.
asia-south1     services: Listed 0 items.   jobs: Listed 0 items.
europe-west4    services: Listed 0 items.   jobs: Listed 0 items.
us-central1     services: Listed 0 items.   jobs: Listed 0 items.
gcloud container clusters list: (no output, no clusters)
gcloud compute instances list: Listed 0 items.
```
