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
