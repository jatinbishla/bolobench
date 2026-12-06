"""P2 canary drill on Cloud Run: split traffic between a stable and a (deliberately bad) canary revision, observe the
canary from the CLIENT side and let serve.canary's controller promote or roll back on SLO burn.

    python -m loadtest.canary_drill --endpoint https://SERVICE_URL --audience https://SERVICE_URL --audio-dir DIR \\
        --service bolobench --region asia-southeast1 --stable bolobench-00001-aaa --canary bolobench-00002-bbb \\
        --canary-label canary --window-seconds 60 --execute --out results/p2

Clients tag every response with the `x-model-id` header the server adds, so errors and latency are attributed to the
revision that served them (no per-instance /metrics scraping, which breaks when instances come and go). Each window is
`window_seconds` of steady traffic from `concurrency` workers. The timeline (weight, window stats, decision) is written
to <out>/canary_drill.json. Dry run (no --execute) prints the plan and touches nothing.
"""

from __future__ import annotations

import argparse
import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench.results import now_utc, percentile, write_result
from common.config import load_config
from loadtest.driver import fetch_audio, http_sender, upload_file
from serve.canary import Slo, Window, cloudrun_set_weights, run_rollout


class Collector:
    """Thread-safe per-model request log: (model label from x-model-id, ok, latency_ms)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.rows: list[tuple[str, bool, float]] = []

    def add(self, resp, latency_ms: float) -> None:
        with self._lock:
            self.rows.append((resp.headers.get("x-model-id", "unknown"), resp.status_code == 200, latency_ms))

    def drain(self) -> list[tuple[str, bool, float]]:
        with self._lock:
            rows, self.rows = self.rows, []
        return rows


def window_for(rows: list[tuple[str, bool, float]], label: str) -> Window:
    mine = [r for r in rows if r[0] == label]
    ok_lat = [r[2] for r in mine if r[1]]
    return Window(len(mine), sum(1 for r in mine if not r[1]), percentile(ok_lat, 95) if ok_lat else 0.0)


def drive(send, files: list[str], seconds: float, concurrency: int) -> None:
    """Keep `concurrency` workers sending for `seconds`; failures are already captured by the collector or ignored."""
    cyc, lock, stop = itertools.cycle(files), threading.Lock(), time.monotonic() + seconds

    def worker() -> None:
        while time.monotonic() < stop:
            with lock:
                path = next(cyc)
            try:
                send(path)
            except Exception:  # noqa: BLE001 (connection errors count as nothing here; HTTP errors are logged by on_response)
                time.sleep(0.2)

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        for _ in range(concurrency):
            ex.submit(worker)


def request_weight(prefix: str, pct: int, stable: str, canary: str, timeout_s: float = 180.0) -> None:
    """Ask an out-of-band actuator (scripts/p2_actuator.py, run with the owner's gcloud) to apply a traffic split.

    The drill job's service account has no permission to change Cloud Run traffic and the image has no gcloud, so the
    controller (decisions, windows, SLO maths) runs in the job and only the actuation is delegated: it writes
    <prefix>/req.json {seq, weight, stable, canary} and waits for <prefix>/ack.json to carry the same seq.
    """
    import json

    from google.cloud import storage

    bucket, _, pre = prefix.removeprefix("gs://").partition("/")
    b = storage.Client().bucket(bucket)
    seq = int(time.time() * 1000)
    b.blob(f"{pre.rstrip('/')}/req.json").upload_from_string(
        json.dumps({"seq": seq, "weight": pct, "stable": stable, "canary": canary}))
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:  # the actuator overwrites ack.json: a read can race with the replacement (404), so just poll again
            if json.loads(b.blob(f"{pre.rstrip('/')}/ack.json").download_as_text()).get("seq") == seq:
                return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    raise TimeoutError("traffic actuator did not acknowledge the weight change")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--audience", default=None)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--service", required=True)
    ap.add_argument("--region", required=True)
    ap.add_argument("--stable", required=True, help="stable revision name")
    ap.add_argument("--canary", required=True, help="canary revision name")
    ap.add_argument("--canary-label", default="canary", help="MODEL_ID the canary revision reports in x-model-id")
    ap.add_argument("--window-seconds", type=int, default=60)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--warm-url", default=None, help="tagged canary URL (https://canary---SERVICE-hash.a.run.app): warmed "
                    "before the split so the cold start does not land in the first SLO window")
    ap.add_argument("--actuator-gcs", default=None, help="gs:// prefix polled by scripts/p2_actuator.py, which applies the "
                    "traffic split with its own credentials (use when this process cannot run gcloud)")
    ap.add_argument("--max-windows", type=int, default=20)
    ap.add_argument("--out", default="results/p2")
    ap.add_argument("--upload-to", default=None)
    ap.add_argument("--scenario", default=None, help="label stored in the result (for example 'healthy canary')")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    if a.execute and a.audio_dir.startswith("gs://") and not a.upload_to:
        # A Cloud Run job's filesystem is discarded when the task ends: without --upload-to the result is lost.
        ap.error("--upload-to gs://... is required when running as a job (the local --out directory is ephemeral)")
    slo = Slo.from_config(load_config(a.config))
    if not a.execute:
        print(f"dry run: steps {slo.steps}, windows of {a.window_seconds}s, {a.concurrency} workers; "
              f"rollback on burn >= {slo.fast_burn_threshold}x or p95 > {slo.latency_p95_ms:.0f} ms")
        return
    audio_dir = fetch_audio(a.audio_dir, "/tmp/drill_audio", 50) if a.audio_dir.startswith("gs://") else a.audio_dir
    files = sorted(str(p) for p in Path(audio_dir).glob("*.wav"))
    col = Collector()
    send = http_sender(a.endpoint, audience=a.audience, on_response=col.add)
    if a.warm_url:
        warm = http_sender(a.warm_url, audience=a.audience or a.endpoint)
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda p: warm(p), files[:8]))  # blocks until the canary instance has loaded the model
        print("canary warmed", flush=True)
    timeline: list[dict] = []
    state = {"weight": 0}
    load = {"concurrency": a.concurrency, "window_seconds": a.window_seconds, "workload": f"{Path(a.audio_dir).name}, {len(files)} clips cycled"}

    def save(outcome: str, decisions: list) -> Path:
        res = {"schema_version": 1, "kind": "canary_drill", "platform": "cloud_run_l4", "outcome": outcome,
               "scenario": a.scenario, "load": load,
               "slo": slo.__dict__ | {"steps": list(slo.steps)}, "timeline": timeline,
               "decisions": [d.__dict__ for d in decisions], "synthetic": False, "created_utc": now_utc()}
        out = write_result(Path(a.out) / "canary_drill.json", res)
        if a.upload_to:
            upload_file(str(out), f"{a.upload_to.rstrip('/')}/canary_drill.json")
        return out

    def set_weight(pct: int) -> None:
        state["weight"] = pct
        print(f"canary weight -> {pct}%", flush=True)
        if a.actuator_gcs:
            request_weight(a.actuator_gcs, pct, a.stable, a.canary)
        else:
            cloudrun_set_weights(a.service, a.region, a.stable, a.canary, pct, execute=True)
        time.sleep(15)  # let the new split propagate before the next window

    def observe() -> Window:
        col.drain()
        drive(send, files, a.window_seconds, a.concurrency)
        rows = col.drain()
        w = window_for(rows, a.canary_label)
        timeline.append({"t_utc": now_utc(), "weight": state["weight"], "canary": w.__dict__,
                         "stable_requests": window_for(rows, "stable").requests})
        print(timeline[-1], flush=True)
        save("in_progress", [])  # a crash or timeout later still leaves the windows seen so far in the bucket
        return w

    outcome, decisions = run_rollout(observe, set_weight, slo, max_windows=a.max_windows)
    print(save(outcome, decisions), outcome)


if __name__ == "__main__":
    main()
