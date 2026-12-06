"""Concurrent-stream load driver: ramps 1 -> 100 simultaneous requests, reports p50/p95/p99, throughput and cost.

    python -m loadtest.driver --endpoint http://HOST --audio-dir data/degraded/tel_mulaw --platform gke_l4          # plan only
    python -m loadtest.driver --endpoint http://HOST --audio-dir ... --platform gke_l4 --execute --out results/p1

Each level sends `requests_per_level` requests with that many in flight at once. Throughput is reported as requests/s
and as audio-seconds per wall-second (x real time); cost per audio hour = instance price / x-real-time.
Hitting a cloud endpoint costs GPU time, so --execute is required and the estimated cost goes through the cost guard.
"""

from __future__ import annotations

import argparse
import itertools
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench.results import now_utc, percentile, write_result
from common import costguard
from common.config import get, load_config
from loadtest.cost import cost_per_audio_hour

LEVELS = (1, 2, 5, 10, 25, 50, 100)
Send = Callable[[str], tuple[bool, float]]  # path -> (ok, audio_seconds)


def run_level(send: Send, files: list[str], concurrency: int, n_requests: int) -> dict:
    cyc = itertools.cycle(files)
    paths = [next(cyc) for _ in range(n_requests)]

    def one(path: str) -> tuple[float, bool, float]:
        t0 = time.perf_counter()
        try:
            ok, audio_s = send(path)
        except Exception:  # noqa: BLE001
            ok, audio_s = False, 0.0
        return (time.perf_counter() - t0) * 1000.0, ok, audio_s

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        rows = list(ex.map(one, paths))
    wall = max(time.perf_counter() - t_start, 1e-9)
    lat_ok = [r[0] for r in rows if r[1]]
    audio = sum(r[2] for r in rows if r[1])
    return {
        "concurrency": concurrency, "requests": n_requests, "errors": sum(1 for r in rows if not r[1]),
        "p50_ms": percentile(lat_ok, 50), "p95_ms": percentile(lat_ok, 95), "p99_ms": percentile(lat_ok, 99),
        "throughput_rps": len(lat_ok) / wall, "audio_x_realtime": audio / wall, "wall_s": wall,
    }


def run_ladder(send: Send, files: list[str], levels: tuple[int, ...] = LEVELS, requests_per_level: int | None = None) -> list[dict]:
    return [run_level(send, files, c, requests_per_level or max(20, 4 * c)) for c in levels]


def summarise(points: list[dict], instance_usd_per_hour: float, p95_budget_ms: float) -> dict:
    """Pick the highest-throughput level that stays inside the p95 budget with no errors; price it."""
    ok = [p for p in points if p["p95_ms"] <= p95_budget_ms and p["errors"] == 0]
    best = max(ok, key=lambda p: p["audio_x_realtime"]) if ok else None
    return {
        "best_concurrency_within_budget": best["concurrency"] if best else None,
        "max_audio_x_realtime_within_budget": best["audio_x_realtime"] if best else None,
        "cost_per_audio_hour_usd": cost_per_audio_hour(instance_usd_per_hour, best["audio_x_realtime"]) if best else None,
    }


def identity_token(audience: str) -> str:
    """OIDC ID token for a private Cloud Run service: metadata server inside Cloud Run / GCE, gcloud on a laptop."""
    try:
        import google.auth.transport.requests
        from google.oauth2 import id_token

        return id_token.fetch_id_token(google.auth.transport.requests.Request(), audience)
    except Exception:  # noqa: BLE001
        import subprocess

        return subprocess.run(["gcloud", "auth", "print-identity-token", f"--audiences={audience}"], check=True,
                              capture_output=True, text=True).stdout.strip()


def fetch_audio(gcs_dir: str, dest: str, limit: int = 100) -> str:
    """Download up to `limit` .wav files from gs://bucket/prefix into `dest` (a Cloud Run job has no local audio)."""
    from google.cloud import storage

    bucket, _, prefix = gcs_dir.removeprefix("gs://").partition("/")
    Path(dest).mkdir(parents=True, exist_ok=True)
    n = 0
    for blob in storage.Client().list_blobs(bucket, prefix=prefix.rstrip("/") + "/"):
        if blob.name.endswith(".wav"):
            blob.download_to_filename(str(Path(dest) / Path(blob.name).name))
            n += 1
            if n >= limit:
                break
    return dest


def upload_file(local: str, gcs_uri: str) -> None:
    from google.cloud import storage

    bucket, _, name = gcs_uri.removeprefix("gs://").partition("/")
    storage.Client().bucket(bucket).blob(name).upload_from_filename(local)


def http_sender(endpoint: str, client=None, audience: str | None = None, on_response=None) -> Send:
    """`audience` adds a Bearer ID token (private Cloud Run). `on_response(resp, latency_ms)` sees every response."""
    import httpx

    http = client or httpx.Client(timeout=120.0, limits=httpx.Limits(max_connections=256, max_keepalive_connections=256))
    token = {"value": identity_token(audience), "t": time.time()} if audience else None

    def send(path: str) -> tuple[bool, float]:
        headers = {}
        if token:
            if time.time() - token["t"] > 2400:  # ID tokens last 1 h
                token["value"], token["t"] = identity_token(audience), time.time()
            headers["Authorization"] = f"Bearer {token['value']}"
        t0 = time.perf_counter()
        with open(path, "rb") as f:
            r = http.post(f"{endpoint.rstrip('/')}/transcribe", files={"file": (Path(path).name, f, "audio/wav")}, headers=headers)
        if on_response:
            on_response(r, (time.perf_counter() - t0) * 1000.0)
        if r.status_code != 200:
            return False, 0.0
        return True, float(r.json().get("duration_s", 0.0))

    return send


def estimate_cost(cfg: dict, platform: str, levels: tuple[int, ...], requests_per_level: int | None, avg_s_per_req: float = 3.0) -> costguard.CostEstimate:
    n = sum(requests_per_level or max(20, 4 * c) for c in levels)
    hours = max(0.25, n * avg_s_per_req / 3600.0)  # assume ~avg_s_per_req of wall time per request, serial worst case + warmup
    usd = costguard.gpu_hours_cost(hours, get(cfg, f"prices.{platform}_usd_per_hour"))
    return costguard.CostEstimate(f"load test on {platform}", usd, [f"{n} requests, ~{hours:.2f} GPU-hours (upper-bound heuristic)"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--platform", choices=["gke_l4", "cloud_run_l4"], required=True)
    ap.add_argument("--levels", type=int, nargs="*", default=list(LEVELS))
    ap.add_argument("--requests-per-level", type=int, default=None)
    ap.add_argument("--out", default="results/p1")
    ap.add_argument("--audience", default=None, help="Cloud Run service URL: send a Bearer ID token (private service)")
    ap.add_argument("--max-files", type=int, default=100, help="with a gs:// --audio-dir: how many wavs to download")
    ap.add_argument("--upload-to", default=None, help="gs:// prefix: also upload the result JSON there")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--config", default=None)
    costguard.add_args(ap)
    a = ap.parse_args()
    cfg = load_config(a.config)
    levels = tuple(a.levels)
    audio_dir = a.audio_dir
    if audio_dir.startswith("gs://") and a.execute:
        audio_dir = fetch_audio(audio_dir, "/tmp/loadtest_audio", a.max_files)
    files = sorted(str(p) for p in Path(audio_dir).glob("*.wav")) if not audio_dir.startswith("gs://") else ["gs-placeholder.wav"]
    if not files:
        raise SystemExit(f"no wav files in {a.audio_dir}")
    costguard.enforce(estimate_cost(cfg, a.platform, levels, a.requests_per_level), a.approve, get(cfg, "cost.max_usd_without_approve"))
    if not a.execute:
        print(f"dry run: would drive {a.endpoint} at levels {levels} with {len(files)} files")
        return
    points = run_ladder(http_sender(a.endpoint, audience=a.audience), files, levels, a.requests_per_level)
    price = get(cfg, f"prices.{a.platform}_usd_per_hour")
    res = {"schema_version": 1, "kind": "loadtest", "platform": a.platform, "endpoint_label": a.platform,
           "points": points, "price_usd_per_hour": price, "prices_verified": get(cfg, "prices.verified"),
           "summary": summarise(points, price, get(cfg, "gates.p95_latency_budget_ms")),
           "synthetic": False, "created_utc": now_utc()}
    out = write_result(Path(a.out) / f"loadtest_{a.platform}.json", res)
    print(out)
    if a.upload_to:
        upload_file(str(out), f"{a.upload_to.rstrip('/')}/loadtest_{a.platform}.json")


if __name__ == "__main__":
    main()
