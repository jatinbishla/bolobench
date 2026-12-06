import threading
import time

import pytest

from common import costguard
from common.config import load_config
from loadtest import driver
from loadtest.cost import cost_per_audio_hour, instances_for_concurrency, monthly_cost


def test_cost_per_audio_hour_hand_checked():
    # $1.00/h instance at 20x real time: 20 audio-hours per wall-hour -> $0.05 per audio hour
    assert cost_per_audio_hour(1.0, 20.0) == pytest.approx(0.05)
    assert cost_per_audio_hour(1.2, 0.5) == pytest.approx(2.4)
    assert cost_per_audio_hour(1.0, 0.0) == float("inf")


def test_capacity_helpers():
    assert instances_for_concurrency(100, 8) == 13
    assert instances_for_concurrency(8, 8) == 1
    assert monthly_cost(1.0, 2, 24, 30) == pytest.approx(1440.0)


def fake_send(delay=0.01, fail_every=0):
    n = {"i": 0}
    lock = threading.Lock()

    def send(path):
        time.sleep(delay)
        with lock:
            n["i"] += 1
            i = n["i"]
        if fail_every and i % fail_every == 0:
            return False, 0.0
        return True, 3.0

    return send


def test_run_level_counts_and_percentiles():
    r = driver.run_level(fake_send(0.01), ["a.wav"], concurrency=4, n_requests=40)
    assert r["requests"] == 40 and r["errors"] == 0
    assert r["p95_ms"] >= r["p50_ms"] >= 9.0
    # 40 requests x 3 s audio = 120 audio-s over the wall time
    assert r["audio_x_realtime"] == pytest.approx(120.0 / r["wall_s"], rel=1e-6)


def test_errors_are_counted_and_excluded_from_latency():
    r = driver.run_level(fake_send(0.001, fail_every=4), ["a.wav"], 2, 20)
    assert r["errors"] == 5


def test_exceptions_count_as_errors():
    def boom(path):
        raise RuntimeError("x")

    assert driver.run_level(boom, ["a"], 2, 6)["errors"] == 6


def test_concurrency_raises_throughput_for_io_bound_server():
    a = driver.run_level(fake_send(0.02), ["a"], 1, 20)
    b = driver.run_level(fake_send(0.02), ["a"], 10, 20)
    assert b["throughput_rps"] > 3 * a["throughput_rps"]


def test_ladder_levels():
    pts = driver.run_ladder(fake_send(0.0), ["a"], levels=(1, 2, 5), requests_per_level=5)
    assert [p["concurrency"] for p in pts] == [1, 2, 5]


def test_summarise_picks_best_within_budget_and_prices_it():
    pts = [{"concurrency": 1, "p95_ms": 100, "errors": 0, "audio_x_realtime": 5.0},
           {"concurrency": 8, "p95_ms": 900, "errors": 0, "audio_x_realtime": 20.0},
           {"concurrency": 32, "p95_ms": 5000, "errors": 0, "audio_x_realtime": 40.0},
           {"concurrency": 16, "p95_ms": 1000, "errors": 3, "audio_x_realtime": 30.0}]
    s = driver.summarise(pts, 1.0, 3000)
    assert s["best_concurrency_within_budget"] == 8
    assert s["cost_per_audio_hour_usd"] == pytest.approx(0.05)
    assert driver.summarise([{"concurrency": 1, "p95_ms": 9999, "errors": 0, "audio_x_realtime": 1}], 1, 3000)[
        "best_concurrency_within_budget"] is None


def test_http_sender_against_serve_app(tmp_path):
    from fastapi.testclient import TestClient

    from serve.app import create_app

    class B:
        model_id = "m"

        def transcribe(self, audio):
            return "x", 2.0

    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFFabcd")
    send = driver.http_sender("http://testserver", client=TestClient(create_app(B())))
    assert send(str(wav)) == (True, 2.0)


def test_load_test_cost_guard_blocks_huge_runs():
    cfg = load_config()
    small = driver.estimate_cost(cfg, "gke_l4", (1, 2, 5), None)
    assert small.usd < 25
    huge = driver.estimate_cost(cfg, "gke_l4", (100,), 10_000_000)
    with pytest.raises(costguard.CostGuardError):
        costguard.check(huge)


def test_canary_drill_window_attribution_and_rollback():
    from loadtest.canary_drill import window_for
    from serve.canary import Slo, run_rollout

    rows = [("stable", True, 100.0)] * 100 + [("canary", False, 50.0)] * 30 + [("canary", True, 120.0)] * 70
    w = window_for(rows, "canary")
    assert (w.requests, w.errors) == (100, 30) and w.p95_ms == 120.0
    weights = []
    outcome, _ = run_rollout(lambda: w, weights.append, Slo())
    assert outcome == "rolled_back" and weights == [10, 0]


def test_canary_drill_requires_upload_when_run_as_job(monkeypatch):
    import sys

    from loadtest import canary_drill

    monkeypatch.setattr(sys, "argv", ["canary_drill", "--endpoint", "http://x", "--audio-dir", "gs://b/audio", "--service", "s",
                                      "--region", "r", "--stable", "a", "--canary", "b", "--execute"])
    with pytest.raises(SystemExit):
        canary_drill.main()
