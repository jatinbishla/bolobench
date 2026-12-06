import pytest

from serve import canary as c

SLO = c.Slo(availability_target=0.99, latency_p95_ms=1000, fast_burn_threshold=10, healthy_windows_to_promote=3,
            steps=(10, 50, 100))
GOOD = c.Window(requests=200, errors=0, p95_ms=400)


def test_burn_rate_math():
    # 2 errors / 100 = 2% observed; budget 1% -> 2x
    assert c.burn_rate(c.Window(100, 2, 100), SLO) == pytest.approx(2.0)
    assert c.burn_rate(c.Window(0, 0, 0), SLO) == 0.0


def test_fast_burn_rolls_back():
    d = c.decide(c.Window(200, 30, 400), 2, 10, SLO)  # 15% errors -> 15x >= 10x
    assert d.action == "rollback" and "burn" in d.reason


def test_latency_slo_breach_rolls_back():
    assert c.decide(c.Window(200, 0, 1500), 0, 10, SLO).action == "rollback"


def test_small_window_holds_not_rolls_back():
    d = c.decide(c.Window(10, 10, 5000), 0, 10, SLO)
    assert d.action == "hold" and "requests" in d.reason


def test_slow_burn_holds_and_is_not_healthy():
    d = c.decide(c.Window(200, 4, 400), 2, 10, SLO)  # 2% -> 2x: above budget, below fast burn
    assert d.action == "hold" and not d.healthy


def test_promotion_after_three_healthy_windows():
    assert c.decide(GOOD, 0, 10, SLO).action == "hold"
    assert c.decide(GOOD, 1, 10, SLO).action == "hold"
    d = c.decide(GOOD, 2, 10, SLO)
    assert d.action == "promote" and d.next_weight == 50
    assert c.decide(GOOD, 2, 50, SLO).next_weight == 100


def test_simulate_good_canary_promotes_fully():
    ds = c.simulate([GOOD] * 6, SLO)
    assert [d.action for d in ds] == ["hold", "hold", "promote", "hold", "hold", "promote"]
    assert ds[-1].next_weight == 100


def test_simulate_bad_canary_is_caught_and_rolled_back():
    bad = c.Window(200, 40, 400)
    ds = c.simulate([GOOD, GOOD, GOOD, GOOD, bad, GOOD], SLO)
    assert ds[-1].action == "rollback" and len(ds) == 5


def test_run_rollout_sets_weights_and_rolls_back_to_zero():
    weights = []
    windows = iter([GOOD, GOOD, GOOD, c.Window(200, 60, 300)])
    outcome, ds = c.run_rollout(lambda: next(windows), weights.append, SLO)
    assert outcome == "rolled_back" and weights == [10, 50, 0]


def test_run_rollout_promotes():
    weights = []
    outcome, _ = c.run_rollout(lambda: GOOD, weights.append, SLO)
    assert outcome == "promoted" and weights == [10, 50, 100]


def test_run_rollout_timeout_when_traffic_too_low():
    outcome, _ = c.run_rollout(lambda: c.Window(1, 0, 10), lambda w: None, SLO, max_windows=3)
    assert outcome == "timeout"


def test_window_from_scrapes():
    before = ('bolobench_requests_total{model="x"} 10\nbolobench_errors_total{model="x"} 1\n'
              'bolobench_request_latency_seconds_bucket{model="x",le="1.0"} 9\n'
              'bolobench_request_latency_seconds_bucket{model="x",le="+Inf"} 10\n')
    after = ('bolobench_requests_total{model="x"} 110\nbolobench_errors_total{model="x"} 6\n'
             'bolobench_request_latency_seconds_bucket{model="x",le="1.0"} 99\n'
             'bolobench_request_latency_seconds_bucket{model="x",le="+Inf"} 110\n')
    w = c.window_from_scrapes(before, after)
    assert (w.requests, w.errors) == (100, 5)
    # 90 of 100 requests <= 1 s, so p95 falls in the +Inf bucket -> reported as 2x the last finite bound
    assert w.p95_ms == pytest.approx(2000.0)


def test_rollback_commands_dry_and_executed():
    calls = []
    cmds = c.rollback("ns", "route", "stable", "canary", execute=False, runner=lambda *a, **k: calls.append(a))
    assert calls == [] and cmds[1][-1] == "--replicas=0"
    assert '"weight": 0' in cmds[0][-1] and '"weight": 100' in cmds[0][-1]
    c.rollback("ns", "route", "stable", "canary", execute=True, runner=lambda *a, **k: calls.append(a))
    assert len(calls) == 2


def test_slo_from_config():
    from common.config import load_config

    s = c.Slo.from_config(load_config())
    assert s.steps == (10, 50, 100) and s.fast_burn_threshold == 14.4


def test_cloudrun_weights_command_and_rollback_to_stable_only():
    from serve.canary import cloudrun_set_weights

    ran = []
    cmd = cloudrun_set_weights("svc", "r1", "rev-a", "rev-b", 10, execute=True, runner=lambda c, check: ran.append(c))
    assert "--to-revisions=rev-a=90,rev-b=10" in cmd and ran == [cmd]
    assert "--to-revisions=rev-a=100" in cloudrun_set_weights("svc", "r1", "rev-a", "rev-b", 0)
