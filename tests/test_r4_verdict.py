from bench import r4_verdict as v
from tests.test_report import _r4_files


def _load(tmp_path, **kw):
    from bench.results import load_results

    _r4_files(tmp_path, **kw)
    return v.compute(load_results(tmp_path))


def test_criteria_values_and_limits(tmp_path):
    out = _load(tmp_path)
    by = {c["id"]: c for c in out["criteria"]}
    assert by["1"]["pass"] is True and by["1"]["value"] == 18.0 and by["1"]["limit"] == 20.0
    assert by["2a"]["pass"] is True and by["2b"]["value"] == 40.0 and by["2b"]["limit"] == 45.0
    assert by["3a"]["pass"] is True and by["3b"]["limit"] == 25.6 and by["3b"]["pass"] is True
    assert by["4"]["pass"] is True and by["4"]["zero_shot_dev_mer_available_for"] == ["mucs"]
    assert out["verdict"] == "success"


def test_incomplete_when_a_criterion_has_no_data(tmp_path):
    from bench.results import load_results

    _r4_files(tmp_path)
    rows = [r for r in load_results(tmp_path) if not (r.get("runner") == "whisper-small-lora-r4-ct2" and r.get("condition") == "tel_snr10")]
    assert v.compute(rows)["verdict"] == "incomplete"


def test_verdict_rules(tmp_path):
    from bench.results import load_results

    _r4_files(tmp_path)
    rows = load_results(tmp_path)

    def setmer(exp, runner, cond, val):
        for r in rows:
            if r.get("experiment") == exp and r.get("runner") == runner and r["condition"] == cond:
                r["metrics"]["mer"] = val

    assert v.compute(rows)["verdict"] == "success"
    setmer("R4-test", "whisper-small-lora-r4", "clean16k", 0.37)  # 3 fails, 1 and 2 met -> partial
    out = v.compute(rows)
    assert {c["id"]: c["pass"] for c in out["criteria"]}["3a"] is False and out["verdict"] == "partial"
    setmer("HO", "whisper-small-lora-r4-ct2", "clean16k", 0.30)
    setmer("HO", "whisper-small-lora-r4-ct2", "tel_mulaw", 0.30)  # neither 1 nor 2 -> failure
    assert v.compute(rows)["verdict"] == "failure"


def test_zero_shot_regression_fails_criterion_4(tmp_path):
    from bench.results import load_results

    _r4_files(tmp_path)
    rows = load_results(tmp_path)
    for r in rows:
        if r.get("kind") == "sweep":
            r["baseline"]["mer"] = 0.2
    c4 = next(c for c in v.compute(rows)["criteria"] if c["id"] == "4")
    assert c4["pass"] is False and "mucs" in c4["worse_than_zero_shot"]
