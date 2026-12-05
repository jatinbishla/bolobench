import json

import pytest

from pipelines import gate


def res(wer, p95, cond="clean16k", split="test"):
    return {"kind": "bench", "condition": cond, "split": split, "metrics": {"wer": wer}, "latency_ms": {"p95": p95}}


def test_passes_within_tolerance():
    r = gate.evaluate([res(0.304, 500)], [res(0.300, 500)], 0.5, 3000)
    assert r.passed and not r.reasons


def test_exactly_at_threshold_passes_and_just_over_fails():
    assert gate.evaluate([res(0.305, 1)], [res(0.300, 1)], 0.5, 3000).passed
    r = gate.evaluate([res(0.3051, 1)], [res(0.300, 1)], 0.5, 3000)
    assert not r.passed and "regressed" in r.reasons[0]


def test_improvement_passes():
    assert gate.evaluate([res(0.25, 1)], [res(0.30, 1)], 0.5, 3000).passed


def test_latency_budget_fails():
    r = gate.evaluate([res(0.2, 3500)], [res(0.3, 100)], 0.5, 3000)
    assert not r.passed and "p95" in r.reasons[0]


def test_no_baseline_skips_wer_but_says_so():
    r = gate.evaluate([res(0.9, 100)], None, 0.5, 3000)
    assert r.passed and any("skipped" in n for n in r.notes)


def test_missing_candidate_fails():
    assert not gate.evaluate([], [res(0.3, 1)], 0.5, 3000).passed


def test_each_condition_checked_independently():
    cand = [res(0.30, 1, "clean16k"), res(0.50, 1, "tel_mulaw")]
    base = [res(0.30, 1, "clean16k"), res(0.40, 1, "tel_mulaw")]
    r = gate.evaluate(cand, base, 0.5, 3000)
    assert not r.passed and "tel_mulaw" in r.reasons[0]


def test_cli_exit_codes(tmp_path):
    for name, wer in (("cand", 0.40), ("base", 0.30)):
        d = tmp_path / name
        d.mkdir()
        (d / "a.json").write_text(json.dumps(res(wer, 100)))
    assert gate.main(["--candidate", str(tmp_path / "cand"), "--baseline", str(tmp_path / "base")]) == 1
    assert gate.main(["--candidate", str(tmp_path / "base"), "--baseline", str(tmp_path / "base")]) == 0


def test_pipeline_compiles_and_has_expected_stages(tmp_path):
    pytest.importorskip("kfp")
    from pipelines.pipeline import compile_pipeline

    out = compile_pipeline(tmp_path / "p.json")
    txt = out.read_text()
    for stage in ("train-op", "export-op", "bench-op", "gate-op", "register-op", "canary-op"):
        assert stage in txt
    assert "NVIDIA_L4" in txt
    assert "pipelines.gate" in txt


def test_register_dry_run_and_upload_args():
    from common.config import load_config
    from pipelines import register

    args = register.build_upload_args(load_config(), "gs://b/m", "v1.0", "img")
    assert args["artifact_uri"] == "gs://b/m" and args["labels"]["version"] == "v1-0"
    assert register.register(args) == "dry-run"
    seen = {}

    class M:
        resource_name = "projects/x/models/1"

    def up(**kw):
        seen.update(kw)
        return M()

    assert register.register(args, execute=True, uploader=up) == "projects/x/models/1"
    assert "project" not in seen
