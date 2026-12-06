import json

from bench.results import write_result
from report import build_report as br


def bench(runner, cond, wer, mer, split="test", synthetic=False):
    return {"kind": "bench", "runner": runner, "model_id": runner, "condition": cond, "split": split,
            "synthetic": synthetic, "latency_ms": {"p50": 100.0, "p95": 200.0},
            "metrics": {"wer": wer, "cer": 0.1, "mer": mer, "switch_point_error": 0.5,
                        "entity_error": {"rate": 0.2}, "per_language_error": {"hi": {"rate": 0.3}, "en": {"rate": 0.4}}}}


def test_empty_results_are_all_placeholders(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"x\n{br.START}\nold\n{br.END}\ny\n")
    text = br.build(tmp_path / "none", tmp_path / "REPORT.md", tmp_path / "charts", readme)
    assert text.splitlines().count(br.PENDING) == 5
    assert not list((tmp_path / "charts").glob("*.png")) if (tmp_path / "charts").exists() else True
    body = readme.read_text()
    assert "old" not in body and body.startswith("x\n") and body.endswith("y\n")
    assert body.count("pending first run") == 5


def test_no_numbers_invented_when_empty(tmp_path):
    import re

    text = br.build(tmp_path / "none", tmp_path / "R.md", tmp_path / "c", None)
    assert not re.search(r"\d+\.\d|\d%|\$\d", text)


def test_synthetic_results_ignored(tmp_path):
    write_result(tmp_path / "r" / "a.json", bench("fake", "clean16k", 0.9, 0.9, synthetic=True))
    text = br.build(tmp_path / "r", tmp_path / "R.md", tmp_path / "c", None)
    assert "fake" not in text and "Result files read: 0" in text


def test_r1_table_and_charts_from_results(tmp_path):
    r = tmp_path / "r"
    write_result(r / "a.json", bench("chirp", "clean16k", 0.31, 0.25))
    write_result(r / "b.json", bench("chirp", "tel_mulaw", 0.45, 0.38))
    write_result(r / "c.json", bench("whisper-small", "clean16k", 0.52, 0.41))
    text = br.build(r, tmp_path / "R.md", tmp_path / "c", None)
    assert "| chirp | clean16k | 31.0 |" in text and "| whisper-small | clean16k | 52.0 |" in text
    assert "lowest clean16k MER" in text
    assert (tmp_path / "c" / "r1_mer_by_condition.png").stat().st_size > 1000
    assert (tmp_path / "c" / "r1_switch_point.png").exists()
    assert "R2" in text and br.PENDING in text  # other sections still pending


def test_r2_r3_p1_p2_sections(tmp_path):
    r = tmp_path / "r"
    write_result(r / "sweep.json", {"kind": "sweep", "baseline": {"wer": 0.9, "mer": 0.8, "switch_point_error": 0.7}, "points": [{"hours": 1, "wer": 0.6, "mer": 0.5},
                                                              {"hours": 10, "wer": 0.4, "mer": 0.3}]})
    write_result(r / "r3.json", {"kind": "r3", "points": [
        {"quantization": "int8", "wer": 0.3, "latency_p50_ms": 100, "latency_p95_ms": 150, "memory_mb": 600},
        {"quantization": "float16", "wer": 0.29, "latency_p50_ms": 120, "latency_p95_ms": 180, "memory_mb": 1100}]})
    write_result(r / "lt.json", {"kind": "loadtest", "platform": "gke_l4", "prices_verified": False,
                                 "points": [{"concurrency": 1, "p95_ms": 100, "audio_x_realtime": 5.0},
                                            {"concurrency": 8, "p95_ms": 400, "audio_x_realtime": 20.0}],
                                 "summary": {"best_concurrency_within_budget": 8, "max_audio_x_realtime_within_budget": 20.0,
                                             "cost_per_audio_hour_usd": 0.05}})
    write_result(r / "c.json", {"kind": "canary", "outcome": "rolled_back", "timeline": [
        {"weight": 10, "error_ratio": 0.0, "p95_ms": 300, "action": "hold"},
        {"weight": 10, "error_ratio": 0.4, "p95_ms": 300, "action": "rollback"}]})
    text = br.build(r, tmp_path / "R.md", tmp_path / "c", None)
    assert br.PENDING not in text.split("## R2")[1].split("## R3")[0]
    assert "$0.050 per audio hour" in text and "rolled_back" in text
    for name in ("r2_wer_vs_hours", "r3_accuracy_latency", "p1_loadtest", "p2_canary_timeline"):
        assert (tmp_path / "c" / f"{name}.png").exists()


def test_json_files_without_kind_ignored(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"hello": 1}))
    assert br.build(tmp_path, tmp_path / "R.md", tmp_path / "c", None).splitlines().count(br.PENDING) == 5
