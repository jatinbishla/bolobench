import json
from unittest.mock import MagicMock

import pytest

from bench import results as results_mod
from bench.run import estimate_cost, make_resolver, run_all, run_condition
from bench.runners.impl import ChirpRunner, GeminiRunner, MockRunner, ServedRunner, WhisperLocalRunner, build_runner
from common import costguard
from common.cloud import GeminiClient, SttClient
from common.config import get, load_config
from data import manifest, synth
from tests.conftest import needs_ffmpeg


@pytest.fixture(scope="module")
def recs(tmp_path_factory):
    p = synth.make_sample(tmp_path_factory.mktemp("s"), seconds=1.0)
    return manifest.build_manifest(manifest.read_jsonl(p))


def test_config_values_come_from_file():
    cfg = load_config()
    assert get(cfg, "models.chirp.model")
    assert get(cfg, "gcp.project")
    with pytest.raises(KeyError):
        get(cfg, "nope.nothing")
    assert get(cfg, "nope.nothing", 5) == 5


def test_no_hardcoded_model_ids_in_code():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    for f in list((root / "bench").rglob("*.py")) + list((root / "common").rglob("*.py")):
        txt = f.read_text()
        for needle in ("gemini-2", "gemini-3", "chirp_2", "chirp_3\"", "chirp_3'"):
            assert needle not in txt, f"{f} hard-codes {needle}"


def test_percentile():
    assert results_mod.percentile([1, 2, 3, 4, 5], 50) == 3
    assert results_mod.percentile([10], 95) == 10
    assert results_mod.percentile([], 50) == 0.0
    assert results_mod.percentile([0, 100], 95) == pytest.approx(95)


def test_mock_run_condition_clean(recs):
    test = manifest.select(recs, "test")
    res = run_condition(MockRunner(), test, "clean16k", make_resolver("unused"), "test", "synthetic-sample")
    assert res["synthetic"] is True and res["kind"] == "bench"
    assert res["metrics"]["n_utterances"] == len(test)
    for k in ("wer", "cer", "mer", "switch_point_error", "entity_error"):
        assert k in res["metrics"]
    assert res["latency_ms"]["p95"] >= res["latency_ms"]["p50"] >= 0


@needs_ffmpeg
def test_run_all_writes_json_for_telephony_conditions(recs, tmp_path):
    test = manifest.select(recs, "test")
    paths = run_all([MockRunner()], test, ["clean16k", "tel_mulaw", "tel_loss5"], make_resolver(tmp_path / "deg"),
                    "test", "synthetic-sample", tmp_path / "out")
    assert len(paths) == 3
    data = json.loads(paths[1].read_text())
    assert data["condition"] == "tel_mulaw" and data["schema_version"] == 1


def test_load_results_skips_synthetic(recs, tmp_path):
    test = manifest.select(recs, "test")
    res = run_condition(MockRunner(), test, "clean16k", make_resolver("x"), "test", "d")
    results_mod.write_result(tmp_path / "a.json", res)
    assert results_mod.load_results(tmp_path) == []
    assert len(results_mod.load_results(tmp_path, include_synthetic=True)) == 1


def test_chirp_runner_uses_wrapper_and_costs():
    client = MagicMock(spec=SttClient)
    client.model = "chirp_x"
    client.recognize.return_value = "namaste duniya"
    r = ChirpRunner(client, 0.02)
    assert r.transcribe("a.wav") == "namaste duniya"
    client.recognize.assert_called_once_with("a.wav")
    assert r.cost_usd(600) == pytest.approx(0.2) and r.model_id == "chirp_x"


def test_gemini_runner_uses_wrapper():
    client = MagicMock(spec=GeminiClient)
    client.model = "gem"
    client.transcribe.return_value = "hello"
    assert GeminiRunner(client, 0.01).transcribe("a.wav") == "hello"


def test_whisper_runner_with_fake_model(monkeypatch):
    monkeypatch.setattr("bench.runners.impl._decode_16k", lambda p: p)
    seg = MagicMock(text=" kal meeting hai ")
    model = MagicMock()
    model.transcribe.return_value = ([seg, seg], None)
    r = WhisperLocalRunner("tiny", model=model)
    assert r.transcribe("a.wav") == "kal meeting hai kal meeting hai"
    assert not r.paid


def test_build_runner_from_config_uses_config_model_ids():
    cfg = load_config()
    assert build_runner("chirp", cfg).model_id == cfg["models"]["chirp"]["model"]
    assert build_runner("gemini", cfg).model_id == cfg["models"]["gemini"]["model"]
    assert build_runner("whisper_small", cfg).name == "whisper-small"
    with pytest.raises(KeyError):
        build_runner("unknown", cfg)


def test_cost_estimate_and_guard_for_paid_runners(recs):
    cfg = load_config()
    test = manifest.select(recs, "test")
    est = estimate_cost([build_runner("chirp", cfg), MockRunner()], test, ["clean16k", "tel_mulaw"])
    assert est.usd > 0
    # same estimate scaled to a huge corpus must be refused without --approve
    huge = [{"duration_s": 3600.0}] * 400  # 400 h
    big = estimate_cost([build_runner("chirp", cfg)], huge, ["clean16k"])
    assert big.usd > 25
    with pytest.raises(costguard.CostGuardError):
        costguard.check(big)


def test_bigquery_loader_is_mocked_and_skips_synthetic(recs):
    test = manifest.select(recs, "test")
    res = run_condition(MockRunner(), test, "clean16k", make_resolver("x"), "test", "d")
    loader = MagicMock()
    loader.insert_rows.return_value = []
    assert results_mod.load_to_bigquery([res], loader) == 0
    loader.insert_rows.assert_not_called()
    res["synthetic"] = False
    assert results_mod.load_to_bigquery([res], loader) == 1
    row = loader.insert_rows.call_args[0][0][0]
    assert row["runner"] == "mock" and row["wer"] == res["metrics"]["wer"]
    loader.insert_rows.return_value = [{"errors": "x"}]
    with pytest.raises(RuntimeError):
        results_mod.load_to_bigquery([res], loader)


def test_served_runner_against_fake_http():
    client = MagicMock()
    client.post.return_value = MagicMock(json=lambda: {"text": "ok"}, raise_for_status=lambda: None)
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        f.write(b"RIFF")
        f.flush()
        assert ServedRunner("http://x/", client=client).transcribe(f.name) == "ok"
    assert client.post.call_args[0][0] == "http://x/transcribe"
