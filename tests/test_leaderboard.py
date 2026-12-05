import json

import pytest

from bench.results import write_result
from leaderboard import scorer, site
from leaderboard.scorer import SubmissionError


def test_valid_http_submission():
    assert scorer.validate_submission({"name": "my-model", "type": "http", "endpoint": "https://asr.example.org/v1"})


@pytest.mark.parametrize("url", [
    "http://asr.example.org", "https://localhost/x", "https://127.0.0.1/x", "https://10.0.0.5/x",
    "https://169.254.169.254/computeMetadata", "https://metadata.google.internal/x", "ftp://x.org", "https://[::1]/x",
    "https://svc.cluster.local/x"])
def test_ssrf_style_endpoints_rejected(url):
    with pytest.raises(SubmissionError):
        scorer.validate_submission({"name": "ok-name", "type": "http", "endpoint": url})


@pytest.mark.parametrize("sub", [
    {"name": "Bad Name", "type": "http", "endpoint": "https://a.org"},
    {"name": "ok-name", "type": "shell", "cmd": "rm -rf /"},
    {"name": "ok-name", "type": "faster_whisper", "model": "../../etc/passwd"},
    "not-a-dict"])
def test_bad_submissions_rejected(sub):
    with pytest.raises(SubmissionError):
        scorer.validate_submission(sub)


def test_example_submission_file_is_valid():
    from pathlib import Path

    p = Path(__file__).resolve().parent.parent / "leaderboard" / "submissions" / "example.json"
    assert scorer.validate_submission(json.loads(p.read_text()))


def test_score_submission_http_with_fake_client(tmp_path):
    from unittest.mock import MagicMock

    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    client = MagicMock()
    client.post.return_value = MagicMock(json=lambda: {"text": "kal meeting hai"}, raise_for_status=lambda: None)
    recs = [{"id": "1", "audio": str(wav), "text": "kal meeting hai", "duration_s": 1.0, "source": "pub"}]
    paths = scorer.score_submission({"name": "my-model", "type": "http", "endpoint": "https://a.example.org"}, recs,
                                    ["clean16k"], "test", tmp_path / "out", tmp_path / "deg", http_client=client)
    res = json.loads(paths[0].read_text())
    assert res["runner"] == "my-model" and res["metrics"]["wer"] == 0.0 and res["synthetic"] is False


def _res(runner, cond, wer, mer):
    return {"kind": "bench", "runner": runner, "model_id": runner + "-id", "condition": cond, "split": "test",
            "metrics": {"wer": wer, "mer": mer}, "synthetic": False}


def test_site_empty_says_pending(tmp_path):
    out = site.build(tmp_path / "none", tmp_path / "site")
    assert "pending first run" in out.read_text()


def test_site_sorted_by_mer_and_escapes(tmp_path):
    write_result(tmp_path / "r" / "a.json", _res("worse", "clean16k", 0.5, 0.4))
    write_result(tmp_path / "r" / "b.json", _res("<b>better</b>", "clean16k", 0.3, 0.2))
    html = site.build(tmp_path / "r", tmp_path / "site").read_text()
    assert html.index("better") < html.index("worse")
    assert "<b>better</b>" not in html and "&lt;b&gt;better" in html
    assert "20.0" in html


def test_site_ignores_synthetic(tmp_path):
    r = _res("fake", "clean16k", 0.1, 0.1)
    r["synthetic"] = True
    write_result(tmp_path / "r" / "a.json", r)
    assert "fake" not in site.build(tmp_path / "r", tmp_path / "s").read_text()
