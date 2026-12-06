import json

import pytest

from bench import r1
from data import mucs


def _recs(n=50):
    return [{"id": f"u{i:03d}", "recording": "r", "speaker": "s", "start": 0.0, "end": 5.0, "text": "यहां हम tutorial देखेंगे"}
            for i in range(n)]


def test_mucs_choice_is_seeded_and_filtered():
    recs = _recs() + [{"id": "short", "recording": "r", "speaker": "s", "start": 0, "end": 0.5, "text": "a b c d"},
                      {"id": "oneword", "recording": "r", "speaker": "s", "start": 0, "end": 5, "text": "hi"}]
    a, b = mucs.choose(recs, 10, 7), mucs.choose(recs, 10, 7)
    assert [r["id"] for r in a] == [r["id"] for r in b] and len(a) == 10
    assert not {"short", "oneword"} & {r["id"] for r in a}
    assert [r["id"] for r in a] != [r["id"] for r in mucs.choose(recs, 10, 8)]


def test_mucs_read_kaldi(tmp_path):
    t = tmp_path / "transcripts"
    t.mkdir()
    (t / "text").write_text("a_0 एक दो तीन\n", encoding="utf-8")
    (t / "utt2spk").write_text("a_0 spk1\n")
    (t / "segments").write_text("a_0 rec 1.5 6.5\n")
    r = mucs.read_kaldi(tmp_path)
    assert r == [{"id": "a_0", "recording": "rec", "speaker": "spk1", "start": 1.5, "end": 6.5, "text": "एक दो तीन"}]


class Flaky:
    name, model_id, paid = "flaky", "flaky", False

    def __init__(self):
        self.calls = {}

    def transcribe(self, path, record=None):
        n = self.calls[record["id"]] = self.calls.get(record["id"], 0) + 1
        if n == 1:
            raise RuntimeError("boom")
        return "ok " + record["id"]


def test_transcribe_retries_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(r1, "CACHE", tmp_path)
    monkeypatch.setattr(r1.time, "sleep", lambda s: None)
    recs = [{"id": f"u{i}", "audio": "x.wav", "text": "t", "duration_s": 1.0} for i in range(3)]
    rn = Flaky()
    r1.transcribe(rn, recs, "clean16k", lambda rec, cond: rec["audio"], 2)
    assert set(r1.load_cache("flaky", "clean16k")) == {"u0", "u1", "u2"} and all(v == 2 for v in rn.calls.values())
    r1.transcribe(rn, recs, "clean16k", lambda rec, cond: rec["audio"], 2)  # nothing left to do
    assert all(v == 2 for v in rn.calls.values())
    lines = (tmp_path / "flaky__clean16k.jsonl").read_text().splitlines()
    assert len(lines) == 3 and json.loads(lines[0])["hyp"].startswith("ok ")


def test_retries_give_up(monkeypatch):
    monkeypatch.setattr(r1.time, "sleep", lambda s: None)
    with pytest.raises(ValueError):
        r1.with_retries(lambda: (_ for _ in ()).throw(ValueError("x")), tries=3)
