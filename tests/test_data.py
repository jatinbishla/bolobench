import json
import wave
from pathlib import Path

import numpy as np
import pytest

from data import datasets, degrade, fetch, manifest, synth
from data.audio import read_wav, wav_info
from data.normalise import normalise_file
from data.recorder import server as recorder
from tests.conftest import needs_ffmpeg


# ---- datasets / fetchers -------------------------------------------------------------------------------------
def test_registry_ids_unique_and_fields_present():
    ids = [d.id for d in datasets.REGISTRY]
    assert len(ids) == len(set(ids))
    for d in datasets.REGISTRY:
        assert d.url.startswith("https://") and d.licence and d.size


def test_usable_requires_all_three_permissions():
    assert datasets.BY_ID["mucs2021_hi_en"].usable
    assert datasets.BY_ID["fleurs_hi"].usable
    for bad in ("hiacc", "noisy_hinglish_asr", "datacatalyst_sample", "vistaar", "sonexis_hinglish"):
        assert not datasets.BY_ID[bad].usable and datasets.BY_ID[bad].status == "excluded: licence"


def test_fetch_refuses_excluded_and_unknown():
    with pytest.raises(fetch.ExcludedError):
        fetch.plan("hiacc")
    with pytest.raises(KeyError):
        fetch.plan("nope")


def test_fetch_dry_run_downloads_nothing(tmp_path, capsys):
    steps = fetch.fetch("mucs2021_hi_en", tmp_path)
    assert any("Hindi-English_test" in s for s in steps)
    assert list(tmp_path.iterdir()) == []


def test_fetch_large_needs_flag(tmp_path):
    with pytest.raises(RuntimeError, match="yes-large"):
        fetch.fetch("mucs2021_hi_en", tmp_path, execute=True)


def test_datasets_md_in_sync():
    md = (Path(__file__).resolve().parent.parent / "data" / "DATASETS.md").read_text()
    assert md == datasets.to_markdown(), "run: python -m data.datasets --write-md"


# ---- synthetic sample / normaliser / degradation -----------------------------------------------------------
@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    return synth.make_sample(tmp_path_factory.mktemp("sample"), seconds=2.0)


@needs_ffmpeg
def test_synthetic_sample_shape(sample):
    recs = manifest.read_jsonl(sample)
    assert len(recs) == len(synth.PAIRS) + 2
    assert wav_info(recs[0]["audio"]) == {"sample_rate": 16000, "channels": 1, "duration_s": pytest.approx(2.0, abs=0.05)}


@needs_ffmpeg
def test_normaliser_outputs_16k_and_8k(sample, tmp_path):
    rec = manifest.read_jsonl(sample)[0]
    out = normalise_file(rec["audio"], tmp_path)
    assert wav_info(out["16k"])["sample_rate"] == 16000
    assert wav_info(out["8k"])["sample_rate"] == 8000
    assert wav_info(out["8k"])["channels"] == 1
    assert wav_info(out["8k"])["duration_s"] == pytest.approx(2.0, abs=0.05)


@needs_ffmpeg
@pytest.mark.parametrize("cond", sorted(degrade.CONDITIONS))
def test_degradation_output_rate_and_duration(sample, tmp_path, cond):
    rec = manifest.read_jsonl(sample)[0]
    out = degrade.degrade_file(rec["audio"], tmp_path, cond, seed=1)
    info = wav_info(out)
    assert info["sample_rate"] == 8000 and info["channels"] == 1
    assert info["duration_s"] == pytest.approx(2.0, abs=0.05)


def test_drop_frames_fraction_and_determinism():
    x = np.ones(8000 * 10, dtype=np.float32)  # 10 s -> 500 frames of 20 ms
    y, k = degrade.drop_frames(x, 0.10, seed=3)
    assert k == 50
    zero_frames = sum(1 for f in range(500) if not y[f * 160:(f + 1) * 160].any())
    assert zero_frames == 50
    y2, _ = degrade.drop_frames(x, 0.10, seed=3)
    assert np.array_equal(y, y2)
    assert degrade.drop_frames(x, 0.0)[1] == 0


@pytest.mark.parametrize("snr", [20.0, 10.0])
def test_noise_hits_target_snr(snr):
    t = np.arange(80000) / 8000
    x = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    y = degrade.add_noise(x, snr, seed=0)
    assert degrade.measured_snr_db(x, y) == pytest.approx(snr, abs=0.3)


@needs_ffmpeg
def test_mulaw_quantises_but_stays_close(sample, tmp_path):
    rec = manifest.read_jsonl(sample)[0]
    out = degrade.mulaw_roundtrip(rec["audio"], tmp_path / "m.wav")
    x, sr = read_wav(out)
    assert sr == 8000 and np.abs(x).max() > 0.1


def test_unknown_condition(tmp_path):
    with pytest.raises(KeyError):
        degrade.degrade_file("x.wav", tmp_path, "tel_nope")


# ---- manifest --------------------------------------------------------------------------------------------------
def _records(n_speakers=10, per=5):
    return [{"id": f"u{s}_{i}", "speaker": f"s{s}", "audio": "x.wav", "text": "t", "source": "pub"}
            for s in range(n_speakers) for i in range(per)]


def test_splits_have_no_speaker_leakage():
    m = manifest.build_manifest(_records())
    by_spk = {}
    for r in m:
        by_spk.setdefault(r["speaker"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by_spk.values())
    assert {r["split"] for r in m} == {"train", "dev", "test"}


def test_split_is_deterministic():
    a = manifest.build_manifest(_records(), seed=7)
    b = manifest.build_manifest(_records(), seed=7)
    assert a == b


def test_heldout_never_in_public_splits():
    recs = _records() + [{"id": "h1", "speaker": "me", "audio": "x.wav", "text": "t", "source": "heldout"}]
    m = manifest.build_manifest(recs)
    assert [r["split"] for r in m if r["speaker"] == "me"] == ["heldout"]
    assert all(r["split"] != "heldout" for r in m if r["speaker"] != "me")


def test_leakage_detector_fires():
    bad = [{"id": "a", "speaker": "s", "split": "train", "source": "pub"},
           {"id": "b", "speaker": "s", "split": "test", "source": "pub"}]
    with pytest.raises(ValueError, match="leakage"):
        manifest.check_no_leakage(bad)
    bad2 = [{"id": "a", "speaker": "s", "split": "train", "source": "pub"},
            {"id": "b", "speaker": "s", "split": "heldout", "source": "heldout"}]
    with pytest.raises(ValueError, match="held-out"):
        manifest.check_no_leakage(bad2)


def test_manifest_roundtrip_jsonl(tmp_path):
    m = manifest.build_manifest(_records(4, 2))
    p = tmp_path / "m.jsonl"
    manifest.write_jsonl(p, m)
    assert manifest.read_jsonl(p) == m


# ---- recorder --------------------------------------------------------------------------------------------------
def test_prompts_file_has_enough_varied_prompts():
    ps = recorder.load_prompts()
    assert len(ps) >= 150
    assert len({p["id"] for p in ps}) == len(ps)
    texts = [p["text"] for p in ps]
    assert len(set(texts)) == len(texts)
    assert sum(any("ऀ" <= c <= "ॿ" for c in t) for t in texts) > 60  # Devanagari present
    assert sum(not any("ऀ" <= c <= "ॿ" for c in t) for t in texts) > 30  # fully romanised
    assert sum(any(c.isdigit() for c in t) or "सौ" in t or "हज़ार" in t for t in texts) > 5
    assert any(p["entities"] for p in ps)


def test_recorder_upsert(tmp_path):
    rec = {"id": "hb_000", "text": "a"}
    recorder.upsert_record(tmp_path, rec)
    recorder.upsert_record(tmp_path, {"id": "hb_000", "text": "b"})
    recorder.upsert_record(tmp_path, {"id": "hb_001", "text": "c"})
    rows = [json.loads(x) for x in (tmp_path / "heldout.jsonl").read_text().splitlines()]
    assert [r["text"] for r in rows] == ["b", "c"]
    assert recorder.status(tmp_path)["recorded"] == ["hb_000", "hb_001"]


@needs_ffmpeg
def test_recorder_http_roundtrip(tmp_path, sample):
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from urllib.parse import quote

    prompts = recorder.load_prompts()[:3]
    srv = ThreadingHTTPServer(("127.0.0.1", 0), recorder.make_handler(tmp_path, prompts, "me"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        got = json.load(urllib.request.urlopen(base + "/api/prompts"))
        assert len(got["prompts"]) == 3 and got["speaker"] == "me"
        audio = Path(manifest.read_jsonl(sample)[0]["audio"]).read_bytes()
        req = urllib.request.Request(f"{base}/api/save?id=hb_000&text={quote('kal meeting hai')}", data=audio, method="POST")
        assert json.load(urllib.request.urlopen(req))["ok"]
        with wave.open(str(tmp_path / "audio" / "hb_000.wav")) as w:
            assert w.getframerate() == 16000
        row = json.loads((tmp_path / "heldout.jsonl").read_text().splitlines()[0])
        assert row["source"] == "heldout" and row["text"] == "kal meeting hai"
    finally:
        srv.shutdown()
