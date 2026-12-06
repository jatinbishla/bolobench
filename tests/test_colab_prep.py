import json
import subprocess
import wave

import numpy as np
import pytest

from data.manifest import check_no_leakage
from train import colab_prep


def make_archive(root, n_rec=12, utt_per_rec=30, sr=16000, seconds=4.0):
    """Synthetic SLR104-style layout: <root>/transcripts/{text,utt2spk,segments} and <root>/<rec>.wav."""
    (root / "transcripts").mkdir(parents=True)
    text, utt2spk, segs = [], [], []
    rec_len = utt_per_rec * seconds
    for r in range(n_rec):
        rec, spk = f"rec{r:02d}", f"{100 + r}"
        x = (0.1 * np.sin(2 * np.pi * 220 * np.arange(int(rec_len * sr)) / sr) * 32767).astype("<i2")
        with wave.open(str(root / f"{rec}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(x.tobytes())
        for u in range(utt_per_rec):
            uid = f"{spk}_{rec}_{u:04d}"
            text.append(f"{uid} यहाँ हम screen देखते हैं {u}")
            utt2spk.append(f"{uid} {spk}")
            segs.append(f"{uid} {rec} {u * seconds} {(u + 1) * seconds}")
    for name, lines in (("text", text), ("utt2spk", utt2spk), ("segments", segs)):
        (root / "transcripts" / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def r1_file(tmp_path, ids):
    p = tmp_path / "r1.json"
    p.write_text(json.dumps({"ids": ids}))
    return p


def test_prepare_builds_manifest_without_leaks(tmp_path):
    raw = make_archive(tmp_path / "raw" / "nested" / "train")
    r1 = r1_file(tmp_path, ["999_otherrec_0001"])
    mp = colab_prep.prepare(tmp_path / "raw", tmp_path / "out", r1, max_hours=0.2, n_dev=20, seed=1)
    rows = [json.loads(line) for line in mp.read_text(encoding="utf-8").splitlines()]
    check_no_leakage(rows)
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    assert len(dev) == 20 and sum(r["duration_s"] for r in train) >= 0.2 * 3600 - 8
    assert {r["speaker"] for r in train}.isdisjoint({r["speaker"] for r in dev})
    assert {r["split"] for r in rows} == {"train", "dev"} and all(r["source"] != "heldout" for r in rows)
    with wave.open(rows[0]["audio"]) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
    assert json.loads((tmp_path / "out" / "prep_report.json").read_text())["r1_overlap"] == 0
    assert raw.exists()


def test_prepare_is_deterministic(tmp_path):
    make_archive(tmp_path / "raw")
    r1 = r1_file(tmp_path, [])
    a = colab_prep.prepare(tmp_path / "raw", tmp_path / "a", r1, 0.1, 20, 3).read_text().replace(str(tmp_path / "a"), "")
    b = colab_prep.prepare(tmp_path / "raw", tmp_path / "b", r1, 0.1, 20, 3).read_text().replace(str(tmp_path / "b"), "")
    assert a == b


def test_overlap_assertion_fires():
    recs = [{"id": "a_rec_0001"}, {"id": "b_rec_0002"}]
    colab_prep.assert_no_r1_overlap(recs, ["c_rec_0003"])
    with pytest.raises(AssertionError, match="overlap with the R1 test subset"):
        colab_prep.assert_no_r1_overlap(recs, ["b_rec_0002"])


def test_r1_recordings_are_dropped_not_just_ids(tmp_path):
    make_archive(tmp_path / "raw")
    ids = ["100_rec00_0007"]  # same recording as 29 other train utterances
    mp = colab_prep.prepare(tmp_path / "raw", tmp_path / "out", r1_file(tmp_path, ids), 0.2, 20, 1)
    rows = [json.loads(line) for line in mp.read_text(encoding="utf-8").splitlines()]
    assert not any(r["id"].startswith("100_rec00_") for r in rows)
    assert json.loads((tmp_path / "out" / "prep_report.json").read_text())["n_dropped_r1_recordings"] == 30


def test_real_r1_ids_are_not_in_a_clean_pool():
    r1 = json.loads((colab_prep.Path(__file__).parents[1] / "data" / "manifests" / "mucs_r1_ids.json").read_text())
    assert len(r1["ids"]) == 500
    pool = [{"id": i} for i in r1["ids"][:3]]
    with pytest.raises(AssertionError):
        colab_prep.assert_no_r1_overlap(pool, r1["ids"])


def test_resamples_non_16k_audio(tmp_path):
    pytest.importorskip("librosa")
    make_archive(tmp_path / "raw", n_rec=4, utt_per_rec=10, sr=8000)
    mp = colab_prep.prepare(tmp_path / "raw", tmp_path / "out", r1_file(tmp_path, []), 0.05, 5, 1)
    row = json.loads(mp.read_text(encoding="utf-8").splitlines()[0])
    with wave.open(row["audio"]) as w:
        assert w.getframerate() == 16000
    assert row["duration_s"] == pytest.approx(4.0, abs=0.05)


def test_find_kaldi_root_errors_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="extracted"):
        colab_prep.find_kaldi_root(tmp_path)


def test_download_falls_back_to_next_mirror(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        url = cmd[-1]
        calls.append(url)
        if "bad" not in url:
            (tmp_path / colab_prep.ARCHIVE).write_bytes(b"x" * 10)
        return subprocess.CompletedProcess(cmd, 22 if "bad" in url else 0)

    monkeypatch.setattr(colab_prep.subprocess, "run", fake_run)
    out = colab_prep.download(["https://bad.example/a", "https://good.example/a"], tmp_path, expected_bytes=10)
    assert out.stat().st_size == 10 and calls == ["https://bad.example/a", "https://good.example/a"]


def test_urls_are_the_ones_listed_on_openslr():
    assert colab_prep.URLS[0].startswith("https://www.openslr.org/resources/104/")
    assert all(u.endswith("Hindi-English_train.tar.gz") for u in colab_prep.URLS)
