import ast
import json
import os
import wave
from pathlib import Path

import numpy as np
import pytest

from bench.results import write_result
from tests.conftest import needs_ffmpeg
from train import eval_r2, make_eval_cell

ROOT = Path(__file__).resolve().parent.parent


def rec(i, text, dur=3.0):
    return {"id": f"u{i}", "text": text, "duration_s": dur, "speaker": "s", "audio": ""}


TRAIN = [rec(i, t) for i, t in enumerate([
    "यहाँ हम screen देखते हैं", "आज हम spoken tutorial सीखेंगे", "क्लिक करें file menu पर", "इस tutorial में हम writer सीखेंगे",
    "अब हम document को save करेंगे", "यह एक बहुत लंबा वाक्य है जो सिर्फ train में है", "चलिए अब table बनाते हैं"])]


def test_plan_order_and_conditions():
    plan = eval_r2.make_plan()
    assert [p["runner"] for p in plan] == ["whisper-small-lora-h10", "whisper-small-hf", "whisper-small-lora-h5",
                                           "whisper-small-lora-h2", "whisper-small-lora-h1"]
    by = {p["runner"]: p["conditions"] for p in plan}
    assert by["whisper-small-lora-h10"] == by["whisper-small-hf"] == eval_r2.CONDITIONS
    assert by["whisper-small-lora-h1"] == ["clean16k"]
    assert all(p["conditions"] == eval_r2.CONDITIONS for p in eval_r2.make_plan(all_conditions=True))


def test_conditions_match_r1():
    bench_r1 = pytest.importorskip("bench.r1")
    assert eval_r2.CONDITIONS == bench_r1.CONDITIONS


def test_estimate_under_budget_and_cache_is_cheaper():
    plan = eval_r2.make_plan()
    full, parts = eval_r2.estimate_minutes(plan)
    cached, _ = eval_r2.estimate_minutes(plan, train_cached=True)
    assert 30 <= full <= 90 and cached < full and parts["decode"] > 20


def test_text_index_exact_near_and_unseen():
    idx = eval_r2.TextIndex([r["text"] for r in TRAIN], [r["id"] for r in TRAIN])
    assert idx.lookup("यहाँ हम Screen देखते हैं!")["exact_norm"]  # case and punctuation
    assert idx.lookup("क्लिक करें file मेनू पर")["exact_canon"]  # English word written in Devanagari
    near = idx.lookup("आज हम spoken tutorial सीखेंगे जी")
    assert near["near"] and not near["exact_canon"] and near["best_ratio"] >= eval_r2.NEAR_THRESHOLD
    fresh = idx.lookup("बिल्कुल अलग वाक्य जिसमें कुछ भी नहीं मिलता")
    assert not (fresh["exact_canon"] or fresh["near"])
    assert not idx.excluding({"u0"}).lookup("यहाँ हम screen देखते हैं")["exact_canon"]


def test_leakage_report_counts_and_seen_sets():
    test = [rec(100, "यहाँ हम screen देखते हैं"), rec(101, "आज हम spoken tutorial सीखेंगे जी"), rec(102, "कुछ और ही बात है यहाँ पर आज")]
    dev = [rec(200, "चलिए अब table बनाते हैं"), rec(201, "नया वाक्य जो कहीं नहीं है भाई")]
    pool = [{"id": r["id"], "text": r["text"]} for r in TRAIN] + [{"id": r["id"], "text": r["text"]} for r in dev]  # dev utterances are inside the archive pool
    rep, seen_t, seen_d = eval_r2.leakage_report(test, dev, {1: TRAIN[:3], 10: TRAIN}, pool, {"x": 1})
    t = rep["r1_test_vs_train"]["h10"]
    assert (t["n_eval"], t["exact_canon"], t["near_not_exact"], t["seen"], t["unseen"]) == (3, 1, 1, 2, 1)
    assert t["pct_seen"] == pytest.approx(66.67, abs=0.01) and seen_t == {"u100", "u101"} and seen_d == {"u200"}
    assert rep["r1_test_vs_train"]["h1"]["seen"] == 2  # first 3 train rows hold both
    assert rep["r2_dev_vs_train"]["archive_all"]["seen"] == 1  # u200 via train u6; a dev utterance never matches itself
    assert rep["seen_ids"]["r1_test"] == ["u100", "u101"] and len(rep["seen_examples_r1_test"]) == 2
    json.dumps(rep)


def test_build_result_follows_r1_schema_and_adds_unseen_block():
    r1_file = next((ROOT / "results" / "r1").glob("whisper-small__tel_mulaw__test.json"), None)
    records = [rec(i, f"यहाँ हम screen देखते हैं {i}", dur=2.0 + i) for i in range(4)]
    hyps = ["यहाँ हम screen देखते हैं 0", "यहाँ हम screen देखते हैं", "a a a a a a a a a a a a", "यहाँ हम screen देखते हैं 3"]
    res = eval_r2.build_result(runner="whisper-small-lora-h10", model_id="m", condition="tel_mulaw", records=records, raw_hyps=hyps,
                               decode_seconds=10.0, seen_ids={"u0", "u1"})
    if r1_file:
        assert set(json.loads(r1_file.read_text())) - {"tokens", "location"} <= set(res)
    assert res["kind"] == "bench" and res["split"] == "test" and res["synthetic"] is False and res["schema_version"] == 1
    assert res["runner"] == "whisper-small-lora-h10" and res["experiment"] == "R2-test" and res["n_utterances"] == 4
    assert res["unseen_text"]["n_utterances"] == 2 and res["seen_text"]["n_utterances"] == 2
    assert res["unseen_text"]["mer"] > res["seen_text"]["mer"]  # the looping hypothesis is in the unseen half
    assert res["n_loop_collapsed"] == 1 and "metrics_without_loop_collapse" in res
    assert res["rtf"] == pytest.approx(10.0 / 14.0) and res["latency_ms"]["mean"] == pytest.approx(2500.0)
    all_seen = eval_r2.build_result(runner="r", model_id="m", condition="clean16k", records=records, raw_hyps=hyps,
                                    decode_seconds=1.0, seen_ids={r["id"] for r in records})
    assert all_seen["unseen_text"] is None


def test_check_reproduction_flags_mismatch():
    assert eval_r2.check_reproduction("h10", 0.236, 0.2360).endswith("OK")
    assert "MISMATCH" in eval_r2.check_reproduction("h10", 0.30, 0.236)
    assert "no reference" in eval_r2.check_reproduction("h10", 0.3, None)


def test_make_zip_layout(tmp_path):
    (tmp_path / "e" / "hyps").mkdir(parents=True)
    (tmp_path / "e" / "leakage.json").write_text("{}")
    (tmp_path / "e" / "hyps" / "a.json").write_text("{}")
    import zipfile

    names = zipfile.ZipFile(eval_r2.make_zip(tmp_path / "e", tmp_path / "z.zip")).namelist()
    assert names == ["r2_eval/hyps/a.json", "r2_eval/leakage.json"]


# ---- the generated Colab cell ---------------------------------------------------------------------------------------
def test_cell_is_one_parsable_cell_with_everything_embedded():
    src = make_eval_cell.build()
    ast.parse(src)
    assert src.startswith("# BoloBench R2 follow-up") and "get_ipython().system('nvidia-smi -L')" in src
    assert "assert torch.cuda.is_available()" in src and "drive.mount('/content/drive')" in src and "pip -q install" in src
    blob = src.split("_json.loads(r'''", 1)[1].split("''')", 1)[0]
    files = json.loads(blob)
    for p in make_eval_cell.FILES:
        assert f"/content/bolobench/{p}" in files
        if p.endswith(".py"):
            assert files[f"/content/bolobench/{p}"] == (ROOT / p).read_text(encoding="utf-8")
    ids = json.loads(files["/content/bolobench/data/manifests/mucs_r1_ids.json"])
    assert len(ids["ids"]) == 500
    assert "Hindi-English_test.tar.gz" in files["/content/bolobench/train/eval_r2.py"]
    assert "openslr.trmal.net" in files["/content/bolobench/train/colab_prep.py"]  # mirror fallbacks are reused
    assert "eval_r2.colab_main(" in src and "files.download(" in src and "~/Downloads" in src


def test_cell_expectations_come_from_sweep_json():
    exp = make_eval_cell.expectations()
    sweep = json.loads((ROOT / "results" / "r2" / "sweep.json").read_text())
    assert exp["dev_ids_sha1"] == sweep["dev_set"]["ids_sha1"] and exp["n_train_utts"]["10"] == 6040
    assert exp["dev_mer"]["zeroshot"] == sweep["baseline"]["mer"]
    assert make_eval_cell.estimate_line().startswith("about ") and " h on a T4" in make_eval_cell.estimate_line()


def test_embedded_modules_do_not_import_unembedded_repo_modules():
    import re

    embedded = {p[:-3].replace("/", ".") for p in make_eval_cell.FILES if p.endswith(".py")} | {"bench", "data", "train"}
    for p in make_eval_cell.FILES:
        if not p.endswith(".py"):
            continue
        for m in re.findall(r"^\s*(?:from|import)\s+((?:bench|data|train|common)(?:\.[\w.]+)?)\b(?!\w)", (ROOT / p).read_text(), re.M):
            assert m in embedded, f"{p} imports {m}, which the cell does not embed"


# ---- dry run of the whole flow on CPU with whisper-tiny and a fake adapter -----------------------------------------------
TINY = os.environ.get("BOLOBENCH_TINY_WHISPER")  # directory with a local openai/whisper-tiny snapshot


def write_tone(path, seconds, sr=16000, f=220):
    x = (0.2 * np.sin(2 * np.pi * f * np.arange(int(seconds * sr)) / sr) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())


@needs_ffmpeg
@pytest.mark.skipif(not TINY, reason="set BOLOBENCH_TINY_WHISPER to a whisper-tiny snapshot dir for the CPU dry run")
def test_dry_run_whisper_tiny_fake_adapters(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("librosa")
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration

    from train.lora_whisper import lora_config_kwargs

    adapters = tmp_path / "drive"
    for h in (1, 2, 5, 10):  # fake adapters: real PEFT layout, random non-zero LoRA weights
        m = get_peft_model(WhisperForConditionalGeneration.from_pretrained(TINY), LoraConfig(**lora_config_kwargs(r=4, alpha=8)))
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.data.normal_(0, 0.02)
        m.save_pretrained(adapters / f"h{h}")
    audio = tmp_path / "audio"
    audio.mkdir()
    texts = [t["text"] for t in TRAIN]
    test, dev = [], []
    for i in range(6):
        write_tone(audio / f"t{i}.wav", 2.0 + 0.5 * i, f=200 + 40 * i)
        test.append({"id": f"t{i}", "text": texts[i] if i < 3 else f"बिलकुल नया वाक्य {i} जो train में नहीं", "duration_s": 2.0 + 0.5 * i,
                     "audio": str(audio / f"t{i}.wav")})
    for i in range(3):
        write_tone(audio / f"d{i}.wav", 2.0, f=300 + 40 * i)
        dev.append({"id": f"d{i}", "text": texts[3 + i] if i < 2 else "dev का एक अलग वाक्य है यह", "duration_s": 2.0,
                    "audio": str(audio / f"d{i}.wav")})
    rep, seen_t, seen_d = eval_r2.leakage_report(test, dev, {1: TRAIN[:2], 10: TRAIN})
    assert seen_t == {"t0", "t1", "t2"} and seen_d == {"d0", "d1"}
    degraded = tmp_path / "degraded"
    eval_r2.degrade_subset(test, degraded, eval_r2.CONDITIONS)
    assert len(list((degraded / "tel_snr10").glob("*.wav"))) == 6
    out = tmp_path / "drive" / "eval"
    expect = {"dev_mer": {"zeroshot": 9.9, "10": 9.9}}
    kw = {"test_records": test, "dev_records": dev, "seen_test": seen_t, "seen_dev": seen_d, "degraded_dir": degraded,
          "adapters_dir": adapters, "out_dir": out, "base_model": TINY, "plan": eval_r2.make_plan(), "expect": expect, "batch_size": 4}
    logs: list[str] = []
    dev_rescore = eval_r2.run_all(log=logs.append, **kw)
    names = {p.name for p in out.glob("*__test.json")}
    assert names == {f"{r}__{c}__test.json" for r in ("whisper-small-hf", "whisper-small-lora-h10") for c in eval_r2.CONDITIONS} | {
        f"whisper-small-lora-h{h}__clean16k__test.json" for h in (1, 2, 5)}
    res = json.loads((out / "whisper-small-lora-h10__tel_snr10__test.json").read_text())
    assert res["kind"] == "bench" and res["n_utterances"] == 6 and res["experiment"] == "R2-test"
    assert res["unseen_text"]["n_utterances"] == 3 and res["seen_text"]["n_utterances"] == 3
    assert set(dev_rescore["models"]) == {"whisper-small-hf", "whisper-small-lora-h10", "whisper-small-lora-h5",
                                          "whisper-small-lora-h2", "whisper-small-lora-h1"}
    assert dev_rescore["models"]["whisper-small-hf"]["unseen_text"]["n_utterances"] == 1
    assert any("MISMATCH" in line for line in logs)  # fake sweep.json value must be flagged, not silently accepted
    # resume: nothing is decoded again, the loader is never called
    def no_loader(*a, **k):
        raise AssertionError("model loaded on resume")

    eval_r2.run_all(loader=no_loader, log=lambda *_: None, **kw)
    assert eval_r2.summary_table(out).count("\n") == len(names) - 1
    write_result(tmp_path / "x.json", res)


# ---- data steps on a synthetic SLR104-style archive ---------------------------------------------------------------------
@needs_ffmpeg
def test_build_test_subset_checks_ids_and_cuts_audio(tmp_path):
    from data.mucs import choose, read_kaldi
    from tests.test_colab_prep import make_archive

    raw = make_archive(tmp_path / "raw" / "nested" / "test", n_rec=3, utt_per_rec=10)
    ids = [r["id"] for r in choose(read_kaldi(raw), 8, 7)]
    meta = tmp_path / "ids.json"
    meta.write_text(json.dumps({"n": 8, "seed": 7, "ids": ids}))
    recs = eval_r2.build_test_subset(tmp_path / "raw", tmp_path / "t16", meta)
    assert [r["id"] for r in recs] == ids and all(abs(r["duration_s"] - 4.0) < 0.05 for r in recs)
    with wave.open(recs[0]["audio"]) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
    meta.write_text(json.dumps({"n": 8, "seed": 8, "ids": ids}))  # wrong seed: the cell must refuse to go on
    with pytest.raises(AssertionError, match="differ"):
        eval_r2.build_test_subset(tmp_path / "raw", tmp_path / "t16b", meta)


@needs_ffmpeg
def test_prepare_train_side_rebuilds_selection_and_checks_it(tmp_path, monkeypatch):
    from data.manifest import write_jsonl
    from tests.test_colab_prep import make_archive
    from train import colab_prep

    raw = make_archive(tmp_path / "raw" / "train", n_rec=12, utt_per_rec=30)
    r1 = tmp_path / "r1.json"
    r1.write_text(json.dumps({"ids": ["999_other_0001"]}))
    monkeypatch.setattr(colab_prep, "download", lambda *a, **k: tmp_path / "raw")
    monkeypatch.setattr(colab_prep, "extract", lambda archive, dest: tmp_path / "raw")
    hours = (0.05, 0.1)
    prep = eval_r2.prepare_train_side(tmp_path / "w", tmp_path / "no_r2_data", r1, hours, 3, None)
    t05, t10 = prep["train_by_hours"][0.05], prep["train_by_hours"][0.1]
    assert {r["id"] for r in t05} <= {r["id"] for r in t10} and len(t10) > len(t05) > 0  # nested subsets
    assert prep["dev"] and all(Path(r["audio"]).exists() for r in prep["dev"])
    assert {r["speaker"] for r in prep["dev"]}.isdisjoint({r["speaker"] for r in t10})
    assert len(prep["pool"]) == 360 and prep["source"] == "rebuilt from the train archive"
    good = {"dev_ids_sha1": eval_r2.digest(prep["dev"]), "n_train_utts": {"0.05": len(t05), "0.1": len(t10)}}
    eval_r2.prepare_train_side(tmp_path / "w", tmp_path / "no_r2_data", r1, hours, 3, good)
    with pytest.raises(AssertionError, match="dev set differs"):
        eval_r2.prepare_train_side(tmp_path / "w", tmp_path / "no_r2_data", r1, hours, 3, {**good, "dev_ids_sha1": "000000000000"})
    with pytest.raises(AssertionError, match="reselected"):
        eval_r2.prepare_train_side(tmp_path / "w", tmp_path / "no_r2_data", r1, hours, 3, {**good, "n_train_utts": {"0.1": 1}})
    # reuse path: the training session's /content/r2_data manifest wins and no archive is touched
    monkeypatch.setattr(colab_prep, "download", lambda *a, **k: (_ for _ in ()).throw(AssertionError("downloaded")))
    d = tmp_path / "r2_data"
    d.mkdir()
    write_jsonl(d / "manifest.jsonl", [*({**r, "split": "train"} for r in t10), *({**r, "split": "dev"} for r in prep["dev"])])
    again = eval_r2.prepare_train_side(tmp_path / "w", d, r1, hours, 3, good)
    assert again["source"] == "r2_data" and again["pool"] is None and len(again["train_by_hours"][0.1]) == len(t10)
    assert raw.exists()
