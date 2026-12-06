import json
from pathlib import Path

import pytest

from common.config import load_config
from train import export_int8, lora_whisper, make_notebook, vertex_job


def recs(n=300, dur=60.0):
    return [{"id": f"u{i:03d}", "duration_s": dur, "split": "train", "audio": "a", "text": "t"} for i in range(n)]


def test_select_hours_reaches_target_and_is_nested():
    r = recs()
    h1, h2 = lora_whisper.select_hours(r, 1, seed=1), lora_whisper.select_hours(r, 2, seed=1)
    assert lora_whisper.total_hours(h1) == pytest.approx(1.0)
    assert lora_whisper.total_hours(h2) == pytest.approx(2.0)
    assert [x["id"] for x in h2[: len(h1)]] == [x["id"] for x in h1]


def test_select_hours_caps_at_available():
    assert len(lora_whisper.select_hours(recs(10), 100)) == 10


def test_select_hours_deterministic_per_seed():
    a = [x["id"] for x in lora_whisper.select_hours(recs(), 1, 3)]
    assert a == [x["id"] for x in lora_whisper.select_hours(recs(), 1, 3)]
    assert a != [x["id"] for x in lora_whisper.select_hours(recs(), 1, 4)]


def test_training_refuses_heldout(tmp_path):
    m = tmp_path / "m.jsonl"
    m.write_text(json.dumps({"id": "a", "split": "heldout"}) + "\n")
    with pytest.raises(ValueError, match="held-out"):
        lora_whisper.load_split(str(m), "heldout")


def test_lora_config_targets_attention():
    c = lora_whisper.lora_config_kwargs()
    assert c["target_modules"] == ["q_proj", "v_proj"] and c["r"] == 32


def test_converter_command_int8():
    cmd = export_int8.build_convert_cmd("merged", "out", "int8")
    assert cmd[0] == "ct2-transformers-converter" and cmd[cmd.index("--quantization") + 1] == "int8"
    assert "tokenizer.json" in cmd
    with pytest.raises(ValueError):
        export_int8.build_convert_cmd("m", "o", "int4")


def test_export_dry_run_runs_nothing(capsys):
    export_int8.export("adapter", "models/out", "openai/whisper-small", "int8", execute=False)
    assert "dry run" in capsys.readouterr().out


def test_vertex_spec_uses_l4_and_config_buckets():
    cfg = load_config()
    spec = vertex_job.worker_pool_specs(cfg, 20, 3, "v1")[0]
    assert spec["machine_spec"]["accelerator_type"] == "NVIDIA_L4"
    assert cfg["buckets"]["models"] in " ".join(spec["container_spec"]["args"])


def test_vertex_cost_guard_scales_with_hours():
    cfg = load_config()
    small = vertex_job.estimate(cfg, 20, 3)
    huge = vertex_job.estimate(cfg, 20000, 3)
    assert small.usd < 25 < huge.usd


def _cells(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_is_valid_and_in_sync():
    import ast

    nb = json.loads(make_notebook.NOTEBOOK.read_text())
    assert nb["nbformat"] == 4
    assert nb == make_notebook.build(), "run: python -m train.make_notebook"
    text = json.dumps(nb)
    assert "T4" in text and "fp16" in Path(lora_whisper.__file__).read_text()
    assert "SWEEP_HOURS" in text
    for src in _cells(nb):  # every code cell parses (magics and shell lines aside)
        if src.startswith("%%writefile"):
            src = src.split("\n", 1)[1] if "\n" in src else ""
            if not src.strip():
                continue
        src = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%")))
        ast.parse(src)


def test_notebook_is_one_click_and_uploads_nothing():
    nb = json.loads(make_notebook.NOTEBOOK.read_text())
    first = "".join(nb["cells"][0]["source"])
    assert first.startswith("**Runtime → Change runtime type → T4 GPU, then Runtime → Run all. Takes about ")
    assert "Approve the Drive permission popup." in first
    code = "\n".join(_cells(nb))
    assert "https://www.openslr.org/resources/104/" in code and 'ARCHIVE = "Hindi-English_train.tar.gz"' in code
    assert "openslr.trmal.net" in code and "openslr.elda.org" in code  # mirror fallbacks listed on openslr.org/104
    assert "Hindi-English_test" not in code  # the R1 test archive is never fetched
    assert "MANIFEST = '/content/drive" not in code  # no prepared data expected on Drive
    assert "INCLUDE_20H = False" in code and "[1, 2, 5, 10]" in code
    assert "results/r2/sweep.json" in code


def test_notebook_embeds_modules_and_r1_ids():
    nb = json.loads(make_notebook.NOTEBOOK.read_text())
    code = _cells(nb)
    for dest in ("train/colab_prep.py", "train/lora_whisper.py", "data/manifest.py", "data/mucs.py", "bench/metrics.py",
                 "bench/textnorm.py", "data/manifests/mucs_r1_ids.json"):
        assert any(c.startswith(f"%%writefile /content/bolobench/{dest}\n") for c in code), dest
    ids_cell = next(c for c in code if c.startswith("%%writefile /content/bolobench/data/manifests/mucs_r1_ids.json"))
    embedded = json.loads(ids_cell.split("\n", 1)[1])
    real = json.loads((make_notebook.ROOT.parent / "data" / "manifests" / "mucs_r1_ids.json").read_text())
    assert embedded["ids"] == real["ids"] and len(embedded["ids"]) == 500


def test_estimated_hours_are_stated_and_sane():
    total, per = make_notebook.estimate_hours()
    assert [h for h, _ in per] == [1, 2, 5, 10] and 3 <= total <= 8
    assert f"Takes about {total:g} hours" in "".join(json.loads(make_notebook.NOTEBOOK.read_text())["cells"][0]["source"])


def test_plan_steps_floors_small_runs():
    assert lora_whisper.plan_steps(600, 3, 16, 2, 120) == (7, 133)
    assert lora_whisper.plan_steps(6000, 3, 16, 2, 120) == (3, 564)


def test_score_hyps_collapses_loops():
    refs = ["यहाँ हम screen देखते हैं"]
    looped = ["यहाँ हम screen देखते हैं " + "हैं " * 50]
    s = lora_whisper.score_hyps(refs, looped)
    assert s["n_loop_collapsed"] == 1 and s["wer"] < s["metrics_without_loop_collapse"]["wer"]


def test_run_sweep_is_resumable_and_writes_baseline(tmp_path, monkeypatch):
    man = tmp_path / "m.jsonl"
    man.write_text("".join(json.dumps({"id": f"d{i}", "split": "dev", "audio": "a", "text": "t", "duration_s": 3.0}) + "\n"
                           for i in range(3)))
    out = tmp_path / "out"
    trained = []
    digest = lora_whisper.ids_digest([{"id": f"d{i}"} for i in range(3)])
    monkeypatch.setattr(lora_whisper, "baseline", lambda *a, **k: {
        "kind": "baseline", "n_utterances": 3, "decoding": "greedy", "wer": 0.9, "mer": 0.8, "switch_point_error": 0.7})

    def fake_train(manifest, h, output, *a, **k):
        trained.append(h)
        s = {"hours_requested": h, "hours_used": h, "n_train_utts": 5, "epochs": 3, "steps": 9, "dev_ids_sha1": digest,
             "dev_wer": 0.5, "dev_cer": 0.4, "dev_mer": 0.45, "dev_switch_point_error": 0.6, "n_loop_collapsed": 0,
             "train_seconds": 60.0}
        Path(output).mkdir(parents=True)
        Path(output, "train_summary.json").write_text(json.dumps(s))
        return s

    monkeypatch.setattr(lora_whisper, "train", fake_train)
    lora_whisper.run_sweep(str(man), [1.0, 2.0], str(out))
    assert trained == [1.0, 2.0]
    sweep = json.loads((out / "sweep.json").read_text())
    assert sweep["kind"] == "sweep" and sweep["complete"] and sweep["baseline"]["wer"] == 0.9
    assert [p["hours"] for p in sweep["points"]] == [1.0, 2.0]
    trained.clear()
    lora_whisper.run_sweep(str(man), [1.0, 2.0, 5.0], str(out))  # 1 h and 2 h are skipped, 5 h is trained
    assert trained == [5.0]
    assert len(json.loads((out / "sweep.json").read_text())["points"]) == 3
    (out / "h5" / "train_summary.json").write_text(json.dumps({"dev_ids_sha1": "other", "dev_wer": 0.1}))
    with pytest.raises(SystemExit, match="different dev set"):
        lora_whisper.run_sweep(str(man), [5.0], str(out))


def test_export_cloud_variants_use_converter_flags():
    from train.export_int8 import build_convert_cmd

    cmd = build_convert_cmd("m", "out", "int8_float16")
    assert cmd[cmd.index("--quantization") + 1] == "int8_float16"


def test_r3_audio_paths_match_bucket_layout():
    from bench.r3 import audio_rel

    assert audio_rel("clean16k", "x") == "16k/x.wav"
    assert audio_rel("tel_mulaw", "x") == "degraded/tel_mulaw/x.wav"
