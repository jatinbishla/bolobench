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


def test_notebook_is_valid_and_in_sync():
    nb_path = make_notebook.NOTEBOOK
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    assert nb == make_notebook.build(), "run: python -m train.make_notebook"
    text = json.dumps(nb)
    assert "T4" in text and "fp16" in Path(lora_whisper.__file__).read_text()
    assert "SWEEP_HOURS" in text
    # every code cell parses (magics aside)
    import ast

    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            if src.startswith("%%writefile"):
                src = src.split("\n", 1)[1] if "\n" in src else ""
            elif src.lstrip().startswith(("!", "%")) or "\n!" in src:
                continue
            ast.parse(src)
