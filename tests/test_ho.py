import json

from bench import ho, r1
from bench.results import load_results


def test_ho_is_git_ignored_and_tagged_apart_from_r1():
    ignore = open(".gitignore", encoding="utf-8").read().split()
    assert "data/heldout/" in ignore and "data/ho_cache/" in ignore and "*.wav" in ignore
    assert ho.EXPERIMENT == "HO" and ho.SPLIT != "heldout" and ho.CACHE != r1.CACHE


def test_score_writes_metrics_only_with_ho_tag_and_h10_note(tmp_path, monkeypatch):
    from common.config import load_config

    monkeypatch.setattr(r1, "CACHE", tmp_path / "cache")
    recs = [{"id": f"u{i}", "text": "kal meeting है", "duration_s": 2.0, "entities": []} for i in range(3)]
    r1.CACHE.mkdir()
    label = ho.H10_NAME
    (r1.CACHE / f"{label}__clean16k.jsonl").write_text(
        "\n".join(json.dumps({"id": r["id"], "hyp": "kal meeting hai", "latency_ms": 5.0}) for r in recs) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    r1.score(["h10"], recs, ["clean16k"], out, load_config(None), ho.DATASET, experiment=ho.EXPERIMENT, split=ho.SPLIT,
             local_names={"h10": label}, notes={"h10": ho.H10_NOTE})
    [res] = load_results(out)
    assert res["experiment"] == "HO" and res["split"] == ho.SPLIT and res["runner"] == label and "CTranslate2 int8" in res["note"]
    assert (out / f"{label}__clean16k__{ho.SPLIT}.json").exists()
    assert "kal meeting" not in json.dumps(res)  # no transcripts in a committed result file
