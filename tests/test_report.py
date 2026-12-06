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
    assert text.splitlines().count(br.PENDING) == 7
    assert not list((tmp_path / "charts").glob("*.png")) if (tmp_path / "charts").exists() else True
    body = readme.read_text()
    assert "old" not in body and body.startswith("x\n") and body.endswith("y\n")
    assert body.count("pending first run") == 7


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
    for lb, mer, p50 in (("int8_cuda", 0.31, 100), ("float16_cuda", 0.30, 120)):
        write_result(r / f"r3_{lb}.json", {"kind": "r3", "label": lb, "condition": "clean16k", "mer": mer, "wer": mer + 0.05,
                                           "latency_ms_p50": p50, "latency_ms_p95": p50 + 50, "rtf": 0.05, "gpu_mem_mb_after": 600.0,
                                           "model_dir_mb": 250.0, "model_load_s": 2.0})
    write_result(r / "lt.json", {"kind": "loadtest", "platform": "gke_l4", "prices_verified": False,
                                 "points": [{"concurrency": 1, "p95_ms": 100, "audio_x_realtime": 5.0},
                                            {"concurrency": 8, "p95_ms": 400, "audio_x_realtime": 20.0}],
                                 "summary": {"best_concurrency_within_budget": 8, "max_audio_x_realtime_within_budget": 20.0,
                                             "cost_per_audio_hour_usd": 0.05}})
    write_result(r / "c.json", {"kind": "canary_drill", "outcome": "rolled_back", "timeline": [
        {"weight": 10, "canary": {"requests": 60, "errors": 0, "p95_ms": 300.0}},
        {"weight": 10, "canary": {"requests": 60, "errors": 24, "p95_ms": 300.0}}],
        "decisions": [{"action": "hold", "reason": "healthy 1/3"}, {"action": "rollback", "reason": "fast burn"}]})
    text = br.build(r, tmp_path / "R.md", tmp_path / "c", None)
    assert br.PENDING not in text.split("## R2")[1].split("## R3")[0]
    assert "$0.050 per audio hour" in text and "rolled_back" in text
    for name in ("r2_wer_vs_hours", "r3_accuracy_latency", "p1_loadtest", "p2_canary_timeline"):
        assert (tmp_path / "c" / f"{name}.png").exists()


def test_json_files_without_kind_ignored(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"hello": 1}))
    assert br.build(tmp_path, tmp_path / "R.md", tmp_path / "c", None).splitlines().count(br.PENDING) == 7


def _r2_files(r, with_leak=True):
    write_result(r / "sweep.json", {"kind": "sweep", "baseline": {"wer": 0.81, "mer": 0.69, "switch_point_error": 0.66},
                                    "dev_set": {"n_utterances": 300},
                                    "points": [{"hours": 1.0, "wer": 0.41, "mer": 0.34}, {"hours": 10.0, "wer": 0.29, "mer": 0.236}]})
    write_result(r / "r1" / "gemini.json", {**bench("gemini", "clean16k", 0.30, 0.20), "experiment": "R1"})
    write_result(r / "r1" / "chirp_3.json", {**bench("chirp_3", "clean16k", 0.35, 0.26), "experiment": "R1"})
    write_result(r / "r1" / "gemini_t.json", {**bench("gemini", "tel_mulaw", 0.40, 0.30), "experiment": "R1"})

    def e(runner, cond, mer, unseen=None):
        d = {**bench(runner, cond, mer + 0.05, mer), "experiment": "R2-test", "seen_text": {"mer": mer - 0.02, "n_utterances": 200}}
        d["unseen_text"] = {"mer": unseen, "n_utterances": 300} if unseen else None
        return d

    for runner, c, mer, un in (("whisper-small-hf", "clean16k", 0.70, 0.72), ("whisper-small-lora-h10", "clean16k", 0.25, 0.30),
                               ("whisper-small-lora-h10", "tel_mulaw", 0.35, 0.40), ("whisper-small-hf", "tel_mulaw", 0.75, None)):
        write_result(r / "eval" / f"{runner}__{c}.json", e(runner, c, mer, un))
    if with_leak:
        st = {"n_eval": 500, "pct_exact_canon": 12.4, "pct_seen": 40.0, "unseen": 300}
        write_result(r / "eval" / "leakage.json", {
            "kind": "leakage", "method": {"normalisation": "norm", "near_duplicate": "ratio >= 0.85"},
            "r1_test_vs_train": {"h1": st, "h10": st}, "r2_dev_vs_train": {"h10": {**st, "n_eval": 300, "pct_seen": 55.5}}})
        write_result(r / "eval" / "dev_rescore.json", {"kind": "r2_dev_rescore", "models": {
            "whisper-small-lora-h10": {"full": {"mer": 0.236}, "unseen_text": {"mer": 0.31, "n_utterances": 120},
                                       "sweep_json_dev_mer": 0.236}}})


def test_r2_findings_baseline_to_finetuned_cloud_comparison_and_leakage(tmp_path):
    r = tmp_path / "r"
    _r2_files(r)
    text = br.build(r, tmp_path / "R.md", tmp_path / "c", None)
    assert "zero-shot MER 69.0% (WER 81.0%) becomes 23.6% (WER 29.0%) after LoRA on 10.0 h" in text
    assert "MER 70.0% zero-shot -> 25.0% with h10 LoRA; cloud models: chirp_3 26.0%, gemini 20.0%." in text
    assert "tel_mulaw 35.0% (zero-shot 75.0%)" in text
    assert "12.4% of the 500 R1-test references appear verbatim" in text and "40.0% counting near duplicates" in text
    assert "NOT in the training set (n=300): MER 30.0% vs 25.0% on all 500" in text
    assert "| whisper-small-lora-h10 | clean16k | 30.0 | 10.0 | 25.0 | 50.0 | 30.0 (300) | 23.0 (200) |" in text
    assert "| whisper-small-lora-h10 | 23.6 | 31.0 (120) | 23.6 |" in text
    assert (tmp_path / "c" / "r2_on_r1_test.png").stat().st_size > 1000


def test_r2_test_rows_stay_out_of_the_r1_table_and_leakage_is_optional(tmp_path):
    r = tmp_path / "r"
    _r2_files(r, with_leak=False)
    text = br.build(r, tmp_path / "R.md", tmp_path / "c", None)
    r1 = text.split("## R1")[1].split("## R2")[0]
    assert "gemini" in r1 and "whisper-small-lora" not in r1 and "whisper-small-hf" not in r1
    assert "leakage caveat" not in text and "Text leakage" not in text
    assert "cloud models" in text  # the comparison does not need leakage.json


def test_r2_without_test_runs_keeps_baseline_finding_only(tmp_path):
    r = tmp_path / "r"
    write_result(r / "sweep.json", {"kind": "sweep", "baseline": {"wer": 0.81, "mer": 0.69}, "points": [{"hours": 10, "wer": 0.3, "mer": 0.24}]})
    text = br.build(r, tmp_path / "R.md", tmp_path / "c", None)
    assert "zero-shot MER 69.0%" in text and "R1 test subset (clean16k" not in text


def _ho(runner, cond, mer, note=None):
    r = bench(runner, cond, mer + 0.1, mer, split="author_heldout")
    r.update({"experiment": "HO", "dataset": "heldout_x", "n_utterances": 175, "audio_seconds": 716.1})
    if note:
        r["note"] = note
    return r


def test_ho_section_is_separate_from_r1_and_ranks_by_mer(tmp_path):
    r = tmp_path / "r"
    write_result(r / "r1.json", bench("gemini", "clean16k", 0.30, 0.20))
    for i, (rn, clean, mu) in enumerate([("chirp_3", 0.30, 0.50), ("gemini", 0.20, 0.40), ("h10", 0.25, 0.30)]):
        write_result(r / f"h{i}a.json", _ho(rn, "clean16k", clean, note="h10 is CT2 int8" if rn == "h10" else None))
        write_result(r / f"h{i}b.json", _ho(rn, "tel_mulaw", mu))
    text = br.build(r, tmp_path / "R.md", tmp_path / "c", None)
    r1 = text.split("## R1")[1].split("## HO")[0]
    assert "chirp_3" not in r1 and "| gemini | clean16k | 30.0" in r1  # HO rows never reach the R1 table
    ho = text.split("## HO")[1].split("## R2")[0]
    assert "175 utterances, 11.9 audio minutes" in ho and "Note: h10 is CT2 int8." in ho
    assert ("On a held-out set of 175 utterances recorded by the author (12 min, one speaker): on clean16k by MER: "
            "gemini 20.0%, h10 25.0%, chirp_3 30.0%; on tel_mulaw by MER: h10 30.0%, gemini 40.0%, chirp_3 50.0%.") in text
    assert (tmp_path / "c" / "ho_mer_by_condition.png").stat().st_size > 1000


def test_ho_pending_without_results(tmp_path):
    text = br.build(tmp_path / "none", tmp_path / "R.md", tmp_path / "c", None)
    assert "HO (held-out set recorded by the author): pending first run" in text


def _r4_files(r, ho_r4_clean=0.18, verdict=True):
    def put(name, row):
        write_result(r / name, row)

    for cond, (r4, h10) in {"clean16k": (0.30, 0.34), "tel_mulaw": (0.35, 0.40)}.items():
        put(f"r4t_{cond}.json", {**bench("whisper-small-lora-r4", cond, r4 + 0.05, r4), "experiment": "R4-test",
                                 "unseen_text": {"mer": r4 + 0.02, "n_utterances": 433}})
        put(f"h10t_{cond}.json", {**bench("whisper-small-lora-h10", cond, h10 + 0.05, h10), "experiment": "R2-test"})
        put(f"g_{cond}.json", bench("gemini", cond, 0.4, 0.36))
    for cond, (r4, h10) in {"clean16k": (ho_r4_clean, 0.256), "tel_mulaw": (0.24, 0.33), "tel_snr10": (0.40, 0.656)}.items():
        put(f"ho_r4_{cond}.json", _ho("whisper-small-lora-r4-ct2", cond, r4))
        put(f"ho_h10_{cond}.json", _ho("whisper-small-lora-h10-ct2", cond, h10))
        put(f"ho_g_{cond}.json", _ho("gemini", cond, 0.10))
    put("dev.json", {"kind": "r4_dev", "models": {
        "whisper-small-lora-r4": {"mucs": {"mer": 0.229, "n_utterances": 300}, "fleurs": {"mer": 0.22, "n_utterances": 200}},
        "whisper-small-lora-h10": {"mucs": {"mer": 0.236, "n_utterances": 300}, "fleurs": {"mer": 0.33, "n_utterances": 200}}}})
    put("lk.json", {"kind": "r4_heldout_leakage", "n_heldout": 175, "n_train_texts": 11097, "n_hits": 0})
    put("lk2.json", {"kind": "r4_leakage", "r1_test_vs_r4_train": {"n_eval": 500, "pct_exact_canon": 9.2, "pct_seen": 13.4, "unseen": 433}})
    put("sweep.json", {"kind": "sweep", "baseline": {"wer": 0.8, "mer": 0.69, "switch_point_error": 0.6}, "points": [{"hours": 10, "wer": 0.4, "mer": 0.3}]})


def test_r4_section_tables_leakage_verdict_and_isolation_from_r1(tmp_path):
    from bench import r4_verdict

    r = tmp_path / "r"
    _r4_files(r)
    write_result(r / "verdict.json", r4_verdict.compute(__import__("bench.results", fromlist=["x"]).load_results(r)))
    text = br.build(r, tmp_path / "R.md", tmp_path / "c", None)
    assert "whisper-small-lora-r4 |" not in text.split("## HO")[0]  # R4-test rows never reach the R1 table
    sec = text.split("## R4")[1]
    assert "| clean16k | 30.0 | 34.0 | 36.0 |" in sec
    assert "| clean16k | 18.0 | 25.6 |" in sec
    assert "| mucs | 300 | 22.9 | 23.6 | 69.0 |" in sec and "| fleurs | 200 | 22.0 | 33.0 | not measured |" in sec
    assert "0 of 175 held-out texts match" in sec and "9.2% exact, 13.4%" in sec
    assert "**Verdict: success." in sec
    assert "int8 on CPU (like-for-like)" in sec and "HF Transformers fp16" in sec
    assert (tmp_path / "c" / "r4_heldout_mer.png").exists() and (tmp_path / "c" / "r4_mucs_test_mer.png").exists()
    assert "R4 verdict against docs/R4_PLAN.md: success" in text


def test_r4_pending_without_results(tmp_path):
    text = br.build(tmp_path / "none", tmp_path / "R.md", tmp_path / "c", None)
    assert "R4 (diverse data + augmentation): pending first run" in text
