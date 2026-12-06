import ast
import io
import json
import os
import re
import wave
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import needs_ffmpeg
from train import make_r4_cell, r4, r4_aug, r4_data

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "data" / "prompts" / "hinglish_prompts.txt"
SR = 16000


def speechlike(seconds=3.0, seed=0):
    """Amplitude-modulated harmonics: not speech, but band-limited like it and with pauses."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    env = np.clip(np.sin(2 * np.pi * 2.5 * t), 0, None)
    x = sum(np.sin(2 * np.pi * f * t) / (k + 1) for k, f in enumerate((150, 300, 450, 900, 1800, 2700)))
    return (0.3 * env * x / 2 + 0.002 * rng.normal(size=len(t))).astype(np.float32)


# ---- augmentation -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [0, 1, 159, 160, 161, 3200, 16001, 48000])
def test_every_effect_preserves_length_dtype_and_rate(n):
    rng = np.random.default_rng(0)
    x = (0.2 * rng.normal(size=n)).astype(np.float32)
    assert len(r4_aug.to_16k(r4_aug.mulaw_8bit(r4_aug.to_8k(x)), n)) == n
    aug = r4_aug.Augmenter(cfg=r4_aug.AugConfig(p=1.0))
    for seed in range(6):
        y, info = aug.apply(x, np.random.default_rng(seed), force=True)
        assert y.dtype == np.float32 and len(y) == n and np.all(np.isfinite(y))
        if n:
            assert np.max(np.abs(y)) <= 1.0 + 1e-6 and info["augmented"]


def test_codec_is_bandlimited_and_keeps_the_passband():
    t = np.arange(SR) / SR
    low = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    high = (0.3 * np.sin(2 * np.pi * 6000 * t)).astype(np.float32)
    f = lambda x: r4_aug.to_16k(r4_aug.mulaw_8bit(r4_aug.to_8k(x)), len(x))  # noqa: E731
    mid = slice(2000, -2000)
    assert 0.9 < np.std(f(low)[mid]) / np.std(low[mid]) < 1.1  # 1 kHz passes (companding adds a little distortion)
    assert np.std(f(high)[mid]) / np.std(high[mid]) < 0.05  # 6 kHz is above the 4 kHz telephone band


def test_mulaw_is_8bit_and_accurate_for_speechlike_levels():
    x = speechlike()
    y = r4_aug.mulaw_8bit(x)
    assert len(np.unique(np.round(y * 1e6))) <= 256
    assert r4_aug.measured_snr_db(x, y) > 28.0  # G.711 gives about 35 to 38 dB on speech; 8-bit mu-law law quantisation


@needs_ffmpeg
def test_codec_matches_ffmpeg_g711_closely(tmp_path):
    import soundfile as sf

    from data.degrade import mulaw_roundtrip

    x = speechlike(2.0, seed=3)
    src = tmp_path / "a.wav"
    sf.write(str(src), x, SR, subtype="PCM_16")
    ref, sr = sf.read(str(mulaw_roundtrip(src, tmp_path / "b.wav")), dtype="float32")
    assert sr == 8000
    mine = r4_aug.mulaw_8bit(r4_aug.to_8k(x))
    n = min(len(ref), len(mine))
    c = np.corrcoef(ref[200:n - 200], mine[200:n - 200])[0, 1]
    assert c > 0.99, c


def test_add_at_snr_is_exact_over_the_clip():
    x = speechlike()
    rng = np.random.default_rng(1)
    for snr in (5.0, 12.5, 20.0):
        for kind in ("white", "pink"):
            nz = r4_aug.white(len(x), rng) if kind == "white" else r4_aug.pink(len(x), rng)
            y = r4_aug.add_at_snr(x, nz, snr)
            assert abs(r4_aug.measured_snr_db(x, y) - snr) < 0.05


def test_pink_noise_has_more_low_frequency_energy():
    p = r4_aug.pink(SR * 4, np.random.default_rng(0))
    s = np.abs(np.fft.rfft(p)) ** 2
    assert s[10:200].mean() > 5 * s[3000:6000].mean()


def test_frame_drops_zero_whole_20ms_frames():
    x8 = np.ones(8000, dtype=np.float32)
    y = r4_aug.drop_frames(x8, 0.1, np.random.default_rng(0))
    n_frames = 8000 // 160
    zero_frames = sum(1 for f in range(n_frames) if not y[f * 160:(f + 1) * 160].any())
    assert zero_frames == round(0.1 * n_frames) and y.sum() == 8000 - zero_frames * 160
    assert r4_aug.drop_frames(x8, 0.0, np.random.default_rng(0)).sum() == 8000


def test_augmenter_rate_snr_range_and_mix():
    aug = r4_aug.Augmenter(cfg=r4_aug.AugConfig(p=0.5), seed=1)
    x = speechlike(1.0)
    rng = np.random.default_rng(7)
    infos = [aug.apply(x, rng)[1] for _ in range(600)]
    share = np.mean([i["augmented"] for i in infos])
    assert 0.44 < share < 0.56
    on = [i for i in infos if i["augmented"]]
    assert all(i["tel"] or i["noise"] for i in on)  # at least one effect on every augmented sample
    snrs = [i["snr_db"] for i in on if i["snr_db"] is not None]
    assert 5.0 <= min(snrs) and max(snrs) <= 20.0 and 11 < np.mean(snrs) < 14
    assert all(0.0 <= i["loss"] <= 0.10 for i in on)
    assert {i["noise"] for i in on} <= {None, "white", "pink"}  # no DEMAND and no speech pool: synthetic only


def test_white_noise_after_codec_measures_the_drawn_snr():
    x = speechlike(2.0)
    aug = r4_aug.Augmenter(cfg=r4_aug.AugConfig(p=1.0, p_tel=0.0, p_noise=1.0, noise_mix={"white": 1.0}))
    y, info = aug.apply(x, np.random.default_rng(2))
    assert info["noise"] == "white" and not info["tel"]
    assert abs(r4_aug.measured_snr_db(x, y) - info["snr_db"]) < 0.1


def test_noise_bank_demand_and_babble(tmp_path):
    import soundfile as sf

    rng = np.random.default_rng(0)
    d = tmp_path / "demand" / "STRAFFIC"
    d.mkdir(parents=True)
    for i in range(2):
        sf.write(str(d / f"ch{i:02d}.wav"), (0.1 * rng.normal(size=SR * 5)).astype(np.float32), SR)
    speech = []
    for i in range(7):
        sf.write(str(tmp_path / f"s{i}.wav"), speechlike(1.5, i), SR)
        speech.append(str(tmp_path / f"s{i}.wav"))
    bank = r4_aug.NoiseBank.from_dirs(tmp_path / "demand", speech)
    assert bank.available() == ["demand", "babble", "white", "pink"]
    n = SR * 2
    for kind in ("demand", "babble", "white", "pink"):
        z = bank.draw(kind, n, rng)
        assert len(z) == n and np.all(np.isfinite(z)) and r4_aug.power(z) > 0
    assert r4_aug.NoiseBank.from_dirs(None, speech[:3]).available() == ["white", "pink"]  # < 6 clips: no babble
    aug = r4_aug.Augmenter(bank, r4_aug.AugConfig(p=1.0, p_noise=1.0), seed=0)
    kinds = {aug.apply(speechlike(1.0), np.random.default_rng(s))[1]["noise"] for s in range(60)}
    assert {"demand", "babble"} <= kinds


# ---- mixture builder ----------------------------------------------------------------------------------------------------
def spec(**kw):
    base = dict(name="src", repo="x/y", config="c", licence="CC BY 4.0", gated=False, train_split="train", dev_split="valid",
                audio_col="audio", text_cols=("text",), speaker_col="spk", train_hours=0.01, dev_utts=4, max_per_speaker=3,
                dev_max_per_speaker=2, scenario_col="sc", exclude_scenario_substr=("read",))
    base.update(kw)
    return r4_data.Spec(**base)


def fake_rows(n, spk_of, seconds=3.0, text="यह एक test वाक्य है", scenario="extempore", spk_prefix="s"):
    return [{"audio": {"array": np.zeros(int(seconds * SR), dtype=np.float32), "sampling_rate": SR}, "text": text, "duration": seconds,
             "spk": f"{spk_prefix}{spk_of(i)}", "sc": scenario} for i in range(n)]


def test_text_helpers():
    assert r4_data.clean_text("हाँ [laughter] ठीक <noise> है  ") == "हाँ ठीक है"
    assert r4_data.script_ok("यह test है") and not r4_data.script_ok("これは日本語です") and not r4_data.script_ok("123 !!")
    assert r4_data.latin_word_share(["a b", "क ख"]) == 0.5


def test_consume_stops_at_target_hours_and_reports_measured_hours(tmp_path):
    sp = spec(train_hours=0.01, max_per_speaker=100)  # 36 s = 12 utterances of 3 s
    recs, st = r4_data.consume(iter(fake_rows(100, lambda i: i)), sp, "train", tmp_path, 0.01, None, 100)
    assert len(recs) == 12 and st["hours"] == pytest.approx(0.01, abs=0.001) and st["kept"] == 12
    import soundfile as sf

    info = sf.info(recs[0]["audio"])
    assert info.samplerate == SR and info.frames == 3 * SR and recs[0]["split"] == "train" and recs[0]["source"] == "src"


def test_consume_filters_and_speaker_cap(tmp_path):
    rows = (fake_rows(10, lambda i: 0)  # one speaker: capped at 3
            + fake_rows(2, lambda i: 1, scenario="Read Speech")  # excluded scenario
            + fake_rows(2, lambda i: 2, text="दो शब्द")  # too few words
            + fake_rows(2, lambda i: 3, seconds=40.0)  # too long
            + fake_rows(2, lambda i: 4, text="これは日本語です です です")  # wrong script
            + fake_rows(2, lambda i: 5, seconds=0.5))  # too short
    for r in rows:
        r["audio"]["array"] = r["audio"]["array"][: int(r["duration"] * SR)]
    recs, st = r4_data.consume(iter(rows), spec(), "train", tmp_path, 1.0, None, 3)
    assert [r["speaker"] for r in recs].count("src:s0") == 3 and len(recs) == 3
    d = st["dropped"]
    assert d["speaker_cap"] == 7 and d["scenario"] == 2 and d["too_few_words"] == 2 and d["script"] == 2 and d["duration"] == 4


def test_build_source_dev_first_and_speaker_disjoint(tmp_path):
    # dev speakers d0..d3; the train stream contains those same speakers plus fresh ones: they must be skipped, never moved
    dev_rows = fake_rows(8, lambda i: i % 4, spk_prefix="d")
    train_rows = fake_rows(6, lambda i: i % 2, spk_prefix="d") + fake_rows(40, lambda i: i, spk_prefix="t")

    def open_rows(split, seed):
        return iter(dev_rows if split == "valid" else train_rows)

    sp = spec(train_hours=0.02, dev_utts=4, max_per_speaker=1)
    recs, st = r4_data.build_source(sp, open_rows, tmp_path)
    tr = [r for r in recs if r["split"] == "train"]
    dv = [r for r in recs if r["split"] == "dev"]
    assert len(dv) == 4 and all(r["speaker"].startswith("src:d") for r in dv)
    assert tr and all(r["speaker"].startswith("src:t") for r in tr)
    assert st["train"]["dropped"]["speaker_in_other_split"] == 6 and not ({r["speaker"] for r in tr} & {r["speaker"] for r in dv})
    assert len({r["id"] for r in recs}) == len(recs)


def test_source_without_speaker_ids_uses_per_split_placeholder(tmp_path):
    sp = spec(speaker_col=None, scenario_col=None, train_hours=0.005, dev_utts=2, max_per_speaker=10**6)

    def open_rows(split, seed):
        return iter(fake_rows(20, lambda i: i))

    recs, _ = r4_data.build_source(sp, open_rows, tmp_path)
    assert {r["speaker"] for r in recs if r["split"] == "dev"} == {"src:valid:nospk"}
    assert {r["speaker"] for r in recs if r["split"] == "train"} == {"src:train:nospk"}


def test_decode_audio_reads_flac_bytes_and_resamples():
    import soundfile as sf

    x = speechlike(1.0)
    b = io.BytesIO()
    sf.write(b, x, SR, format="FLAC")
    y = r4_data.decode_audio({"bytes": b.getvalue(), "path": "a.flac"})
    assert len(y) == SR and np.abs(y - x).max() < 1e-3
    b2 = io.BytesIO()
    sf.write(b2, speechlike(1.0)[::2][:8000], 8000, format="WAV")
    assert len(r4_data.decode_audio({"bytes": b2.getvalue()})) in (16000, 15999, 16001)


def test_mixture_stats_hours_per_source():
    recs = [{"id": f"m{i}", "source": "mucs", "split": "train", "speaker": f"m{i % 3}", "duration_s": 3600.0} for i in range(2)]
    recs += [{"id": "m_dev", "source": "mucs", "split": "dev", "speaker": "mdev", "duration_s": 1800.0},
             {"id": "k0", "source": "kathbath", "split": "train", "speaker": "k0", "duration_s": 1800.0}]
    st = r4_data.mixture_stats(recs)
    assert st["mucs"]["train_hours"] == 2.0 and st["mucs"]["dev_hours"] == 0.5 and st["kathbath"]["train_hours"] == 0.5
    assert st["_total"]["train_hours"] == 2.5 and st["_total"]["train_utts"] == 3 and st["_total"]["dev_utts"] == 1


def test_target_mixture_fits_the_stated_budget():
    hours = {"mucs": r4.MUCS_HOURS, **{k: s.train_hours for k, s in r4_data.SPECS.items()}}
    assert 15 <= sum(hours.values()) <= 25
    assert set(r4_data.SPECS) == {"indicvoices", "kathbath", "fleurs"}
    assert r4_data.SPECS["indicvoices"].gated and r4_data.SPECS["kathbath"].gated and not r4_data.SPECS["fleurs"].gated
    assert all(s.licence.startswith("CC") for s in r4_data.SPECS.values())
    e = r4.estimate(sum(r4.expected_utts().values()), 1100)
    assert e["total_h"] <= 5.0 and e["parts_min"]["train"] > 60


# ---- leakage guards ---------------------------------------------------------------------------------------------------
def test_prompts_file_is_parsed_without_entities():
    ps = r4_data.load_prompts(PROMPTS)
    assert len(ps) >= 150 and all("|" not in p and not p.startswith("#") for p in ps)


def test_prompt_guard_drops_exact_and_near_matches_and_asserts():
    ps = r4_data.load_prompts(PROMPTS)
    p = ps[0]
    near = p + " ही"
    recs = [{"id": "a", "text": p, "split": "train"}, {"id": "b", "text": near, "split": "train"},
            {"id": "c", "text": "आज हम spoken tutorial सीखेंगे", "split": "train"},
            {"id": "d", "text": "इस tutorial में हम writer सीखेंगे", "split": "dev"}]
    kept, dropped = r4_data.filter_prompt_leaks(recs, ps)
    assert {r["id"] for r in dropped} == {"a", "b"} and {r["id"] for r in kept} == {"c", "d"}
    r4_data.assert_no_prompt_leak(kept, ps)
    with pytest.raises(AssertionError):
        r4_data.assert_no_prompt_leak(recs, ps)
    romanised = [{"id": "e", "text": "main kal office jaunga", "split": "train"}]  # script-insensitive match to a Devanagari prompt?
    assert isinstance(r4_data.prompt_hits([r["text"] for r in romanised], ps), list)


def test_every_real_prompt_is_caught_when_it_leaks():
    ps = r4_data.load_prompts(PROMPTS)
    recs = [{"id": f"p{i}", "text": t, "split": "train"} for i, t in enumerate(ps)]
    assert len(r4_data.prompt_hits([r["text"] for r in recs], ps)) == len(ps)


def test_split_hygiene_asserts():
    base = [{"id": "a", "speaker": "s1", "split": "train"}, {"id": "b", "speaker": "s2", "split": "dev"}]
    r4_data.assert_split_hygiene(base, ["r1_x"], {"b"})
    with pytest.raises(AssertionError, match="R1 test"):
        r4_data.assert_split_hygiene(base, ["a"], set())
    with pytest.raises(AssertionError, match="MUCS dev"):
        r4_data.assert_split_hygiene([{"id": "b", "speaker": "s3", "split": "train"}], [], {"b"})
    with pytest.raises(AssertionError, match="duplicate"):
        r4_data.assert_split_hygiene(base + [{"id": "a", "speaker": "s9", "split": "train"}], [], set())
    with pytest.raises(AssertionError, match="both train and dev"):
        r4_data.assert_split_hygiene(base + [{"id": "c", "speaker": "s1", "split": "dev"}], [], set())


def test_local_heldout_check_flags_a_transcript_in_the_training_texts(tmp_path):
    ho = tmp_path / "h.jsonl"
    ho.write_text(json.dumps({"id": "hb_0", "text": "कल मेरी meeting सुबह दस बजे है", "prompt": "कल मेरी meeting सुबह दस बजे है"},
                             ensure_ascii=False) + "\n", encoding="utf-8")
    assert r4_data.check_heldout_local(["कुछ और वाक्य यहाँ है"], ho)["n_hits"] == 0
    assert r4_data.check_heldout_local(["कल मेरी meeting सुबह दस बजे है"], ho)["n_hits"] == 2


def test_mucs_selection_reproduces_r2_h10_when_the_pool_is_unchanged():
    # R4 reuses colab_prep.prepare with the R2 arguments; this pins that the arguments are R2's (sweep.json says 6040 utts at 10 h)
    sweep = json.loads((ROOT / "results" / "r2" / "sweep.json").read_text())
    assert r4.SEED == sweep["seed"] and r4.MUCS_DEV == sweep["dev_set"]["n_utterances"] and r4.MUCS_HOURS == 10.0
    assert r4.expected_utts()["mucs"] == [p for p in sweep["points"] if p["hours_requested"] == 10.0][0]["n_train_utts"]


# ---- the Colab cell ---------------------------------------------------------------------------------------------------
def test_cell_is_one_parsable_cell_with_everything_embedded():
    src = make_r4_cell.build()
    ast.parse(src)
    assert src.startswith("# BoloBench R4") and "get_ipython().system('nvidia-smi -L')" in src
    assert "assert torch.cuda.is_available()" in src and "drive.mount('/content/drive')" in src and "pip -q install" in src
    blob = src.split("_json.loads(r'''", 1)[1].split("''')", 1)[0]
    assert blob.isascii()
    files = json.loads(blob)
    for p in make_r4_cell.FILES:
        assert f"/content/bolobench/{p}" in files
        if p.endswith(".py"):
            assert files[f"/content/bolobench/{p}"] == (ROOT / p).read_text(encoding="utf-8")
    assert len(json.loads(files["/content/bolobench/data/manifests/mucs_r1_ids.json"])["ids"]) == 500
    assert files["/content/bolobench/data/prompts/hinglish_prompts.txt"] == PROMPTS.read_text(encoding="utf-8")
    assert "r4.colab_main(" in src and "files.download(" in src and "SKIP_UNAVAILABLE" in src and "about " in src.split("\n")[1]
    exp = json.loads(re.search(r"^EXPECT = (.*)$", src, re.M).group(1))
    sweep = json.loads((ROOT / "results" / "r2" / "sweep.json").read_text())
    assert exp["dev_ids_sha1"] == sweep["dev_set"]["ids_sha1"]


def test_embedded_modules_do_not_import_unembedded_repo_modules():
    embedded = {p[:-3].replace("/", ".") for p in make_r4_cell.FILES if p.endswith(".py")} | {"bench", "data", "train"}
    for p in make_r4_cell.FILES:
        if not p.endswith(".py"):
            continue
        for m in re.findall(r"^\s*(?:from|import)\s+((?:bench|data|train|common)(?:\.[\w.]+)?)\b(?!\w)", (ROOT / p).read_text(), re.M):
            assert m in embedded, f"{p} imports {m}, which the cell does not embed"
        for m in re.findall(r"^\s*from\s+(?:bench|data|train)\s+import\s+([\w, ]+)", (ROOT / p).read_text(), re.M):
            for name in (x.strip() for x in m.split(",")):
                assert any(e.endswith("." + name) for e in embedded) or name in embedded, f"{p}: {name} not embedded"


def test_token_is_asked_hidden_and_never_stored():
    src = make_r4_cell.build()
    assert "getpass.getpass" in (ROOT / "train" / "r4.py").read_text() and "HF_TOKEN" in (ROOT / "train" / "r4.py").read_text()
    for p in ("train/r4.py", "train/r4_data.py"):
        code = (ROOT / p).read_text()
        for bad in ("notebook_login", "huggingface-cli", "login(", "HF_TOKEN\"] =", "environ[", "write_text(token", ".write(token"):
            assert bad not in code.replace('userdata.get("HF_TOKEN")', ""), f"{p} contains {bad}"
    assert "hf_" not in re.sub(r"[a-z]hf_|_hf_|hf_rows|hf_hub", "", src.split("_json.loads", 1)[0].replace("HF_TOKEN", ""))


def test_nothing_that_runs_on_colab_reads_the_authors_recordings():
    assert "heldout" not in (ROOT / "train" / "r4.py").read_text().replace("heldout set is NOT", "").replace("held-out", "").replace(
        "heldout/ho", "")  # r4.py has no path to data/heldout
    data_code = (ROOT / "train" / "r4_data.py").read_text()
    assert data_code.count("data/heldout") == 1  # the local-only CLI default (check_heldout_local), never called by r4.colab_main
    assert "check_heldout_local" not in (ROOT / "train" / "r4.py").read_text()
    assert "bolobench_r4" in make_r4_cell.build()


def test_zip_has_only_small_non_audio_files(tmp_path):
    (tmp_path / "eval" / "hyps").mkdir(parents=True)
    (tmp_path / "adapter").mkdir()
    for n in ("prep_report.json", "train_texts.txt", "dev_r4.json", "dev_r4_noaug.json"):
        (tmp_path / n).write_text("{}")
    (tmp_path / "adapter" / "train_summary.json").write_text("{}")
    (tmp_path / "adapter" / "adapter_model.safetensors").write_bytes(b"x" * 10)
    (tmp_path / "eval" / "a__clean16k__test.json").write_text("{}")
    (tmp_path / "eval" / "hyps" / "h.json").write_text("{}")
    (tmp_path / "x.wav").write_bytes(b"x")
    import zipfile

    names = set(zipfile.ZipFile(r4.make_zip(tmp_path, tmp_path / "z.zip")).namelist())
    assert names == {"r4/prep_report.json", "r4/train_texts.txt", "r4/dev_r4.json", "r4/dev_r4_noaug.json",
                     "r4/train_summary_adapter.json", "r4/eval/a__clean16k__test.json", "r4/eval/hyps/h.json"}


def test_ho_driver_knows_the_r4_runner():
    from bench import ho

    assert ho.R4_NAME == r4.LOCAL_RUNNER and "r4" in ho.LOCAL and "r4" not in ho.build.__code__.co_varnames


# ---- CPU dry run with whisper-tiny: training with augmentation (2 steps), resume, dev per source, R1-style result ------------------
TINY = os.environ.get("BOLOBENCH_TINY_WHISPER")  # directory with a local openai/whisper-tiny snapshot


def write_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


@pytest.mark.skipif(not TINY, reason="set BOLOBENCH_TINY_WHISPER to a whisper-tiny snapshot dir for the CPU dry run")
def test_dry_run_whisper_tiny_train_with_augmentation_and_dev_per_source(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("librosa")
    from train import lora_whisper

    recs = []
    for s in ("mucs", "fleurs"):
        for split, n in (("train", 8), ("dev", 3)):
            for i in range(n):
                p = tmp_path / "a" / f"{s}_{split}_{i}.wav"
                p.parent.mkdir(exist_ok=True)
                write_wav(p, speechlike(2.0 + 0.2 * i, seed=i))
                recs.append({"id": f"{s}_{split}_{i}", "speaker": f"{s}:{split}{i}", "audio": str(p), "text": "यह एक test वाक्य है",
                             "duration_s": 2.0 + 0.2 * i, "source": s, "split": split})
    aug = r4.make_augmenter([r for r in recs if r["split"] == "train"], None, cfg=r4_aug.AugConfig(p=1.0))
    seen_calls = []
    inner = aug.__call__

    def spy(a, i=0):
        y = inner(a, i)
        seen_calls.append((len(a), len(y)))
        return y

    out = tmp_path / "drive" / "adapter"
    s = r4.train_arm([r for r in recs if r["split"] == "train"], out, spy, TINY, epochs=1, save_steps=1, per_device_batch=4,
                     grad_accum=1, min_steps=2, max_steps=2, grad_checkpointing=False)
    assert (out / "adapter_config.json").exists() and s["augmented"] is True and s["dev_mer"] is None
    assert seen_calls and all(a == b for a, b in seen_calls)  # the augmenter was used on training audio, lengths preserved
    assert r4.train_arm([], out, None, TINY)["steps"] == s["steps"]  # finished run is not repeated
    assert not list(out.glob("checkpoint-*"))
    dev = r4.dev_by_source(recs)
    assert {k: len(v) for k, v in dev.items()} == {"fleurs": 3, "mucs": 3}
    logs: list[str] = []
    res = r4.dev_eval(dev, {"whisper-small-lora-r4": out, "zero": None}, tmp_path / "drive", TINY, batch_size=4, log=logs.append)
    assert set(res["models"]) == {"whisper-small-lora-r4", "zero"} and set(res["models"]["zero"]) == {"mucs", "fleurs"}
    assert res["models"]["zero"]["mucs"]["n_utterances"] == 3
    again = r4.dev_eval(dev, {"whisper-small-lora-r4": out}, tmp_path / "drive", TINY,
                        loader=lambda *a, **k: (_ for _ in ()).throw(AssertionError("reloaded")), log=lambda *_: None)
    assert again["models"]["zero"] == res["models"]["zero"]  # resumed from the cached hypotheses
    assert lora_whisper.total_hours([r for r in recs if r["split"] == "train"]) > 0
    # R4's R1-test path: eval_r2.run_all with a plan item that carries its own adapter dir and an experiment tag
    from train import eval_r2

    test = []
    for i in range(3):
        write_wav(tmp_path / "a" / f"t{i}.wav", speechlike(2.0, seed=10 + i))
        test.append({"id": f"t{i}", "text": "एक नया वाक्य है", "duration_s": 2.0, "audio": str(tmp_path / "a" / f"t{i}.wav")})
    plan = [{"runner": r4.RUNNER, "hours": None, "adapter": str(out), "conditions": ["clean16k"]}]
    eval_dir = tmp_path / "drive" / "eval"
    eval_r2.run_all(test_records=test, dev_records=[], seen_test={"t0"}, seen_dev=set(), degraded_dir=tmp_path / "deg", adapters_dir=eval_dir,
                    out_dir=eval_dir, base_model=TINY, plan=plan, log=lambda *_: None, batch_size=4,
                    extra_common={"experiment": "R4-test", "leakage": "leakage_r4.json"})
    res = json.loads((eval_dir / f"{r4.RUNNER}__clean16k__test.json").read_text())
    assert res["kind"] == "bench" and res["experiment"] == "R4-test" and res["runner"] == r4.RUNNER and res["n_utterances"] == 3
    assert res["unseen_text"]["n_utterances"] == 2 and res["model_id"].endswith("+lora-r4/hf-transformers/greedy")


@pytest.mark.skipif(not TINY, reason="set BOLOBENCH_TINY_WHISPER to a whisper-tiny snapshot dir for the CPU dry run")
def test_dry_run_training_resumes_from_checkpoint(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("librosa")
    from train import lora_whisper

    recs = []
    for i in range(8):
        p = tmp_path / f"u{i}.wav"
        write_wav(p, speechlike(2.0, seed=i))
        recs.append({"id": f"u{i}", "speaker": f"s{i}", "audio": str(p), "text": "यह एक test वाक्य है", "duration_s": 2.0, "source": "x",
                     "split": "train"})
    out = tmp_path / "ad"
    kw = dict(train_recs=recs, eval_recs=[], save_steps=1, per_device_batch=4, grad_accum=1, min_steps=1, grad_checkpointing=False)
    lora_whisper.train("", 0.0, str(out), TINY, 1, 0, max_steps=1, **kw)
    assert list(out.glob("checkpoint-1"))
    lora_whisper.train("", 0.0, str(out), TINY, 1, 0, max_steps=2, **kw)  # must continue from checkpoint-1, not restart
    assert json.loads((out / "train_summary.json").read_text())["steps"] == 2
