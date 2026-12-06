"""R4 data mixture: MUCS 2021 train (as R2) + IndicVoices Hindi + Kathbath Hindi + FLEURS hi_in, with leakage guards.

Everything is fetched INSIDE Colab (Hugging Face datasets streaming, Zenodo, OpenSLR); nothing goes through the author's Mac.
Pure logic (selection, filtering, speaker rules, leakage) is separated from fetching so it is unit-tested without network.

Sources and licences (read on 2026-12-06, see docs/R4_PLAN.md):
  mucs      OpenSLR SLR104 train archive, CC BY-SA 4.0       10 h (the same utterances as R2's h10)
  indicvoices  ai4bharat/IndicVoices `hindi`, CC BY 4.0, gated   6 h (non-read scenarios; speaker cap)
  kathbath  ai4bharat/Kathbath `hindi`, CC BY 4.0 (packaging CC0), gated   2 h (read speech)
  fleurs    google/fleurs `hi_in`, CC BY 4.0, not gated      4 h (read speech, official speaker-disjoint splits)
  demand    DEMAND noise, CC BY 4.0 (Zenodo 1227121)         noise only, never transcribed
Common Voice Hindi is excluded: it is only distributed through the Mozilla Data Collective behind a manual account step.

The Hugging Face token is passed to datasets as an argument and is never written to disk, Drive or logs.
"""

from __future__ import annotations

import io
import json
import random
import re
import subprocess
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 16000
HF_SOURCES = ("indicvoices", "kathbath", "fleurs")


@dataclass
class Spec:
    name: str
    repo: str
    config: str
    licence: str
    gated: bool
    train_split: str
    dev_split: str
    audio_col: str
    text_cols: tuple[str, ...]
    speaker_col: str | None
    train_hours: float
    dev_utts: int
    max_per_speaker: int = 1_000_000
    dev_max_per_speaker: int = 1_000_000
    min_s: float = 2.0
    max_s: float = 29.0
    min_words: int = 3
    scenario_col: str | None = None
    exclude_scenario_substr: tuple[str, ...] = ()
    shuffle_buffer: int = 2000
    scan_limit: int = 400_000  # hard cap on rows read per split, so a filter that rejects everything cannot run forever
    note: str = ""


SPECS: dict[str, Spec] = {
    "indicvoices": Spec("indicvoices", "ai4bharat/IndicVoices", "hindi", "CC BY 4.0", True, "train", "valid", "audio_filepath",
                        ("text", "verbatim", "normalized"), "speaker_id", 6.0, 300, max_per_speaker=25, dev_max_per_speaker=10,
                        scenario_col="scenario", exclude_scenario_substr=("read",),
                        note="extempore and conversational scenarios; read-aloud scenarios are skipped"),
    "kathbath": Spec("kathbath", "ai4bharat/Kathbath", "hindi", "CC BY 4.0 (card); packaging CC0", True, "train", "valid",
                     "audio_filepath", ("text",), "speaker_id", 2.0, 200, max_per_speaker=15, dev_max_per_speaker=8,
                     note="read speech of IndicCorp sentences, phone microphones"),
    "fleurs": Spec("fleurs", "google/fleurs", "hi_in", "CC BY 4.0", False, "train", "validation", "audio", ("transcription",), None,
                   4.0, 200, note="read speech; no speaker id, speaker-disjoint by the official train/validation split"),
}

DEMAND_ZENODO = "https://zenodo.org/records/1227121/files/{name}_16k.zip"
DEMAND_SETS = ("STRAFFIC", "PSTATION", "PCAFETER", "OOFFICE", "TBUS", "DKITCHEN", "SPSQUARE", "OHALLWAY")  # about 0.9 GB zipped
DEMAND_EXPECTED_MB = 700.0  # lower bound on the downloaded zips, sanity only

_TAG = re.compile(r"\[[^\]]*\]|<[^>]*>|\{[^}]*\}")
_LATIN = re.compile(r"[A-Za-z]")
_DEVA = re.compile(r"[ऀ-ॿ]")


# ---------------------------------------------------------------- text and audio helpers ----------------------------------
def clean_text(text: str | None) -> str:
    """Strip annotation tags such as [laughter] or <noise>, collapse whitespace. Script and case are left as written."""
    t = _TAG.sub(" ", text or "")
    return re.sub(r"\s+", " ", t).strip()


def script_ok(text: str, min_share: float = 0.9) -> bool:
    """At least `min_share` of the letters are Devanagari or Latin (drops rows in other scripts and mostly-symbol rows)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    good = sum(1 for c in letters if _DEVA.match(c) or _LATIN.match(c))
    return good / len(letters) >= min_share


def latin_word_share(texts: list[str]) -> float:
    """Share of words that contain a Latin letter: a rough indicator of how much code-mixing in Latin script a source has."""
    words = [w for t in texts for w in t.split()]
    return sum(1 for w in words if _LATIN.search(w)) / max(1, len(words))


def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x.astype(np.float32)
    try:
        import librosa

        return librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=SR)
    except ImportError:
        m = int(round(len(x) * SR / sr))
        return np.interp(np.linspace(0, len(x) - 1, m), np.arange(len(x)), x).astype(np.float32)


def decode_audio(audio) -> np.ndarray:
    """HF Audio(decode=False) cell ({'bytes', 'path'}) or an {'array', 'sampling_rate'} dict -> float32 mono 16 kHz."""
    import soundfile as sf

    if "array" in audio and audio["array"] is not None:
        x, sr = np.asarray(audio["array"], dtype=np.float32), int(audio["sampling_rate"])
    else:
        try:
            x, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
        except Exception:  # codecs libsndfile lacks: fall back to librosa/audioread (ffmpeg)
            import librosa

            x, sr = librosa.load(io.BytesIO(audio["bytes"]), sr=None, mono=False)
            x = np.atleast_2d(x).T
        x = x.mean(axis=1)
    return to_16k(x, sr)


# ---------------------------------------------------------------- selection (pure) --------------------------------------
def row_text(row: dict, spec: Spec) -> str:
    for c in spec.text_cols:
        t = clean_text(row.get(c))
        if t:
            return t
    return ""


def row_ok(row: dict, spec: Spec, text: str, duration: float | None) -> str | None:
    """None if the row may be used, else the reason it is dropped (counted in the report)."""
    if spec.scenario_col and any(s in str(row.get(spec.scenario_col, "")).lower() for s in spec.exclude_scenario_substr):
        return "scenario"
    if len(text.split()) < spec.min_words:
        return "too_few_words"
    if not script_ok(text):
        return "script"
    if duration is not None and not (spec.min_s <= duration <= spec.max_s):
        return "duration"
    return None


def consume(rows, spec: Spec, split: str, out_dir: str | Path, target_hours: float | None, max_utts: int | None,
            max_per_speaker: int, exclude_speakers: set[str] | None = None, decode=decode_audio, id_prefix: str | None = None,
            log=print) -> tuple[list[dict], dict]:
    """Walk `rows` (any iterable of dicts, e.g. a streaming HF dataset) and keep usable utterances until the hours or utterance
    target is met. Audio is decoded and written as 16 kHz WAV only for rows that pass every cheap filter, and the measured
    duration is what counts toward the hours. Returns (records, stats)."""
    import soundfile as sf

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exclude_speakers = exclude_speakers or set()
    per_spk: Counter = Counter()
    drops: Counter = Counter()
    recs: list[dict] = []
    seconds, scanned = 0.0, 0
    prefix = id_prefix or f"{spec.name}_{split}"
    for row in rows:
        scanned += 1
        if scanned > spec.scan_limit:
            drops["scan_limit"] += 1
            break
        text = row_text(row, spec)
        dur = row.get("duration")
        dur = float(dur) if isinstance(dur, (int, float)) else None
        why = row_ok(row, spec, text, dur)
        spk = f"{spec.name}:{row[spec.speaker_col]}" if spec.speaker_col and row.get(spec.speaker_col) is not None \
            else f"{spec.name}:{split}:nospk"
        if not why and spk in exclude_speakers:
            why = "speaker_in_other_split"
        if not why and per_spk[spk] >= max_per_speaker:
            why = "speaker_cap"
        if why:
            drops[why] += 1
            continue
        try:
            x = decode(row[spec.audio_col])
        except Exception as e:  # one bad file must not stop a 30 minute fetch
            drops["undecodable"] += 1
            if drops["undecodable"] <= 3:
                log(f"  {spec.name}: skipped an undecodable row ({type(e).__name__}: {e})")
            continue
        d = len(x) / SR
        if not (spec.min_s <= d <= spec.max_s):
            drops["duration"] += 1
            continue
        i = len(recs)
        dst = out_dir / f"{prefix}_{i:06d}.wav"
        sf.write(str(dst), x, SR, subtype="PCM_16")
        recs.append({"id": f"{prefix}_{i:06d}", "speaker": spk, "audio": str(dst), "text": text, "duration_s": round(d, 3),
                     "source": spec.name, "split": "train" if split == spec.train_split else "dev"})
        per_spk[spk] += 1
        seconds += d
        if i % 500 == 499:
            log(f"  {spec.name} {split}: {len(recs)} utterances, {seconds / 3600:.2f} h after {scanned} rows")
        if (target_hours is not None and seconds >= target_hours * 3600.0) or (max_utts is not None and len(recs) >= max_utts):
            break
    stats = {"rows_scanned": scanned, "kept": len(recs), "hours": round(seconds / 3600.0, 3), "dropped": dict(drops),
             "speakers": len(per_spk), "max_utts_one_speaker": max(per_spk.values()) if per_spk else 0}
    return recs, stats


def build_source(spec: Spec, open_rows, out_dir: str | Path, seed: int = 0, log=print) -> tuple[list[dict], dict]:
    """Dev first (so training can exclude the dev speakers), then train. `open_rows(split, shuffle_seed)` yields row dicts."""
    out_dir = Path(out_dir)
    dev, dstats = consume(open_rows(spec.dev_split, None), spec, spec.dev_split, out_dir / "dev", None, spec.dev_utts,
                          spec.dev_max_per_speaker, log=log)
    dev_spk = {r["speaker"] for r in dev}
    train, tstats = consume(open_rows(spec.train_split, seed), spec, spec.train_split, out_dir / "train", spec.train_hours, None,
                            spec.max_per_speaker, exclude_speakers=dev_spk, log=log)
    for r in dev:
        r["split"] = "dev"
    for r in train:
        r["split"] = "train"
    check_speaker_disjoint(train + dev, spec.speaker_col is not None)
    return train + dev, {"train": tstats, "dev": dstats, "licence": spec.licence, "repo": spec.repo, "config": spec.config,
                         "latin_word_share_train": round(latin_word_share([r["text"] for r in train]), 4),
                         "mean_utt_s_train": round(sum(r["duration_s"] for r in train) / max(1, len(train)), 2)}


def check_speaker_disjoint(recs: list[dict], speakers_known: bool = True) -> None:
    """No speaker id in both train and dev. For sources without speaker ids (FLEURS) the 'speaker' is a per split placeholder,
    so this passes trivially and disjointness rests on the official split (stated in the report)."""
    by: dict[str, set[str]] = {}
    for r in recs:
        by.setdefault(r["speaker"], set()).add(r["split"])
    bad = {s: v for s, v in by.items() if len(v) > 1}
    if bad:
        raise AssertionError(f"speaker in both train and dev: {sorted(bad)[:5]}")


# ---------------------------------------------------------------- Hugging Face streaming (Colab only) ---------------------
def preflight(token: str, names: tuple[str, ...] = HF_SOURCES) -> dict[str, str]:
    """For each gated source try to read its README with the token: tells the author which dataset page still needs the
    'agree to terms' click. Returns {source: 'ok' or a short reason}. The token is not printed."""
    from huggingface_hub import hf_hub_download

    out = {}
    for n in names:
        s = SPECS[n]
        try:
            hf_hub_download(s.repo, "README.md", repo_type="dataset", token=token)
            out[n] = "ok"
        except Exception as e:
            out[n] = f"{type(e).__name__}: accept the terms at https://huggingface.co/datasets/{s.repo} with the same account, "\
                     "and check the token has read access"
    return out


def hf_rows(spec: Spec, token: str):
    """Factory for `build_source`: streaming rows with undecoded audio. Train is shuffled (shard order and a buffer) with `seed`."""
    from datasets import Audio, load_dataset

    def open_rows(split: str, seed: int | None):
        ds = load_dataset(spec.repo, spec.config, split=split, streaming=True, token=token if spec.gated else None)
        ds = ds.cast_column(spec.audio_col, Audio(decode=False))
        if seed is not None:
            ds = ds.shuffle(seed=seed, buffer_size=spec.shuffle_buffer)
        return iter(ds)

    return open_rows


# ---------------------------------------------------------------- DEMAND noise ------------------------------------------
def fetch_demand(dest: str | Path, names: tuple[str, ...] = DEMAND_SETS, log=print) -> Path | None:
    """Download and unzip the chosen DEMAND 16 kHz sets (about 100 MB each) from Zenodo. Returns the directory, or None if
    nothing could be fetched (training then uses synthetic noise only and says so)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    got = 0
    for n in names:
        z = dest / f"{n}_16k.zip"
        if not (dest / n).exists():
            r = subprocess.run(["curl", "-L", "--fail", "--retry", "3", "-C", "-", "-o", str(z), DEMAND_ZENODO.format(name=n)])
            if r.returncode != 0 or not z.exists():
                log(f"  DEMAND {n}: download failed (curl exit {r.returncode}); skipping this set")
                continue
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dest / n)
            z.unlink()
        got += 1
    log(f"DEMAND: {got}/{len(names)} sets available in {dest}")
    return dest if got else None


# ---------------------------------------------------------------- held-out prompt guard ---------------------------------
def load_prompts(path: str | Path) -> list[str]:
    """Texts of the prompts the author read for the held-out set (data/prompts/hinglish_prompts.txt: `text | entities`)."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            t = line.partition("|")[0].strip()
            if t:
                out.append(t)
    return out


def prompt_hits(texts: list[str], prompts: list[str]) -> list[int]:
    """Indices of `texts` that equal (canonical, script-insensitive) or nearly equal (difflib >= 0.85) any prompt."""
    from train.eval_r2 import TextIndex

    idx = TextIndex(prompts)
    return [i for i, t in enumerate(texts) if (lk := idx.lookup(t))["exact_canon"] or lk["near"]]


def filter_prompt_leaks(recs: list[dict], prompts: list[str]) -> tuple[list[dict], list[dict]]:
    bad = set(prompt_hits([r["text"] for r in recs], prompts))
    return [r for i, r in enumerate(recs) if i not in bad], [r for i, r in enumerate(recs) if i in bad]


def assert_no_prompt_leak(recs: list[dict], prompts: list[str]) -> None:
    """Hard check, run from the other direction too (index over the training texts, look up every prompt)."""
    from train.eval_r2 import TextIndex

    if prompt_hits([r["text"] for r in recs], prompts):
        raise AssertionError("a training or dev text matches a held-out prompt")
    idx = TextIndex([r["text"] for r in recs])
    clash = [p for p in prompts if (lk := idx.lookup(p))["exact_canon"] or lk["near"]]
    if clash:
        raise AssertionError(f"{len(clash)} held-out prompts match training text, e.g. {clash[0]!r}")


def assert_no_r1_ids(recs: list[dict], r1_ids: list[str]) -> None:
    clash = sorted({r["id"] for r in recs} & set(r1_ids))
    if clash:
        raise AssertionError(f"{len(clash)} R1 test utterance ids in the R4 manifests, e.g. {clash[:3]}")


def assert_split_hygiene(recs: list[dict], r1_ids: list[str], mucs_dev_ids: set[str] | None = None) -> None:
    """Ids unique; no R1 test id anywhere; MUCS dev ids never in train; no speaker in two splits."""
    ids = [r["id"] for r in recs]
    if len(ids) != len(set(ids)):
        raise AssertionError("duplicate utterance ids in the mixture")
    assert_no_r1_ids(recs, r1_ids)
    train_ids = {r["id"] for r in recs if r["split"] == "train"}
    if mucs_dev_ids and train_ids & mucs_dev_ids:
        raise AssertionError("MUCS dev utterances are in the training set")
    check_speaker_disjoint(recs)


# ---------------------------------------------------------------- mixture statistics ------------------------------------
def mixture_stats(recs: list[dict]) -> dict:
    out: dict = {}
    for src in sorted({r["source"] for r in recs}):
        tr = [r for r in recs if r["source"] == src and r["split"] == "train"]
        dv = [r for r in recs if r["source"] == src and r["split"] == "dev"]
        out[src] = {"train_utts": len(tr), "train_hours": round(sum(r["duration_s"] for r in tr) / 3600.0, 3),
                    "train_speakers": len({r["speaker"] for r in tr}), "dev_utts": len(dv),
                    "dev_hours": round(sum(r["duration_s"] for r in dv) / 3600.0, 3),
                    "dev_speakers": len({r["speaker"] for r in dv})}
    tot = [r for r in recs if r["split"] == "train"]
    out["_total"] = {"train_utts": len(tot), "train_hours": round(sum(r["duration_s"] for r in tot) / 3600.0, 3),
                     "dev_utts": sum(r["split"] == "dev" for r in recs)}
    return out


def shuffle_train(recs: list[dict], seed: int) -> list[dict]:
    tr = sorted((r for r in recs if r["split"] == "train"), key=lambda r: r["id"])
    random.Random(seed).shuffle(tr)
    return tr


def check_heldout_local(train_texts: list[str], heldout_jsonl: str | Path) -> dict:
    """LOCAL post-hoc check (run on the Mac after downloading the zip): the author's actual held-out transcripts and prompts
    against the training texts the cell saved. The held-out transcripts never leave the Mac."""
    from train.eval_r2 import TextIndex

    rows = [json.loads(x) for x in Path(heldout_jsonl).read_text(encoding="utf-8").splitlines() if x.strip()]
    idx = TextIndex(train_texts)
    hits = []
    for r in rows:
        for field_ in ("text", "prompt"):
            if r.get(field_):
                lk = idx.lookup(r[field_])
                if lk["exact_canon"] or lk["near"]:
                    hits.append({"id": r["id"], "field": field_, "best_ratio": lk["best_ratio"]})
    return {"n_heldout": len(rows), "n_train_texts": len(train_texts), "n_hits": len(hits), "hits": hits}


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="local check of R4 training texts against the held-out transcripts")
    ap.add_argument("--texts", required=True, help="train_texts.txt from the R4 zip (one text per line)")
    ap.add_argument("--heldout", default="data/heldout/heldout.jsonl")
    a = ap.parse_args(argv)
    texts = [t for t in Path(a.texts).read_text(encoding="utf-8").splitlines() if t.strip()]
    rep = check_heldout_local(texts, a.heldout)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if rep["n_hits"]:
        raise SystemExit("held-out text found in the R4 training texts")


if __name__ == "__main__":
    main()
