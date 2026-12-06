"""Colab-side data prep for R2: MUCS 2021 Hindi-English TRAIN archive (OpenSLR SLR104, CC BY-SA 4.0) -> manifest.

Runs inside Colab, so nothing is uploaded from the author's machine. Steps (see `prepare`):
  1. download Hindi-English_train.tar.gz (7.3 GB) from openslr.org, with mirror fallbacks, and extract it;
  2. read the Kaldi files (transcripts/{text,utt2spk,segments}) with data.mucs.read_kaldi, keep the same eligible
     utterances as R1 (2-25 s, >= 3 words);
  3. drop anything from a recording that appears in the R1 test subset and ASSERT no utterance id overlaps with
     data/manifests/mucs_r1_ids.json (the R1 test subset, which comes from the separate OpenSLR *test* archive);
  4. split by SPEAKER with data.manifest.build_manifest (no speaker in two splits), then fix the dev set to a seeded sample
     of ~300 utterances from the dev speakers;
  5. cut only the audio that will be used (the nested training subsets up to the largest sweep point, plus dev) to 16 kHz
     mono WAV.
The held-out recordings (the author's own speech) are never read: this module has no path to them.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import tarfile
from pathlib import Path

from data.manifest import build_manifest, check_no_leakage, write_jsonl
from data.mucs import eligible, read_kaldi
from train.lora_whisper import select_hours, total_hours

SOURCE = "mucs2021_hi_en_train"
ARCHIVE = "Hindi-English_train.tar.gz"
EXPECTED_BYTES = 7_332_628_101  # Content-Length seen on 2026-12-06 (all mirrors agreed); only used as a sanity check
# Mirrors listed on https://www.openslr.org/104/ (the page itself serves the file from openslr.org; EU/CN mirrors follow).
URLS = [
    f"https://www.openslr.org/resources/104/{ARCHIVE}",
    f"https://openslr.trmal.net/resources/104/{ARCHIVE}",
    f"https://openslr.elda.org/resources/104/{ARCHIVE}",
    f"https://openslr.magicdatatech.com/resources/104/{ARCHIVE}",
]
RATIOS = (0.85, 0.10, 0.05)  # train / dev / spare speakers; the spare split is simply never used


def download(urls: list[str], dest_dir: str | Path, expected_bytes: int = EXPECTED_BYTES, archive: str = ARCHIVE) -> Path:
    """Resumable download (curl -C -) trying each mirror in turn. Returns the archive path."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / archive
    if out.exists() and out.stat().st_size >= expected_bytes:
        print(f"archive already downloaded: {out}")
        return out
    last = None
    for url in urls:
        print(f"downloading {url}", flush=True)
        r = subprocess.run(["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", str(out), url])
        if r.returncode == 0 and out.exists() and out.stat().st_size >= expected_bytes:
            return out
        last = f"{url}: curl exit {r.returncode}, {out.stat().st_size if out.exists() else 0} bytes"
        print(f"  failed ({last}); trying the next mirror", flush=True)
    raise RuntimeError(f"all mirrors failed; last: {last}")


def extract(archive: str | Path, dest_dir: str | Path) -> Path:
    dest_dir = Path(dest_dir)
    done = dest_dir / ".extracted"
    if done.exists():
        print(f"already extracted: {dest_dir}")
        return dest_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"extracting {archive} -> {dest_dir} (several minutes)", flush=True)
    with tarfile.open(archive, "r:gz") as t:
        try:
            t.extractall(dest_dir, filter="data")
        except TypeError:  # Python without extraction filters (very old patch releases)
            t.extractall(dest_dir)  # noqa: S202
    done.write_text("ok")
    return dest_dir


def find_kaldi_root(base: str | Path) -> Path:
    """The directory that holds transcripts/{text,utt2spk,segments}, wherever the archive nests it."""
    hits = sorted(p.parent.parent for p in Path(base).rglob("segments") if p.parent.name == "transcripts")
    if not hits:
        raise FileNotFoundError(f"no transcripts/segments under {base}; is the archive extracted?")
    return hits[0]


def r1_recording(utt_id: str) -> str:
    """Recording key of an utterance id: the id without its trailing segment counter (`<spk>_<rec>_0042` -> `<spk>_<rec>`)."""
    return utt_id.rsplit("_", 1)[0]


def assert_no_r1_overlap(records: list[dict], r1_ids: list[str]) -> None:
    """Hard guarantee that no R1 test utterance can be in the training manifest (any split)."""
    clash = sorted({r["id"] for r in records} & set(r1_ids))
    if clash:
        raise AssertionError(f"{len(clash)} utterance ids overlap with the R1 test subset, e.g. {clash[:3]}")


def drop_r1_recordings(recs: list[dict], r1_ids: list[str]) -> tuple[list[dict], int]:
    """Belt and braces on top of the separate archives: also drop any recording the R1 test utterances came from."""
    bad = {r1_recording(i) for i in r1_ids}
    kept = [r for r in recs if r1_recording(r["id"]) not in bad]
    return kept, len(recs) - len(kept)


def pick_dev(manifest: list[dict], n_dev: int, seed: int) -> list[dict]:
    """Fixed seeded dev set: n_dev utterances sampled from the dev-speaker records; surplus dev records are dropped."""
    pool = sorted((r for r in manifest if r["split"] == "dev"), key=lambda r: r["id"])
    keep = {r["id"] for r in random.Random(seed).sample(pool, min(n_dev, len(pool)))}
    return [r for r in manifest if r["split"] != "dev" or r["id"] in keep]


def select_records(recs: list[dict], r1_ids: list[str], max_hours: float, n_dev: int, seed: int) -> tuple[list[dict], dict]:
    """Pure part of the prep (no audio): filter, R1 guard, speaker split, dev sample, training pool cut to `max_hours`."""
    recs, n_dropped = drop_r1_recordings([r for r in recs if eligible(r)], r1_ids)
    assert_no_r1_overlap(recs, r1_ids)
    manifest = pick_dev(build_manifest(recs, RATIOS, seed), n_dev, seed)
    train_all = [r for r in manifest if r["split"] == "train"]
    train_sel = select_hours(train_all, max_hours, seed)
    keep = {r["id"] for r in train_sel} | {r["id"] for r in manifest if r["split"] == "dev"}
    out = [r for r in manifest if r["id"] in keep]
    check_no_leakage(out)
    assert_no_r1_overlap(out, r1_ids)
    stats = {"n_eligible_after_r1_filter": len(recs), "n_dropped_r1_recordings": n_dropped,
             "n_train_pool": len(train_all), "train_pool_hours": round(total_hours(train_all), 2),
             "n_train_selected": len(train_sel), "train_selected_hours": round(total_hours(train_sel), 2),
             "n_dev": sum(r["split"] == "dev" for r in out), "dev_hours": round(total_hours([r for r in out if r["split"] == "dev"]), 3),
             "train_speakers": len({r["speaker"] for r in out if r["split"] == "train"}),
             "dev_speakers": len({r["speaker"] for r in out if r["split"] == "dev"})}
    return out, stats


def cut_audio(recs: list[dict], wav_index: dict[str, Path], out_dir: str | Path) -> None:
    """Cut every record's [start, end) from its recording to 16 kHz mono PCM16 WAV; sets r['audio'] and measured duration."""
    import soundfile as sf

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_rec: dict[str, list[dict]] = {}
    for r in recs:
        by_rec.setdefault(r["recording"], []).append(r)
    done = 0
    for rec, items in sorted(by_rec.items()):
        with sf.SoundFile(str(wav_index[rec])) as f:
            sr = f.samplerate
            for r in items:
                dst = out_dir / f"{r['id']}.wav"
                if not dst.exists():
                    f.seek(int(r["start"] * sr))
                    x = f.read(int((r["end"] - r["start"]) * sr), dtype="float32", always_2d=True).mean(axis=1)
                    if sr != 16000:
                        import librosa

                        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
                    sf.write(str(dst), x, 16000, subtype="PCM_16")
                r["audio"] = str(dst)
                done += 1
                if done % 2000 == 0:
                    print(f"  cut {done}/{len(recs)} utterances", flush=True)
    for r in recs:
        info = sf.info(r["audio"])
        r["duration_s"] = round(info.frames / info.samplerate, 3)


def prepare(raw_root: str | Path, out_dir: str | Path, r1_ids_path: str | Path, max_hours: float, n_dev: int = 300,
            seed: int = 20261206) -> Path:
    """Build `out_dir/manifest.jsonl` (+ prep_report.json) from an extracted SLR104 train archive."""
    out_dir = Path(out_dir)
    manifest_path = out_dir / "manifest.jsonl"
    r1 = json.loads(Path(r1_ids_path).read_text(encoding="utf-8"))
    r1_ids = r1["ids"]
    root = find_kaldi_root(raw_root)
    wav_index = {p.stem: p for p in root.rglob("*.wav")}
    recs = read_kaldi(root)
    for r in recs:
        r["duration_s"] = round(r["end"] - r["start"], 3)
        r["source"] = SOURCE
    missing = {r["recording"] for r in recs} - set(wav_index)
    recs = [r for r in recs if r["recording"] in wav_index]
    print(f"read {len(recs)} segments from {root}; {len(missing)} recordings without audio skipped")
    manifest, stats = select_records(recs, r1_ids, max_hours, n_dev, seed)
    print("selection:", json.dumps(stats))
    cut_audio(manifest, wav_index, out_dir / "16k")
    keep = ("id", "speaker", "audio", "text", "duration_s", "source", "split", "recording")
    write_jsonl(manifest_path, [{k: r[k] for k in keep} for r in manifest])
    (out_dir / "prep_report.json").write_text(json.dumps(
        {"dataset": "MUCS 2021 Hindi-English TRAIN (OpenSLR SLR104, CC BY-SA 4.0)", "seed": seed, "n_dev_requested": n_dev,
         "max_hours": max_hours, "r1_ids_checked": len(r1_ids), "r1_overlap": 0, **stats}, indent=1) + "\n")
    print(f"wrote {manifest_path}")
    return manifest_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="/content/mucs_train", help="download + extraction directory (local Colab disk)")
    ap.add_argument("--out", default="/content/r2_data")
    ap.add_argument("--r1-ids", default="/content/bolobench/data/manifests/mucs_r1_ids.json")
    ap.add_argument("--max-hours", type=float, required=True)
    ap.add_argument("--n-dev", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--raw", default=None, help="already-extracted archive root (skips download and extraction)")
    a = ap.parse_args(argv)
    raw = Path(a.raw) if a.raw else extract(download(URLS, a.work), Path(a.work) / "extracted")
    prepare(raw, a.out, a.r1_ids, a.max_hours, a.n_dev, a.seed)


if __name__ == "__main__":
    main()
