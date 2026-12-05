"""Audio normaliser: any input -> mono 16-bit PCM WAV at 16 kHz (model input) and 8 kHz (telephony band)."""

from __future__ import annotations

import argparse
from pathlib import Path

from data.audio import run_ffmpeg

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".webm", ".m4a", ".opus"}


def convert(src: str | Path, dst: str | Path, sample_rate: int) -> Path:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(["-i", str(src), "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(dst)])
    return dst


def normalise_file(src: str | Path, out_dir: str | Path, stem: str | None = None) -> dict[str, Path]:
    """Write <out_dir>/16k/<stem>.wav and <out_dir>/8k/<stem>.wav."""
    src, out_dir = Path(src), Path(out_dir)
    stem = stem or src.stem
    return {
        "16k": convert(src, out_dir / "16k" / f"{stem}.wav", 16000),
        "8k": convert(src, out_dir / "8k" / f"{stem}.wav", 8000),
    }


def normalise_dir(in_dir: str | Path, out_dir: str | Path) -> list[dict[str, Path]]:
    files = sorted(p for p in Path(in_dir).rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    return [normalise_file(p, out_dir) for p in files]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input_dir")
    ap.add_argument("output_dir")
    a = ap.parse_args()
    res = normalise_dir(a.input_dir, a.output_dir)
    print(f"normalised {len(res)} files -> {a.output_dir}/{{16k,8k}}")


if __name__ == "__main__":
    main()
