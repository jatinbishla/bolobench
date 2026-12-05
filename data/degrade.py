"""Telephony degradation.

Conditions (all output 16-bit mono WAV at 8 kHz):
  tel_mulaw   G.711 mu-law round trip through ffmpeg (8 kHz, 64 kbit/s)
  tel_loss2/5/10   mu-law, then 2 / 5 / 10 percent of 20 ms frames dropped (zeroed), seeded
  tel_snr20/10     mu-law, then white noise added at SNR 20 / 10 dB, seeded

Packet loss is simulated by silencing whole 20 ms frames (160 samples at 8 kHz), which is what a receiver without
concealment would play. Real networks also reorder and conceal; this is a controlled stress test, not a network model.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from data.audio import read_wav, run_ffmpeg, write_wav

SR = 8000
FRAME_MS = 20
FRAME = SR * FRAME_MS // 1000  # 160 samples

CONDITIONS: dict[str, dict] = {
    "tel_mulaw": {},
    "tel_loss2": {"loss": 0.02},
    "tel_loss5": {"loss": 0.05},
    "tel_loss10": {"loss": 0.10},
    "tel_snr20": {"snr_db": 20.0},
    "tel_snr10": {"snr_db": 10.0},
}


def mulaw_roundtrip(src: str | Path, dst: str | Path) -> Path:
    """Resample to 8 kHz mono, encode G.711 mu-law, decode back to 16-bit PCM."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        enc = Path(td) / "enc.wav"
        run_ffmpeg(["-i", str(src), "-ac", "1", "-ar", str(SR), "-c:a", "pcm_mulaw", str(enc)])
        run_ffmpeg(["-i", str(enc), "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(dst)])
    return dst


def drop_frames(x: np.ndarray, loss: float, seed: int = 0) -> tuple[np.ndarray, int]:
    """Zero out a random `loss` fraction of whole 20 ms frames. Returns (audio, frames_dropped)."""
    y = x.copy()
    n_frames = len(y) // FRAME
    k = int(round(loss * n_frames))
    if k == 0 or n_frames == 0:
        return y, 0
    rng = np.random.default_rng(seed)
    for f in rng.choice(n_frames, size=min(k, n_frames), replace=False):
        y[f * FRAME:(f + 1) * FRAME] = 0.0
    return y, k


def add_noise(x: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """Add white Gaussian noise so that 10*log10(P_signal / P_noise) == snr_db (over the whole clip)."""
    p_sig = float(np.mean(x ** 2))
    if p_sig == 0.0:
        return x.copy()
    p_noise = p_sig / (10 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed)
    return x + rng.normal(0.0, np.sqrt(p_noise), size=x.shape).astype(np.float32)


def measured_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    noise = noisy - clean
    return float(10 * np.log10(np.mean(clean ** 2) / np.mean(noise ** 2)))


def degrade_file(src: str | Path, out_dir: str | Path, condition: str, seed: int = 0) -> Path:
    if condition not in CONDITIONS:
        raise KeyError(f"unknown condition {condition}; choose from {sorted(CONDITIONS)}")
    spec = CONDITIONS[condition]
    out = Path(out_dir) / condition / f"{Path(src).stem}.wav"
    with tempfile.TemporaryDirectory() as td:
        base = mulaw_roundtrip(src, Path(td) / "base.wav")
        x, sr = read_wav(base)
    if "loss" in spec:
        x, _ = drop_frames(x, spec["loss"], seed)
    if "snr_db" in spec:
        x = add_noise(x, spec["snr_db"], seed)
    write_wav(out, x, sr)
    return out


def degrade_all(src: str | Path, out_dir: str | Path, seed: int = 0) -> dict[str, Path]:
    return {c: degrade_file(src, out_dir, c, seed) for c in CONDITIONS}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_dir", help="directory of 16 kHz or 8 kHz WAVs (output of data.normalise)")
    ap.add_argument("output_dir")
    ap.add_argument("--conditions", nargs="*", default=sorted(CONDITIONS))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = sorted(Path(a.input_dir).rglob("*.wav"))
    for f in files:
        for c in a.conditions:
            degrade_file(f, a.output_dir, c, a.seed)
    print(f"degraded {len(files)} files x {len(a.conditions)} conditions -> {a.output_dir}")


if __name__ == "__main__":
    main()
