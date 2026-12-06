"""R4 on-the-fly augmentation: telephony (G.711 mu-law at 8 kHz, 20 ms frame drops) and additive noise at SNR 5-20 dB.

numpy only (no scipy, librosa or ffmpeg), so it runs inside DataLoader workers on Colab and is unit-tested in the plain venv.
Input and output are float32 mono at 16 kHz with the SAME length; nothing here changes the sample rate seen by Whisper.

How it relates to the benchmark's degradation (data/degrade.py, used for the R1 conditions and the held-out set):
  - same chain: resample to 8 kHz, G.711 mu-law companding, optional zeroing of whole 20 ms (160 sample at 8 kHz) frames,
    optional additive noise, back to 16 kHz for the model;
  - differences: the 8 kHz resampler is a 101-tap windowed-sinc, not ffmpeg's; mu-law uses the continuous companding law with
    8-bit quantisation, not the segmented G.711 table. Tests compare against ffmpeg when it is installed.
  - training draws the strength at random (loss 0 to 10 percent, SNR 5 to 20 dB) while the benchmark uses fixed points (5 percent
    loss, 10 dB white noise). The benchmark conditions are therefore INSIDE the training distribution on purpose (that is the
    question R4 asks) and results on them are "in-family", not "unseen degradation". docs/R4_PLAN.md says so.

Noise sources: DEMAND (CC BY 4.0, Zenodo 1227121, 16 kHz environment recordings) when downloaded, plus synthetic white, pink
and babble (sum of 3 to 6 other training utterances). Without DEMAND the mix falls back to the synthetic types.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SR = 16000
SR_TEL = 8000
FRAME_TEL = SR_TEL * 20 // 1000  # 160 samples = 20 ms at 8 kHz (data/degrade.py FRAME)
MU = 255.0
_TAPS = 101
_CUTOFF = 3700.0 / SR  # cycles per sample at 16 kHz; the 8 kHz Nyquist is 4 kHz, leave a transition band


@dataclass
class AugConfig:
    p: float = 0.5              # share of samples that are augmented at all
    p_tel: float = 0.6          # of those: telephony chain (mu-law at 8 kHz)
    p_loss: float = 0.5         # of the telephony ones: also drop frames
    loss_max: float = 0.10      # drop between 0 and this share of 20 ms frames
    p_noise: float = 0.6        # of the augmented ones: additive noise
    snr_lo: float = 5.0
    snr_hi: float = 20.0
    noise_mix: dict = field(default_factory=lambda: {"demand": 0.40, "babble": 0.20, "white": 0.20, "pink": 0.20})


# ---------------------------------------------------------------- codec -------------------------------------------------
def _lowpass(taps: int = _TAPS, cutoff: float = _CUTOFF) -> np.ndarray:
    n = np.arange(taps) - (taps - 1) / 2
    h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
    return (h / h.sum()).astype(np.float32)


_H = _lowpass()


def _same(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Centred FIR filtering with output length == len(x), also when x is shorter than the filter (np 'same' would not be)."""
    if len(x) == 0:
        return x.astype(np.float32)
    s = (len(h) - 1) // 2
    return np.convolve(x, h)[s:s + len(x)]


def to_8k(x: np.ndarray) -> np.ndarray:
    """16 kHz to 8 kHz: anti-alias low-pass then keep every second sample."""
    return _same(x, _H)[::2].astype(np.float32)


def to_16k(x8: np.ndarray, n: int) -> np.ndarray:
    """8 kHz to 16 kHz by zero stuffing and the same low-pass (gain 2); trimmed or zero padded to exactly n samples."""
    up = np.zeros(2 * len(x8), dtype=np.float32)
    up[::2] = x8
    y = _same(up, 2.0 * _H)
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y[:n].astype(np.float32)


def mulaw_8bit(x: np.ndarray) -> np.ndarray:
    """mu-law compress, quantise to 8 bits (sign + 7 magnitude bits), expand. x in [-1, 1]."""
    x = np.clip(x, -1.0, 1.0)
    y = np.sign(x) * np.log1p(MU * np.abs(x)) / np.log1p(MU)
    q = np.round(y * 127.0) / 127.0
    return (np.sign(q) * ((1.0 + MU) ** np.abs(q) - 1.0) / MU).astype(np.float32)


def drop_frames(x8: np.ndarray, loss: float, rng: np.random.Generator) -> np.ndarray:
    """Zero a `loss` share of whole 20 ms frames of an 8 kHz signal (same model as data/degrade.drop_frames)."""
    y = x8.copy()
    n_frames = len(y) // FRAME_TEL
    k = int(round(loss * n_frames))
    if k > 0 and n_frames > 0:
        for f in rng.choice(n_frames, size=min(k, n_frames), replace=False):
            y[f * FRAME_TEL:(f + 1) * FRAME_TEL] = 0.0
    return y


# ---------------------------------------------------------------- noise -------------------------------------------------
def white(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, 1.0, n).astype(np.float32)


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f noise by shaping white noise in the frequency domain."""
    spec = np.fft.rfft(rng.normal(0.0, 1.0, n))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    out = np.fft.irfft(spec / np.sqrt(f), n)
    return (out / (np.std(out) + 1e-12)).astype(np.float32)


def power(x: np.ndarray) -> float:
    return float(np.mean(np.square(x.astype(np.float64))))


def add_at_snr(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """x + g * noise with g chosen so that 10 log10(P(x) / P(g * noise)) == snr_db over the whole clip."""
    px, pn = power(x), power(noise)
    if px <= 0.0 or pn <= 0.0:
        return x.copy()
    g = np.sqrt(px / (pn * 10 ** (snr_db / 10.0)))
    return (x + g * noise).astype(np.float32)


def measured_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    return float(10 * np.log10(power(clean) / max(power(noisy - clean), 1e-20)))


def fit_length(noise: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Random crop (or tile) of a noise recording to exactly n samples."""
    if len(noise) >= n:
        s = int(rng.integers(0, len(noise) - n + 1))
        return noise[s:s + n]
    reps = int(np.ceil(n / max(1, len(noise))))
    return np.tile(noise, reps)[:n]


class NoiseBank:
    """DEMAND wav files (16 kHz, long recordings) and a pool of speech clips for babble. Audio is read lazily, one crop at a time."""

    def __init__(self, noise_files: list[str] | None = None, speech_files: list[str] | None = None):
        self.noise_files = sorted(noise_files or [])
        self.speech_files = sorted(speech_files or [])

    @classmethod
    def from_dirs(cls, demand_dir: str | Path | None, speech_files: list[str] | None = None) -> NoiseBank:
        files = sorted(str(p) for p in Path(demand_dir).rglob("*.wav")) if demand_dir and Path(demand_dir).exists() else []
        return cls(files, speech_files)

    def available(self) -> list[str]:
        out = []
        if self.noise_files:
            out.append("demand")
        if len(self.speech_files) >= 6:
            out.append("babble")
        return out + ["white", "pink"]

    def _crop(self, path: str, n: int, rng: np.random.Generator) -> np.ndarray:
        import soundfile as sf

        with sf.SoundFile(path) as f:
            total = f.frames
            if total <= n:
                x = f.read(dtype="float32", always_2d=True).mean(axis=1)
            else:
                f.seek(int(rng.integers(0, total - n + 1)))
                x = f.read(n, dtype="float32", always_2d=True).mean(axis=1)
            sr = f.samplerate
        if sr != SR:  # DEMAND 16k files are already 16 kHz; anything else is resampled crudely by linear interpolation
            m = int(round(len(x) * SR / sr))
            x = np.interp(np.linspace(0, len(x) - 1, m), np.arange(len(x)), x).astype(np.float32)
        return fit_length(x, n, rng)

    def draw(self, kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
        if kind == "white":
            return white(n, rng)
        if kind == "pink":
            return pink(n, rng)
        if kind == "demand":
            return self._crop(self.noise_files[int(rng.integers(len(self.noise_files)))], n, rng)
        if kind == "babble":
            k = int(rng.integers(3, 7))
            acc = np.zeros(n, dtype=np.float32)
            for i in rng.choice(len(self.speech_files), size=k, replace=False):
                c = self._crop(self.speech_files[int(i)], n, rng)
                acc += c / (np.sqrt(power(c)) + 1e-8)  # equal level talkers
            return acc
        raise KeyError(kind)


# ---------------------------------------------------------------- the augmenter ------------------------------------------
class Augmenter:
    """Callable (audio16k, utterance_index) -> audio16k, applied to about `cfg.p` of the samples.

    Randomness: one numpy Generator per OS process (DataLoader workers are separate processes), seeded from (seed, pid), so
    workers draw different streams. A run is statistically reproducible, not bit-reproducible. `apply` takes an explicit rng
    and is deterministic, which is what the tests use.
    """

    def __init__(self, bank: NoiseBank | None = None, cfg: AugConfig | None = None, seed: int = 0):
        self.bank = bank or NoiseBank()
        self.cfg = cfg or AugConfig()
        self.seed = seed
        self._rng: tuple[int, np.random.Generator] | None = None

    def _process_rng(self) -> np.random.Generator:
        pid = os.getpid()
        if self._rng is None or self._rng[0] != pid:
            self._rng = (pid, np.random.default_rng([self.seed, pid]))
        return self._rng[1]

    def _noise_kind(self, rng: np.random.Generator) -> str:
        avail = self.bank.available()
        w = np.array([self.cfg.noise_mix.get(k, 0.0) for k in avail], dtype=np.float64)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(avail)) / len(avail)
        return str(rng.choice(avail, p=w))

    def apply(self, x: np.ndarray, rng: np.random.Generator, force: bool = False) -> tuple[np.ndarray, dict]:
        """Returns (augmented audio, what was done). `force` skips the p draw (tests, the preview in the cell)."""
        c = self.cfg
        info: dict = {"augmented": False}
        n = len(x)
        if n == 0 or (not force and rng.random() >= c.p):
            return x, info
        tel = rng.random() < c.p_tel
        noisy = rng.random() < c.p_noise
        if not tel and not noisy:
            tel = True
        y = x.astype(np.float32, copy=True)
        kind = self._noise_kind(rng) if noisy else None
        snr = float(rng.uniform(c.snr_lo, c.snr_hi)) if noisy else None
        acoustic = kind in ("demand", "babble")
        if noisy and acoustic:  # room or street noise is picked up before the phone codec
            y = add_at_snr(y, self.bank.draw(kind, n, rng), snr)
        loss = 0.0
        if tel:
            x8 = mulaw_8bit(to_8k(y))
            if rng.random() < c.p_loss:
                loss = float(rng.uniform(0.0, c.loss_max))
                x8 = drop_frames(x8, loss, rng)
            y = to_16k(x8, n)
        if noisy and not acoustic:  # electrical noise after the codec, like data/degrade.add_noise
            y = add_at_snr(y, self.bank.draw(kind, n, rng), snr)
        peak = float(np.max(np.abs(y))) if n else 0.0
        if peak > 1.0:
            y = y / peak
        info.update({"augmented": True, "tel": tel, "loss": loss, "noise": kind, "snr_db": snr})
        return y.astype(np.float32), info

    def __call__(self, audio: np.ndarray, idx: int = 0) -> np.ndarray:
        return self.apply(audio, self._process_rng())[0]
