"""Audio helpers: one sample rate everywhere, silence, joining, mp3 output."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 24_000


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(round(SR * max(seconds, 0.0))), dtype=np.float32)


def to_mono_float(wav, sr: int) -> np.ndarray:
    """Any array-like (torch tensor, list, numpy) at any rate -> mono float32 at SR."""
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().float().numpy()
    audio = np.asarray(wav, dtype=np.float32)
    audio = np.squeeze(audio)
    if audio.ndim == 2:  # (channels, samples) or (samples, channels)
        audio = audio.mean(axis=0 if audio.shape[0] < audio.shape[1] else 1)
    if sr != SR and audio.size:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(sr), SR)
        audio = resample_poly(audio, SR // g, int(sr) // g).astype(np.float32)
    return audio


def trim(audio: np.ndarray, threshold: float = 0.01, pad: float = 0.04) -> np.ndarray:
    """Cuts leading/trailing near-silence so our own pause rules decide the gaps."""
    if audio.size == 0:
        return audio
    loud = np.flatnonzero(np.abs(audio) > threshold * max(float(np.abs(audio).max()), 1e-6))
    if loud.size == 0:
        return audio[:0]
    p = int(SR * pad)
    return audio[max(loud[0] - p, 0): min(loud[-1] + p, audio.size)]


def concat(parts: list[np.ndarray]) -> np.ndarray:
    parts = [p for p in parts if p is not None and p.size]
    return np.concatenate(parts).astype(np.float32) if parts else silence(0)


def read(path: str | Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return to_mono_float(audio, sr)


def write_wav(audio: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, SR)
    return path


def write_mp3(audio: np.ndarray, path: str | Path, bitrate: str = "64k") -> Path:
    """Loudness-normalised mono mp3, the same settings as the production renderer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required to write mp3 files")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"
        sf.write(str(wav), audio, SR)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-af", "loudnorm=I=-18:TP=-1.5:LRA=11",
             "-ar", str(SR), "-ac", "1", "-b:a", bitrate, str(path)],
            check=True,
        )
    return path


def duration(audio: np.ndarray) -> float:
    return audio.size / SR
