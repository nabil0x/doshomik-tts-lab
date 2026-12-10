"""Whisper check: transcribe audio and compare it with what should be said.

WER uses Whisper's English text normaliser on both sides (numbers, spellings,
punctuation), so "ten thirty" and "10:30" match. "answers" lists numbers and
spelled words from the written script that the transcript does not contain:
those are the mistakes that would change a listening answer.
"""
from __future__ import annotations

import re

import numpy as np

from . import audio


def word_errors(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


class Normalizer:
    def __init__(self):
        try:
            from whisper.normalizers import EnglishTextNormalizer

            self._norm = EnglishTextNormalizer()
        except Exception:  # whisper not installed: simple fallback (tests, quick checks)
            self._norm = None

    def __call__(self, text: str) -> str:
        if self._norm:
            return self._norm(text)
        text = text.lower().replace("-", " ")
        text = re.sub(r"[^a-z0-9' ]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()


def wer(ref: str, hyp: str, norm: Normalizer | None = None) -> float:
    norm = norm or Normalizer()
    r, h = norm(ref).split(), norm(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    return word_errors(r, h) / len(r)


SPELLED_WORD = re.compile(r"\b(?:[A-Za-z]-){2,}[A-Za-z]\b")
NUMBER = re.compile(r"\d+(?:[.:/]\d+)*")


def answer_tokens(written: str) -> list[str]:
    """Numbers and spelled words in the written script (what answers depend on)."""
    tokens = [m.group(0).replace("-", "") for m in SPELLED_WORD.finditer(written)]
    tokens += [m.group(0) for m in NUMBER.finditer(written)]
    return tokens


def missing_answers(written: str, transcript: str) -> list[str]:
    """Answer tokens not found in the transcript (letters/digits compared without separators)."""
    flat = re.sub(r"[^a-z0-9]", "", transcript.lower())
    digits_only = re.sub(r"\D", "", transcript)
    missing = []
    for token in answer_tokens(written):
        key = re.sub(r"[^a-z0-9]", "", token.lower())
        if token[0].isdigit():
            if re.sub(r"\D", "", token) not in digits_only:
                missing.append(token)
        elif key not in flat:
            missing.append(token)
    return missing


class Scorer:
    def __init__(self, model: str = "medium.en"):
        import whisper

        self.model = whisper.load_model(model)
        self.norm = Normalizer()

    def transcribe(self, clip: np.ndarray) -> str:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(audio.SR, 16_000)
        x = resample_poly(clip, 16_000 // g, audio.SR // g).astype(np.float32)
        result = self.model.transcribe(x, language="en", fp16=False, condition_on_previous_text=False)
        return result["text"].strip()

    def check(self, clip: np.ndarray, said: str, written: str | None = None) -> dict:
        hyp = self.transcribe(clip)
        out = {"transcript": hyp, "wer": round(wer(said, hyp, self.norm), 4)}
        if written is not None:
            out["missing"] = missing_answers(written, hyp)
        return out
