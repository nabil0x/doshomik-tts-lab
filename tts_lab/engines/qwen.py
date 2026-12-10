"""Qwen3-TTS (Apache-2.0): clones each persona from its designed reference
and renders one phrase at a time. https://github.com/QwenLM/Qwen3-TTS"""
from __future__ import annotations

import gc

import numpy as np

from .. import audio
from ..plan import Unit
from .base import Engine

BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def torch_dtype(name: str | None = None):
    import torch

    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16" or (name in (None, "auto") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        return torch.bfloat16
    return torch.float16 if torch.cuda.is_available() else torch.float32


class QwenEngine(Engine):
    name = "qwen"

    def _load(self):
        import torch
        from qwen_tts import Qwen3TTSModel

        self.torch = torch
        self.model = Qwen3TTSModel.from_pretrained(
            self.options.get("model", BASE_MODEL),
            device_map=self.options.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"),
            dtype=torch_dtype(self.options.get("dtype")),
            attn_implementation=self.options.get("attn", "sdpa"),
        )
        self.prompts = {}

    def _prompt(self, persona: str):
        if persona not in self.prompts:
            wav, text = self.refs[persona]
            self.prompts[persona] = self.model.create_voice_clone_prompt(ref_audio=str(wav), ref_text=text)
        return self.prompts[persona]

    def render(self, units: list[Unit], seeds: dict[str, int]) -> dict[str, np.ndarray]:
        if not hasattr(self, "model"):
            self._load()
        out: dict[str, np.ndarray] = {}
        for i, unit in enumerate(units):
            persona, text = unit.turns[0]
            if len(unit.turns) > 1:
                raise ValueError("Qwen renders one speaker per unit")
            try:
                self.torch.manual_seed(seeds.get(unit.id, 0))
                wavs, sr = self.model.generate_voice_clone(
                    text=text, language="English", voice_clone_prompt=self._prompt(persona)
                )
                out[unit.id] = audio.trim(audio.to_mono_float(wavs[0], sr))
            except Exception as exc:  # keep going; the unit is reported as missing
                print(f"[qwen] {unit.id} failed: {exc}", flush=True)
            if (i + 1) % 25 == 0:
                print(f"[qwen] {i + 1}/{len(units)} units", flush=True)
        return out

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
            gc.collect()
            self.torch.cuda.empty_cache()
