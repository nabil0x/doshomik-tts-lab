"""Designed voices: Qwen3-TTS VoiceDesign turns each persona description into
a short reference clip. Every engine clones from these clips, so a persona
sounds the same whichever model renders it.

OUT/voices/<persona>.wav + <persona>.txt      the clip in use
OUT/voices/candidates/<persona>-<k>.wav       extra takes (--candidates N)
Pick another take with `tts-lab voices-pick OUT PERSONA K`, or drop in your
own clip (with its transcript in <persona>.txt).
"""
from __future__ import annotations

import gc
import shutil
from pathlib import Path

from . import audio
from .pack import Pack

DESIGN_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"


def voices_dir(out: Path) -> Path:
    return Path(out) / "voices"


def design(pack: Pack, out: Path, candidates: int = 1, seed: int = 1234, force: bool = False, dtype: str | None = None) -> None:
    import torch
    from qwen_tts import Qwen3TTSModel

    from .engines.qwen import torch_dtype

    vdir = voices_dir(out)
    (vdir / "candidates").mkdir(parents=True, exist_ok=True)
    todo = [p for p in pack.personas if force or not (vdir / f"{p}.wav").exists()]
    if not todo:
        print("All personas already have a voice; use --force to redesign.")
        return
    model = Qwen3TTSModel.from_pretrained(
        DESIGN_MODEL,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
        dtype=torch_dtype(dtype),
        attn_implementation="sdpa",
    )
    text = pack.reference_text
    for persona in todo:
        for k in range(max(candidates, 1)):
            torch.manual_seed(seed + k)
            wavs, sr = model.generate_voice_design(text=text, language="English", instruct=pack.personas[persona])
            clip = audio.trim(audio.to_mono_float(wavs[0], sr))
            audio.write_wav(clip, vdir / "candidates" / f"{persona}-{k}.wav")
        shutil.copy(vdir / "candidates" / f"{persona}-0.wav", vdir / f"{persona}.wav")
        (vdir / f"{persona}.txt").write_text(text)
        print(f"voice {persona}: {candidates} take(s)", flush=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pick(out: Path, persona: str, k: int) -> None:
    vdir = voices_dir(out)
    src = vdir / "candidates" / f"{persona}-{k}.wav"
    if not src.exists():
        raise SystemExit(f"No take {src}")
    shutil.copy(src, vdir / f"{persona}.wav")
    print(f"{persona}: now using take {k}")


def load_refs(out: Path, personas) -> dict[str, tuple[Path, str]]:
    vdir = voices_dir(out)
    refs, missing = {}, []
    for persona in personas:
        wav, txt = vdir / f"{persona}.wav", vdir / f"{persona}.txt"
        if wav.exists() and txt.exists():
            refs[persona] = (wav, txt.read_text().strip())
        else:
            missing.append(persona)
    if missing:
        raise SystemExit(f"Missing voices for {', '.join(missing)}. Run `tts-lab voices` first.")
    return refs
