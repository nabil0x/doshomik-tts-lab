"""Engines that need their own Python environment (pinned torch etc.) run a
worker module in that environment: one process per batch, model loaded once.
Environments are created by scripts/setup.sh under $TTS_LAB_HOME/envs/<name>."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from .. import audio
from ..plan import Unit
from .base import Engine

HOME = Path(os.environ.get("TTS_LAB_HOME", Path.home() / ".cache" / "tts-lab"))
REPO = Path(__file__).resolve().parents[2]


def env_python(name: str) -> Path:
    for candidate in (HOME / "envs" / name / ".venv" / "bin" / "python", HOME / "envs" / name / "bin" / "python"):
        if candidate.exists():
            return candidate
    raise RuntimeError(f"Environment for {name!r} is missing. Run: bash scripts/setup.sh {name}")


class WorkerEngine(Engine):
    env = ""
    module = ""

    def render(self, units: list[Unit], seeds: dict[str, int]) -> dict[str, np.ndarray]:
        batch_dir = self.workdir / f"{self.name}-batch"
        batch_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        for unit in units:
            jobs.append({
                "id": unit.id,
                "turns": [list(t) for t in unit.turns],
                "refs": {p: [str(self.refs[p][0]), self.refs[p][1]] for p in unit.personas},
                "seed": seeds.get(unit.id, 0),
                "out": str(batch_dir / (unit.id.replace("/", "__") + ".wav")),
            })
        spec = batch_dir / "jobs.json"
        spec.write_text(json.dumps({"options": self.options, "jobs": jobs}, indent=1))
        cmd = [str(env_python(self.env)), "-m", self.module, str(spec)]
        env = {**os.environ, "PYTHONPATH": str(REPO)}
        print(f"[{self.name}] {len(jobs)} units -> {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, env=env)
        if proc.returncode != 0:
            print(f"[{self.name}] worker exited with {proc.returncode}; keeping the units it finished", file=sys.stderr)
        out: dict[str, np.ndarray] = {}
        for job in jobs:
            path = Path(job["out"])
            if path.exists() and path.stat().st_size > 0:
                out[job["id"]] = audio.trim(audio.read(path))
        return out


class Dia2Engine(WorkerEngine):
    """Dia2 (Apache-2.0, Nari Labs): two-speaker dialogue in one pass, each
    speaker conditioned on its designed reference (prefix). English output
    is limited to about 2 minutes per pass. https://github.com/nari-labs/dia2"""

    name = "dia2"
    env = "dia2"
    module = "tts_lab.workers.dia2_worker"
    dialogue = True
    max_chars = 1100
    max_speakers = 2


class MossEngine(WorkerEngine):
    """MOSS-TTSD v1.0 (Apache-2.0, OpenMOSS): multi-speaker dialogue with
    voice cloning. EXPERIMENTAL on Kaggle: the 8B model needs both T4s
    (device_map=auto) in float16. https://github.com/OpenMOSS/MOSS-TTSD"""

    name = "moss"
    env = "moss"
    module = "tts_lab.workers.moss_worker"
    dialogue = True
    max_chars = 1500
    max_speakers = 2
