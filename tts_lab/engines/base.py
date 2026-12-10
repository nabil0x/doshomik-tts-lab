"""Engine interface. An engine turns units into audio at audio.SR.

refs: persona -> (reference wav path, reference transcript), made by
`tts-lab voices` so every engine clones the same designed voice.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..plan import Unit


class Engine:
    name = "base"
    #: renders multi-turn units (dialogue chunks) in one pass
    dialogue = False
    max_chars = 1200
    max_speakers = 2

    def __init__(self, refs: dict[str, tuple[Path, str]], workdir: Path, options: dict | None = None):
        self.refs = refs
        self.workdir = Path(workdir)
        self.options = options or {}

    def render(self, units: list[Unit], seeds: dict[str, int]) -> dict[str, np.ndarray]:
        """Returns audio per unit id (mono float32 at SR, edges trimmed).
        A unit that failed is simply missing from the result."""
        raise NotImplementedError

    def close(self) -> None:
        pass
