from __future__ import annotations

from .base import Engine
from .qwen import QwenEngine
from .worker import Dia2Engine, MossEngine

ENGINES: dict[str, type[Engine]] = {"qwen": QwenEngine, "dia2": Dia2Engine, "moss": MossEngine}


def get_engine(name: str) -> type[Engine]:
    if name not in ENGINES:
        raise SystemExit(f"Unknown engine {name!r}. Choose from: {', '.join(ENGINES)}")
    return ENGINES[name]
