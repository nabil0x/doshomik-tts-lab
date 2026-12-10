"""Shared by worker modules. Only the standard library: workers run in
engine-specific environments that do not have tts_lab's dependencies."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def load_jobs() -> tuple[dict, list[dict]]:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m tts_lab.workers.<engine>_worker jobs.json")
    spec = json.loads(Path(sys.argv[1]).read_text())
    return spec.get("options", {}), spec["jobs"]


def speaker_order(job: dict) -> list[str]:
    order: list[str] = []
    for persona, _ in job["turns"]:
        if persona not in order:
            order.append(persona)
    return order


class Progress:
    def __init__(self, name: str, total: int):
        self.name, self.total, self.done, self.start = name, total, 0, time.time()

    def step(self, job_id: str, ok: bool, note: str = "") -> None:
        self.done += 1
        rate = (time.time() - self.start) / self.done
        left = rate * (self.total - self.done)
        print(f"[{self.name}] {self.done}/{self.total} {'ok  ' if ok else 'FAIL'} {job_id} {note} (~{left / 60:.0f} min left)", flush=True)
