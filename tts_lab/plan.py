"""Turns a pack item into render units and pauses.

Line engines (Qwen3-TTS) render one phrase at a time and we add the pauses,
exactly like the production renderer. Dialogue engines (Dia2, MOSS-TTSD)
render runs of consecutive turns between at most two speakers in one pass,
so turn-taking and pacing come from the model; narrator lines are always
rendered on their own.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .pack import NARRATOR, Item

PREVIEW = re.compile(r"time to look at", re.I)


@dataclass
class Unit:
    id: str
    turns: list[tuple[str, str]]  # (persona, text to say)
    slow: bool = False

    @property
    def personas(self) -> list[str]:
        out: list[str] = []
        for persona, _ in self.turns:
            if persona not in out:
                out.append(persona)
        return out

    @property
    def text(self) -> str:
        return " ".join(t for _, t in self.turns)


@dataclass
class Pause:
    seconds: float


@dataclass
class Plan:
    item_id: str
    segments: list[Unit | Pause] = field(default_factory=list)

    @property
    def units(self) -> list[Unit]:
        return [s for s in self.segments if isinstance(s, Unit)]


def _gap(prev_persona: str | None, prev_text: str, persona: str, pauses: dict[str, float]) -> float | None:
    if prev_persona is None:
        return None
    if prev_persona == NARRATOR:
        return pauses["preview"] if PREVIEW.search(prev_text) else pauses["narrator"]
    return pauses["same"] if prev_persona == persona else pauses["turn"]


def plan_lines(item: Item, pauses: dict[str, float]) -> Plan:
    """One unit per phrase (section) or per line (Dot lines)."""
    plan = Plan(item.id)
    if item.kind == "lines":
        for i, line in enumerate(item.lines):
            plan.segments.append(Unit(f"{item.id}/{line.id or f'{i:03d}'}", [(line.persona, line.say)]))
        return plan
    prev, prev_text, n = None, "", 0
    for line in item.lines:
        gap = _gap(prev, prev_text, line.persona, pauses)
        if gap is not None:
            plan.segments.append(Pause(gap))
        for j, phrase in enumerate(line.phrases):
            if j:
                plan.segments.append(Pause(pauses["afterSpelling"]))
            plan.segments.append(Unit(f"{item.id}/{n:04d}", [(line.persona, phrase.say)], slow=phrase.spelled))
            n += 1
        prev, prev_text = line.persona, line.text
    return plan


def plan_dialogue(item: Item, pauses: dict[str, float], max_chars: int = 1200, max_speakers: int = 2) -> Plan:
    """Narrator lines alone; other turns grouped into chunks of <= max_speakers
    personas and <= max_chars characters."""
    if item.kind == "lines":
        return plan_lines(item, pauses)
    plan = Plan(item.id)
    n = 0
    chunk: list[tuple[str, str]] = []
    prev, prev_text = None, ""  # last line before the open chunk / last emitted

    def flush():
        nonlocal chunk, n
        if chunk:
            plan.segments.append(Unit(f"{item.id}/{n:04d}", chunk))
            n += 1
            chunk = []

    for line in item.lines:
        say = line.say
        if line.persona == NARRATOR:
            flush()
            gap = _gap(prev, prev_text, line.persona, pauses)
            if gap is not None:
                plan.segments.append(Pause(gap))
            plan.segments.append(Unit(f"{item.id}/{n:04d}", [(line.persona, say)]))
            n += 1
            prev, prev_text = line.persona, line.text
            continue
        personas = {p for p, _ in chunk} | {line.persona}
        size = sum(len(t) for _, t in chunk) + len(say)
        if chunk and (len(personas) > max_speakers or size > max_chars):
            flush()
        if not chunk:
            gap = _gap(prev, prev_text, line.persona, pauses)
            if gap is not None:
                plan.segments.append(Pause(gap))
        chunk.append((line.persona, say))
        prev, prev_text = line.persona, line.text
    flush()
    return plan
