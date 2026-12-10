"""Input pack: what to render, exported by the Doshomik IELTS repo
(scripts/tts-pack/export.py). Script content never lives in this repository:
the pack arrives as a private Kaggle dataset or a local folder.

Pack format (version 1), bakeoff.json / full.json:

{
  "version": 1,
  "mode": "bakeoff" | "full",
  "pauses": {"turn": 0.45, "same": 0.25, "narrator": 1.2, "preview": 5.0,
             "afterSpelling": 0.35, "betweenSections": 3.0},
  "referenceText": "...",                 # what each designed voice says
  "personas": {"narrator": "British woman ...", ...},
  "items": [
    {"id": "test-01-s1", "kind": "section", "title": "...",
     "output": "listening-tests/test-01/section-1.mp3",   # optional
     "baseline": "kokoro/test-01-s1.mp3",                   # optional
     "lines": [{"speaker": "S", "persona": "gb-f", "text": "...",
                "phrases": [{"say": "...", "spelled": false}]}]},
    {"id": "dot", "kind": "lines", "title": "...",
     "lines": [{"id": "631632675a3dc4e6", "persona": "dot", "text": "...", "say": "...",
                "output": "speaking-audio/631632675a3dc4e6.mp3", "baseline": "kokoro/dot-....mp3"}]}
  ],
  "tracks": [{"id": "test-01-full", "output": "listening-tests/test-01/full.mp3",
              "intro": "...", "closing": "...", "sections": ["test-01-s1", ...]}]
}
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

NARRATOR = "narrator"


@dataclass
class Phrase:
    say: str
    spelled: bool = False


@dataclass
class Line:
    speaker: str
    persona: str
    text: str
    phrases: list[Phrase]
    id: str | None = None
    output: str | None = None
    baseline: str | None = None

    @property
    def say(self) -> str:
        return " ".join(p.say for p in self.phrases)


@dataclass
class Item:
    id: str
    kind: str  # "section" | "lines"
    title: str
    lines: list[Line]
    output: str | None = None
    baseline: str | None = None

    def speakers(self) -> list[str]:
        """Personas other than the narrator, in order of first appearance."""
        seen: list[str] = []
        for line in self.lines:
            if line.persona != NARRATOR and line.persona not in seen:
                seen.append(line.persona)
        return seen


@dataclass
class Track:
    id: str
    output: str
    intro: str
    closing: str
    sections: list[str]


@dataclass
class Pack:
    root: Path
    mode: str
    pauses: dict[str, float]
    reference_text: str
    personas: dict[str, str]
    items: list[Item]
    tracks: list[Track] = field(default_factory=list)

    def item(self, item_id: str) -> Item:
        for it in self.items:
            if it.id == item_id:
                return it
        raise KeyError(item_id)

    def characters(self) -> int:
        return sum(len(line.say) for it in self.items for line in it.lines)


DEFAULT_PAUSES = {"turn": 0.45, "same": 0.25, "narrator": 1.2, "preview": 5.0, "afterSpelling": 0.35, "betweenSections": 3.0}


class PackError(ValueError):
    pass


def _line(raw: dict, kind: str) -> Line:
    if kind == "lines":
        say = raw.get("say") or raw.get("text") or ""
        phrases = [Phrase(say=say)]
    else:
        phrases = [Phrase(say=p["say"], spelled=bool(p.get("spelled"))) for p in raw.get("phrases", [])]
        if not phrases:
            phrases = [Phrase(say=raw.get("text", ""))]
    return Line(
        speaker=raw.get("speaker", raw.get("persona", "")),
        persona=raw.get("persona", NARRATOR if raw.get("speaker") == "N" else ""),
        text=raw.get("text", ""),
        phrases=phrases,
        id=raw.get("id"),
        output=raw.get("output"),
        baseline=raw.get("baseline"),
    )


def load_pack(path: str | Path) -> Pack:
    """Loads a pack file, the pack inside a folder, or a pack zip (extracted next to it)."""
    path = Path(path)
    if path.suffix == ".zip":
        import zipfile

        target = path.with_suffix("")
        if not target.exists():
            with zipfile.ZipFile(path) as z:
                z.extractall(target)
        path = target
    if path.is_dir():
        found = sorted(p for p in path.rglob("*.json") if p.name in {"bakeoff.json", "full.json", "pack.json"})
        if not found:
            raise PackError(f"No bakeoff.json / full.json / pack.json under {path}")
        path = found[0]
    data = json.loads(path.read_text())
    if data.get("version") != 1:
        raise PackError(f"Unsupported pack version: {data.get('version')}")
    personas = data.get("personas") or {}
    items = []
    for raw in data.get("items", []):
        kind = raw.get("kind", "section")
        lines = [_line(l, kind) for l in raw.get("lines", [])]
        for line in lines:
            if not line.persona:
                raise PackError(f"{raw.get('id')}: line without a persona: {line.text[:40]!r}")
            if line.persona not in personas:
                raise PackError(f"{raw.get('id')}: persona {line.persona!r} is not defined in 'personas'")
        items.append(Item(id=raw["id"], kind=kind, title=raw.get("title", raw["id"]), lines=lines,
                          output=raw.get("output"), baseline=raw.get("baseline")))
    ids = [it.id for it in items]
    if len(set(ids)) != len(ids):
        raise PackError("Duplicate item ids")
    tracks = [Track(id=t["id"], output=t["output"], intro=t.get("intro", ""), closing=t.get("closing", ""),
                    sections=list(t.get("sections", []))) for t in data.get("tracks", [])]
    for t in tracks:
        missing = [s for s in t.sections if s not in ids]
        if missing:
            raise PackError(f"Track {t.id} refers to unknown items: {missing}")
    return Pack(root=path.parent, mode=data.get("mode", "bakeoff"), pauses={**DEFAULT_PAUSES, **data.get("pauses", {})},
                reference_text=data.get("referenceText", ""), personas=personas, items=items, tracks=tracks)
