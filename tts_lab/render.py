"""Render a pack with one engine, check units with Whisper, retry the bad ones,
then assemble items with the pause rules and write the files.

OUT/<engine>/manifest.json   key -> file (relative to OUT/<engine>)
OUT/<engine>/units.json      per-unit seed, transcript, WER, attempts
Keys: item id for sections, "<item>/<line id>" for single lines (Dot),
track id for full exam tracks. In "full" packs files go to their site path
(item.output), ready for `tts-lab package`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import audio
from .engines import get_engine
from .pack import NARRATOR, Item, Pack
from .plan import Pause, Plan, Unit, plan_dialogue, plan_lines
from .voices import load_refs


def make_plans(pack: Pack, items: list[Item], dialogue: bool, max_chars: int, max_speakers: int) -> list[Plan]:
    if dialogue:
        return [plan_dialogue(it, pack.pauses, max_chars, max_speakers) for it in items]
    return [plan_lines(it, pack.pauses) for it in items]


def track_units(pack: Pack, item_ids: set[str]) -> list[Unit]:
    units = []
    for track in pack.tracks:
        if not set(track.sections) <= item_ids:
            continue
        if track.intro:
            units.append(Unit(f"{track.id}/intro", [(NARRATOR, track.intro)]))
        if track.closing:
            units.append(Unit(f"{track.id}/closing", [(NARRATOR, track.closing)]))
    return units


def assemble(plan: Plan, clips: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    parts, missing = [], []
    for seg in plan.segments:
        if isinstance(seg, Pause):
            parts.append(audio.silence(seg.seconds))
        elif seg.id in clips:
            parts.append(clips[seg.id])
        else:
            missing.append(seg.id)
            parts.append(audio.silence(1.0))
    return audio.concat(parts), missing


def render(pack: Pack, engine_name: str, out: Path, *, item_ids: list[str] | None = None, retries: int = 0,
           threshold: float = 0.15, seed: int = 1, whisper_model: str = "medium.en", options: dict | None = None,
           fmt: str = "mp3") -> Path:
    out = Path(out)
    edir = out / engine_name
    edir.mkdir(parents=True, exist_ok=True)
    items = [pack.item(i) for i in item_ids] if item_ids else list(pack.items)
    cls = get_engine(engine_name)
    personas = sorted({line.persona for it in items for line in it.lines} | ({NARRATOR} if pack.tracks else set()))
    refs = load_refs(out, [p for p in personas if p in pack.personas])
    engine = cls(refs, out / "work", options or {})
    plans = make_plans(pack, items, cls.dialogue, cls.max_chars, cls.max_speakers)
    units = [u for p in plans for u in p.units] + track_units(pack, {it.id for it in items})
    written_by_unit = {}  # unit id -> written text, for the answer check
    for it, plan in zip(items, plans):
        if it.kind == "lines":
            for line, unit in zip(it.lines, plan.units):
                written_by_unit[unit.id] = line.text

    started = time.time()
    seeds = {u.id: seed for u in units}
    clips = engine.render(units, seeds)
    report = {u.id: {"seed": seed, "attempts": 1, "text": u.text} for u in units}

    scorer = None
    if retries > 0:
        # Whisper medium runs next to the engine; on Kaggle T4 x2 it fits.
        from .score import Scorer

        scorer = Scorer(whisper_model)
        best: dict[str, float] = {}

        def keep(u: Unit, clip: np.ndarray) -> None:
            result = scorer.check(clip, u.text, written_by_unit.get(u.id))
            if u.id not in best or result["wer"] < best[u.id]:
                best[u.id] = result["wer"]
                clips[u.id] = clip
                report[u.id].update(result)
                report[u.id]["kept_seed"] = seeds[u.id]

        for u in units:
            if u.id in clips:
                keep(u, clips.pop(u.id))
        for attempt in range(1, retries + 1):
            bad = [u for u in units if best.get(u.id, 1.0) > threshold]
            print(f"[{engine_name}] check {attempt}: {len(bad)} of {len(units)} units missing or above WER {threshold}", flush=True)
            if not bad:
                break
            for u in bad:
                seeds[u.id] = seed + 1000 * attempt
                report[u.id]["attempts"] += 1
            fresh = engine.render(bad, seeds)
            for u in bad:
                if u.id in fresh:
                    keep(u, fresh[u.id])
    engine.close()

    manifest: dict[str, str] = {}
    problems: dict[str, list[str]] = {}

    def save(key: str, clip: np.ndarray, site_path: str | None) -> None:
        rel = site_path if (pack.mode == "full" and site_path) else f"{key}.{fmt}"
        rel = str(Path(rel).with_suffix(f".{fmt}"))
        target = edir / rel
        (audio.write_mp3 if fmt == "mp3" else audio.write_wav)(clip, target)
        manifest[key] = rel

    item_audio: dict[str, np.ndarray] = {}
    for it, plan in zip(items, plans):
        if it.kind == "lines":
            for line, unit in zip(it.lines, plan.units):
                key = f"{it.id}/{line.id}"
                if unit.id not in clips:
                    problems[key] = [unit.id]
                    continue
                save(key, audio.concat([audio.silence(0.15), clips[unit.id], audio.silence(0.2)]), line.output)
            continue
        joined, missing = assemble(plan, clips)
        if missing:
            problems[it.id] = missing
        item_audio[it.id] = joined
        save(it.id, joined, it.output)

    for track in pack.tracks:
        if not all(s in item_audio for s in track.sections):
            continue
        gap = audio.silence(pack.pauses["betweenSections"])
        seq = [clips.get(f"{track.id}/intro"), gap]
        for sid in track.sections:
            seq += [item_audio[sid], gap]
        seq.append(clips.get(f"{track.id}/closing"))
        save(track.id, audio.concat([s for s in seq if s is not None]), track.output)

    (edir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (edir / "units.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    summary = {
        "engine": engine_name,
        "items": len(items),
        "units": len(units),
        "rendered": sum(1 for u in units if u.id in clips),
        "missing": problems,
        "minutes": round((time.time() - started) / 60, 1),
        "checked": scorer is not None,
        "threshold": threshold,
        "above_threshold": sorted(k for k, v in report.items() if v.get("wer", 0) > threshold) if scorer else None,
    }
    (edir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[{engine_name}] done: {summary['rendered']}/{summary['units']} units, {len(manifest)} files in {summary['minutes']} min"
          + (f", problems: {list(problems)}" if problems else ""), flush=True)
    return edir
