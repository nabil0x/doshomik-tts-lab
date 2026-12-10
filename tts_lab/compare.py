"""Score finished files of every engine (and the current audio as baseline),
then build a blind listening page.

OUT/scores.json            engine -> key -> {wer, missing, transcript}
OUT/compare.html           per item: players labelled A, B, C... in random
                           order; "Reveal" shows which model is which and the
                           Whisper numbers. Open it next to the engine folders.
"""
from __future__ import annotations

import html
import json
import random
import shutil
from pathlib import Path

from . import audio
from .pack import Pack

BASELINE = "current"


def expected(pack: Pack) -> dict[str, tuple[str, str]]:
    """key -> (text that should be heard, written text)."""
    out = {}
    for it in pack.items:
        if it.kind == "lines":
            for line in it.lines:
                out[f"{it.id}/{line.id}"] = (line.say, line.text)
        else:
            out[it.id] = (" ".join(l.say for l in it.lines), " ".join(l.text for l in it.lines))
    return out


def baseline_manifest(pack: Pack, out: Path) -> None:
    """Copies the pack's baseline files (current site audio) into OUT/current."""
    bdir = out / BASELINE
    manifest = {}
    for it in pack.items:
        entries = [(f"{it.id}/{l.id}", l.baseline) for l in it.lines] if it.kind == "lines" else [(it.id, it.baseline)]
        for key, rel in entries:
            if not rel or not (pack.root / rel).exists():
                continue
            target = bdir / Path(rel).name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(pack.root / rel, target)
            manifest[key] = target.name
    if manifest:
        (bdir / "manifest.json").write_text(json.dumps(manifest, indent=1))


def engines_in(out: Path) -> list[str]:
    return sorted(p.parent.name for p in out.glob("*/manifest.json"))


def score_all(pack: Pack, out: Path, whisper_model: str = "medium.en", engines: list[str] | None = None) -> dict:
    from .score import Scorer

    baseline_manifest(pack, out)
    want = expected(pack)
    scorer = Scorer(whisper_model)
    path = out / "scores.json"
    scores = json.loads(path.read_text()) if path.exists() else {}
    for engine in engines or engines_in(out):
        manifest = json.loads((out / engine / "manifest.json").read_text())
        scores[engine] = {}
        for key, rel in manifest.items():
            if key not in want:
                continue
            said, written = want[key]
            result = scorer.check(audio.read(out / engine / rel), said, written)
            result["seconds"] = round(audio.duration(audio.read(out / engine / rel)), 1)
            scores[engine][key] = result
        vals = [v["wer"] for v in scores[engine].values()]
        print(f"[score] {engine}: mean WER {sum(vals) / max(len(vals), 1):.3f} over {len(vals)} files", flush=True)
    path.write_text(json.dumps(scores, indent=1, ensure_ascii=False))
    return scores


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TTS comparison</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#111}
h1{font-size:1.4rem}h2{font-size:1.1rem;margin-top:2rem}
.row{display:grid;grid-template-columns:3rem 1fr auto;gap:.5rem 1rem;align-items:center;padding:.4rem 0;border-top:1px solid #ddd}
.label{font-weight:700;font-size:1.2rem}.who{display:none;font-size:.85rem;color:#444}
body.revealed .who{display:inline}audio{width:100%}
textarea{width:100%;min-height:3rem}button{font:inherit;padding:.4rem .9rem}
table{border-collapse:collapse;margin-top:1rem;display:none}body.revealed table{display:table}
td,th{border:1px solid #ccc;padding:.25rem .6rem;text-align:right}th:first-child,td:first-child{text-align:left}
details{margin:.3rem 0 0 4rem;font-size:.85rem;color:#444}
</style></head><body>
<h1>TTS comparison</h1>
<p>Each item has the same script rendered by different models, in random order. Listen, note your favourite per item,
then press <b>Reveal</b> to see which model is which and the Whisper check (WER: share of words heard wrong; lower is better.
"missing": numbers or spelled words from the script that were not heard).</p>
<p><button onclick="document.body.classList.toggle('revealed')">Reveal / hide models</button></p>
__TABLE__
__ITEMS__
</body></html>"""


def build_page(pack: Pack, out: Path, seed: int = 7) -> Path:
    scores_path = out / "scores.json"
    scores = json.loads(scores_path.read_text()) if scores_path.exists() else {}
    if not (out / BASELINE / "manifest.json").exists():
        baseline_manifest(pack, out)
    engines = engines_in(out)
    manifests = {e: json.loads((out / e / "manifest.json").read_text()) for e in engines}
    rng = random.Random(seed)
    titles = {}
    for it in pack.items:
        if it.kind == "lines":
            for line in it.lines:
                titles[f"{it.id}/{line.id}"] = f"{it.title}: {line.text[:80]}"
        else:
            titles[it.id] = it.title
    blocks = []
    for key, title in titles.items():
        entries = [(e, manifests[e][key]) for e in engines if key in manifests[e]]
        if not entries:
            continue
        rng.shuffle(entries)
        rows = []
        for n, (engine, rel) in enumerate(entries):
            s = scores.get(engine, {}).get(key)
            info = f"{engine}" + (f" · WER {s['wer']:.2f}" + (f" · missing {', '.join(s['missing'])}" if s.get("missing") else "") if s else "")
            rows.append(
                f'<div class="row"><span class="label">{chr(65 + n)}</span>'
                f'<audio controls preload="none" src="{html.escape(engine + "/" + rel)}"></audio>'
                f'<span class="who">{html.escape(info)}</span></div>'
                + (f'<details><summary>transcript</summary>{html.escape(s.get("transcript", ""))}</details>' if s else "")
            )
        blocks.append(f"<h2>{html.escape(title)}</h2>" + "".join(rows) + '<textarea placeholder="Notes"></textarea>')
    table = ""
    if scores:
        head = "<tr><th>Model</th><th>Files</th><th>Mean WER</th><th>Missing answers</th></tr>"
        body = ""
        for engine in engines:
            vals = list(scores.get(engine, {}).values())
            if not vals:
                continue
            mean = sum(v["wer"] for v in vals) / len(vals)
            miss = sum(len(v.get("missing", [])) for v in vals)
            body += f"<tr><td>{html.escape(engine)}</td><td>{len(vals)}</td><td>{mean:.3f}</td><td>{miss}</td></tr>"
        table = f"<table>{head}{body}</table>"
    page = out / "compare.html"
    page.write_text(PAGE.replace("__TABLE__", table).replace("__ITEMS__", "\n".join(blocks)))
    return page
