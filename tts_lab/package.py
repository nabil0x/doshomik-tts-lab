"""Zip one engine's output for the Doshomik IELTS repo
(scripts/tts-pack/import.py there copies it into public/)."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path


def package(out: Path, engine: str) -> Path:
    edir = Path(out) / engine
    manifest = json.loads((edir / "manifest.json").read_text())
    target = Path(out) / f"{engine}-audio.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as z:
        for rel in sorted(set(manifest.values())):
            z.write(edir / rel, f"files/{rel}")
        for extra in ("manifest.json", "units.json", "summary.json"):
            if (edir / extra).exists():
                z.write(edir / extra, extra)
        scores = Path(out) / "scores.json"
        if scores.exists():
            z.writestr("scores.json", json.dumps(json.loads(scores.read_text()).get(engine, {}), indent=1))
    print(f"wrote {target} ({len(set(manifest.values()))} files)")
    return target
