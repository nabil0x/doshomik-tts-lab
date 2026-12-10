"""tts-lab: render, check and compare voice audio from a pack.

  python -m tts_lab info     PACK
  python -m tts_lab voices   PACK --out OUT [--candidates 3]
  python -m tts_lab voices-pick OUT PERSONA K
  python -m tts_lab render   PACK --engine qwen|dia2|moss --out OUT [--items a,b] [--retries 2]
  python -m tts_lab score    PACK --out OUT [--engines a,b]
  python -m tts_lab compare  PACK --out OUT
  python -m tts_lab package  OUT --engine qwen
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .pack import load_pack


def _options(pairs: list[str] | None) -> dict:
    out = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        out[key] = value
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tts-lab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("info", help="summarise a pack")
    p.add_argument("pack")

    p = sub.add_parser("voices", help="design one reference voice per persona (Qwen3-TTS VoiceDesign)")
    p.add_argument("pack")
    p.add_argument("--out", required=True)
    p.add_argument("--candidates", type=int, default=1, help="takes per persona to choose from")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")

    p = sub.add_parser("voices-pick", help="use another take for a persona")
    p.add_argument("out")
    p.add_argument("persona")
    p.add_argument("take", type=int)

    p = sub.add_parser("render", help="render a pack with one engine")
    p.add_argument("pack")
    p.add_argument("--engine", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--items", help="comma-separated item ids (default: all)")
    p.add_argument("--retries", type=int, default=0, help="Whisper-check units and re-render bad ones N times")
    p.add_argument("--threshold", type=float, default=0.15, help="unit WER above this is re-rendered")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--whisper", default="medium.en")
    p.add_argument("--format", choices=["mp3", "wav"], default="mp3")
    p.add_argument("--option", action="append", help="engine option key=value (e.g. dtype=float16, cfg=2.5)")

    p = sub.add_parser("score", help="Whisper-check finished files of every engine and the current audio")
    p.add_argument("pack")
    p.add_argument("--out", required=True)
    p.add_argument("--engines", help="comma-separated (default: all rendered + current)")
    p.add_argument("--whisper", default="medium.en")

    p = sub.add_parser("compare", help="build the blind listening page OUT/compare.html")
    p.add_argument("pack")
    p.add_argument("--out", required=True)

    p = sub.add_parser("package", help="zip one engine's files for the Doshomik repo")
    p.add_argument("out")
    p.add_argument("--engine", required=True)

    args = parser.parse_args(argv)

    if args.cmd == "voices-pick":
        from .voices import pick

        return pick(Path(args.out), args.persona, args.take)
    if args.cmd == "package":
        from .package import package

        package(Path(args.out), args.engine)
        return

    pack = load_pack(args.pack)
    if args.cmd == "info":
        chars = pack.characters()
        print(f"mode: {pack.mode}, items: {len(pack.items)}, tracks: {len(pack.tracks)}, characters: {chars}")
        print(f"about {chars / 15 / 60:.1f} minutes of speech; personas: {', '.join(pack.personas)}")
        for it in pack.items:
            print(f"  {it.id:24} {it.kind:8} {len(it.lines):4} lines  speakers: {', '.join(it.speakers()) or '-'}")
    elif args.cmd == "voices":
        from .voices import design

        design(pack, Path(args.out), args.candidates, args.seed, args.force, args.dtype)
    elif args.cmd == "render":
        from .render import render

        render(pack, args.engine, Path(args.out), item_ids=args.items.split(",") if args.items else None,
               retries=args.retries, threshold=args.threshold, seed=args.seed, whisper_model=args.whisper,
               options=_options(args.option), fmt=args.format)
    elif args.cmd == "score":
        from .compare import score_all

        score_all(pack, Path(args.out), args.whisper, args.engines.split(",") if args.engines else None)
    elif args.cmd == "compare":
        from .compare import build_page

        print(f"wrote {build_page(pack, Path(args.out))}")


if __name__ == "__main__":
    main()
