#!/usr/bin/env bash
# Render a full pack with the chosen engine for the site: Whisper-checked with
# retries, scored, and zipped for scripts/tts-pack/import.py in the main repo.
#   bash scripts/generate.sh PACK OUT ENGINE
# Env: RETRIES (default 2), THRESHOLD (default 0.15), VOICES_FROM (reuse the
#      voices you picked in the bake-off), ITEMS (comma-separated subset)
set -euo pipefail
PACK="$1"; OUT="$2"; ENGINE="$3"
cd "$(dirname "$0")/.."
mkdir -p "$OUT"
if [ -n "${VOICES_FROM:-}" ]; then mkdir -p "$OUT/voices" && cp -n "$VOICES_FROM"/*.wav "$VOICES_FROM"/*.txt "$OUT/voices/" 2>/dev/null || true; fi

python -m tts_lab info "$PACK"
python -m tts_lab voices "$PACK" --out "$OUT"
python -m tts_lab render "$PACK" --engine "$ENGINE" --out "$OUT" --retries "${RETRIES:-2}" \
  --threshold "${THRESHOLD:-0.15}" ${ITEMS:+--items "$ITEMS"}
python -m tts_lab score "$PACK" --out "$OUT" --engines "$ENGINE"
python -m tts_lab package "$OUT" --engine "$ENGINE"
echo "Done: $OUT/$ENGINE-audio.zip"
