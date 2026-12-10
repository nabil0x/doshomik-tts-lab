#!/usr/bin/env bash
# Compare models on a bake-off pack: design voices, render with each engine,
# Whisper-check everything (current audio too), build compare.html, zip it.
#   bash scripts/bakeoff.sh PACK OUT [ENGINE ...]      (default engines: qwen dia2)
# Env: CANDIDATES (voice takes per persona, default 1), RETRIES (default 0),
#      VOICES_FROM (folder with voices/<persona>.wav + .txt to reuse)
set -euo pipefail
PACK="$1"; OUT="$2"; shift 2
ENGINES="${*:-qwen dia2}"
cd "$(dirname "$0")/.."
mkdir -p "$OUT"
if [ -n "${VOICES_FROM:-}" ]; then mkdir -p "$OUT/voices" && cp -n "$VOICES_FROM"/*.wav "$VOICES_FROM"/*.txt "$OUT/voices/" 2>/dev/null || true; fi

python -m tts_lab info "$PACK"
python -m tts_lab voices "$PACK" --out "$OUT" --candidates "${CANDIDATES:-1}"
for engine in $ENGINES; do
  python -m tts_lab render "$PACK" --engine "$engine" --out "$OUT" --retries "${RETRIES:-0}" \
    || echo "!! $engine failed; continuing with the other engines"
done
python -m tts_lab score "$PACK" --out "$OUT"
python -m tts_lab compare "$PACK" --out "$OUT"
(cd "$OUT" && rm -f ../bakeoff-results.zip && zip -qr ../bakeoff-results.zip . -x 'work/*')
echo "Results: $(cd "$OUT/.." && pwd)/bakeoff-results.zip (open compare.html inside)"
