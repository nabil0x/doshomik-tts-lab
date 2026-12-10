#!/usr/bin/env bash
# Installs what each part needs. On Kaggle run it from a notebook cell:
#   !bash scripts/setup.sh qwen whisper dia2
# Parts: core, qwen, whisper (main Python environment), dia2, moss (own
# environments under $TTS_LAB_HOME/envs, because they pin their own torch).
set -euo pipefail
HOME_DIR="${TTS_LAB_HOME:-$HOME/.cache/tts-lab}"
mkdir -p "$HOME_DIR/envs"
PIP="python -m pip install -q"

need_uv() { command -v uv >/dev/null || $PIP uv; }
need_ffmpeg() {
  command -v ffmpeg >/dev/null && return
  if command -v apt-get >/dev/null; then (apt-get update -qq && apt-get install -y -qq ffmpeg) || sudo apt-get install -y -qq ffmpeg; fi
}

for part in "${@:-core qwen whisper}"; do
  case "$part" in
    core)
      $PIP numpy soundfile scipy
      need_ffmpeg ;;
    qwen)
      $PIP -U qwen-tts ;;
    whisper)
      $PIP -U openai-whisper ;;
    dia2)
      need_uv
      if [ ! -d "$HOME_DIR/envs/dia2/.git" ]; then
        git clone -q --depth 1 https://github.com/nari-labs/dia2 "$HOME_DIR/envs/dia2"
      fi
      (cd "$HOME_DIR/envs/dia2" && uv sync -q && uv pip install -q --python .venv/bin/python soundfile numpy) ;;
    moss)
      need_uv
      if [ ! -d "$HOME_DIR/envs/moss/.git" ]; then
        git clone -q --depth 1 https://github.com/OpenMOSS/MOSS-TTSD "$HOME_DIR/envs/moss"
      fi
      (cd "$HOME_DIR/envs/moss" && uv venv -q --python 3.12 .venv \
        && uv pip install -q --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu128 \
             --index-strategy unsafe-best-match -r requirements.txt accelerate) ;;
    all)
      bash "$0" core qwen whisper dia2 moss ;;
    *)
      echo "unknown part: $part (core, qwen, whisper, dia2, moss, all)" >&2; exit 1 ;;
  esac
  echo "setup: $part ready"
done
