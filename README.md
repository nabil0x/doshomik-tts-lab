# doshomik-tts-lab

Scripts to render, check and compare **open text-to-speech models** for the
listening tests and the speaking examiner ("Dot") of Doshomik IELTS. Built to
run on a free Kaggle GPU (T4 x2), and locally on any CUDA machine.

- **Bake-off:** render the same pilot material with several models, check
  every clip with Whisper and get a blind A/B listening page.
- **Generate:** render the whole set with the model you picked, re-render
  clips Whisper heard wrong, and zip the files for the site.

This repository holds **code only**. Test scripts are private: they reach the
notebook as a pack inside a *private* Kaggle dataset, exported from the main
repo (`scripts/tts-pack/export.py`). Never commit packs or audio here
(`.gitignore` blocks them).

## Models

| Engine | Model | Licence | Used for |
|---|---|---|---|
| `qwen` | [Qwen3-TTS 1.7B](https://github.com/QwenLM/Qwen3-TTS) (VoiceDesign + Base) | Apache-2.0 | designing every voice; line-by-line rendering |
| `dia2` | [Dia2-2B](https://github.com/nari-labs/dia2) | Apache-2.0 | two-speaker dialogue in one pass (2 min per pass) |
| `moss` | [MOSS-TTSD v1.0](https://github.com/OpenMOSS/MOSS-TTSD) | Apache-2.0 | dialogue, **experimental**: 8B, spread over both T4s |
| scoring | [Whisper](https://github.com/openai/whisper) medium.en | MIT | transcribe and compare with the script |

Check each model card before using output commercially; licences can change.
Voices are **designed from text descriptions** (no real person is cloned),
and every engine clones the same designed clip, so a persona sounds the same
across models.

## Run on Kaggle

1. In the main repo: `python3 scripts/tts-pack/export.py bakeoff` (or `full`),
   then upload `scripts/out/tts-pack-*.zip` to Kaggle as a **private** dataset.
2. Kaggle → New notebook → File → Import notebook → this repo's
   `notebooks/kaggle.ipynb` (or paste its cells).
3. Settings: Accelerator **GPU T4 x2**, Internet **On**. Add Input → your dataset.
4. Set `MODE` in the first cell and Run all. Download the zip at the end.

Bake-off output: `bakeoff-results.zip` → open `compare.html`.
Generate output: `run/<engine>-audio.zip` → in the main repo run
`python3 scripts/tts-pack/import.py <zip>`.

## Commands

```bash
bash scripts/setup.sh core qwen whisper dia2      # moss: experimental
bash scripts/bakeoff.sh PACK OUT qwen dia2        # CANDIDATES=3 RETRIES=0
bash scripts/generate.sh PACK OUT qwen            # RETRIES=2 THRESHOLD=0.15 ITEMS=a,b VOICES_FROM=dir

python -m tts_lab info     PACK
python -m tts_lab voices   PACK --out OUT --candidates 3
python -m tts_lab voices-pick OUT gb-f 2
python -m tts_lab render   PACK --engine dia2 --out OUT --items test-01-s1 --option cfg=2.5
python -m tts_lab score    PACK --out OUT
python -m tts_lab compare  PACK --out OUT
python -m tts_lab package  OUT --engine qwen
```

`PACK` is a pack file or the folder that contains it. Try everything with
`examples/sample-pack.json` (made-up lines, no test content).

## How rendering works

- **Line engines** (`qwen`) render each phrase on its own; the lab adds the
  same pauses as the site's current renderer (turn 0.45 s, same speaker
  0.25 s, after the narrator 1.2 s, question preview 5 s, after a spelled
  word 0.35 s).
- **Dialogue engines** (`dia2`, `moss`) render runs of consecutive turns
  between two speakers in one pass, so turn-taking comes from the model.
  Narrator lines are always rendered alone.
- **Whisper check:** `--retries N` transcribes every unit, and re-renders
  units with a word error rate above `--threshold` with a new seed, keeping
  the best take. `score` also lists numbers and spelled words from the script
  that were not heard (the mistakes that would change an answer).

Output folder: `voices/`, one folder per engine (`manifest.json`,
`units.json`, `summary.json`, audio), `current/` (the site's audio from the
pack, as the baseline), `scores.json`, `compare.html`.

## Pack format

Documented in [`tts_lab/pack.py`](tts_lab/pack.py). Version 1.

## Tests

```bash
pip install numpy soundfile scipy pytest && python -m pytest
```
