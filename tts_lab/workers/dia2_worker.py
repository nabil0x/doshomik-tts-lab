"""Dia2 worker: runs inside the dia2 environment (scripts/setup.sh dia2)."""
from __future__ import annotations

import torch
from dia2 import Dia2, GenerationConfig, SamplingConfig

from tts_lab.workers.common import Progress, load_jobs, speaker_order


def main() -> None:
    options, jobs = load_jobs()
    dia = Dia2.from_repo(options.get("model", "nari-labs/Dia2-2B"), device="cuda", dtype=options.get("dtype", "bfloat16"))
    config = GenerationConfig(
        cfg_scale=float(options.get("cfg", 2.0)),
        audio=SamplingConfig(temperature=float(options.get("temperature", 0.8)), top_k=int(options.get("top_k", 50))),
        use_cuda_graph=bool(options.get("cuda_graph", False)),
    )
    progress = Progress("dia2", len(jobs))
    for job in jobs:
        order = speaker_order(job)
        if len(order) > 2:
            progress.step(job["id"], False, "more than 2 speakers")
            continue
        tag = {p: f"[S{i + 1}]" for i, p in enumerate(order)}
        script = " ".join(f"{tag[p]} {text}" for p, text in job["turns"])
        prefixes = {f"prefix_speaker_{i + 1}": job["refs"][p][0] for i, p in enumerate(order)}
        try:
            torch.manual_seed(int(job["seed"]))
            dia.generate(script, config=config, output_wav=job["out"], **prefixes)
            progress.step(job["id"], True)
        except Exception as exc:  # report and continue
            progress.step(job["id"], False, str(exc)[:200])


if __name__ == "__main__":
    main()
