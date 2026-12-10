"""MOSS-TTSD v1.0 worker (EXPERIMENTAL): runs inside the moss environment
(scripts/setup.sh moss). Follows the continuation example in the MOSS-TTSD
README, but loads the 8B model with device_map="auto" so it can span two
16 GB GPUs. Writes the generated (new) audio segment of each job."""
from __future__ import annotations

import soundfile as sf
import torch
import torchaudio
from transformers import AutoModel, AutoProcessor

from tts_lab.workers.common import Progress, load_jobs, speaker_order


def load_wav(path: str, target_sr: int) -> torch.Tensor:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data).transpose(0, 1).contiguous()
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav


def main() -> None:
    options, jobs = load_jobs()
    model_id = options.get("model", "OpenMOSS-Team/MOSS-TTSD-v1.0")
    codec_id = options.get("codec", "OpenMOSS-Team/MOSS-Audio-Tokenizer")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, codec_path=codec_id)
    processor.audio_tokenizer = processor.audio_tokenizer.to("cuda:0").eval()
    model = AutoModel.from_pretrained(
        model_id, trust_remote_code=True, attn_implementation="sdpa", torch_dtype=dtype, device_map="auto"
    ).eval()
    sr = int(processor.model_config.sampling_rate)
    progress = Progress("moss", len(jobs))
    for job in jobs:
        order = speaker_order(job)
        tag = {p: f"[S{i + 1}]" for i, p in enumerate(order)}
        try:
            wavs = [load_wav(job["refs"][p][0], sr) for p in order]
            reference = processor.encode_audios_from_wav(wavs, sampling_rate=sr)
            prompt_audio = processor.encode_audios_from_wav([torch.cat(wavs, dim=-1)], sampling_rate=sr)[0]
            prompt_text = " ".join(f"{tag[p]} {job['refs'][p][1]}" for p in order)
            body = "\n".join(f"{tag[p]} {text}" for p, text in job["turns"])
            conversation = [
                processor.build_user_message(text=f"{prompt_text} {body}", reference=reference),
                processor.build_assistant_message(audio_codes_list=[prompt_audio]),
            ]
            batch = processor([conversation], mode="continuation")
            seconds = sum(len(t) for _, t in job["turns"]) / 12 + 5
            torch.manual_seed(int(job["seed"]))
            with torch.no_grad():
                outputs = model.generate(
                    input_ids=batch["input_ids"].to(model.device),
                    attention_mask=batch["attention_mask"].to(model.device),
                    max_new_tokens=int(seconds * 12.5 * 1.5),
                )
            message = processor.decode(outputs)[0]
            segment = message.audio_codes_list[-1]
            sf.write(job["out"], segment.detach().cpu().to(torch.float32).numpy().squeeze(), sr)
            progress.step(job["id"], True)
        except Exception as exc:
            progress.step(job["id"], False, str(exc)[:200])


if __name__ == "__main__":
    main()
