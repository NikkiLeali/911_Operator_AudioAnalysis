"""QA1 only: audio -> raw diarization -> cited noise reduction -> diarization.

Run in the existing isolated GPU environment. No transcript or QA input.
The pretrained diarizer is a declared replacement for Chin's unspecified
energy/change-point grouping implementation, not a method attributed to Chin.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

SHA = "fe3d7e4347baefb33b0a3b98a371b975904d1d24d54f7629351c86fab05a30fd"
MODEL = {"repo": "nvidia/Nemotron-3-Diarization",
         "revision": "52a432672732425e4c19765b9fec9b5810e6f4ba"}
ROOT = Path(os.environ.get("PILOT_ROOT", Path(__file__).resolve().parents[2]))
HERE = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, d):
    Path(p).write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0, choices=[0, 1])
    args = parser.parse_args()
    os.umask(0o077)
    source = HERE / "inputs/1_AUDIO.flac"
    if digest(source) != SHA:
        raise ValueError("This experiment accepts only confirmed QA1")
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise RuntimeError("Use the isolated GPU workspace environment at PILOT_ROOT/.venv")
    # Only one cooperating experiment can acquire this lock at a time.
    import fcntl
    with (ROOT / "pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu = subprocess.check_output(["nvidia-smi", f"--id={args.gpu}",
              "--query-gpu=index,memory.used,memory.total,utilization.gpu",
              "--format=csv,noheader,nounits"], text=True).strip().split(",")
        if int(gpu[1]) > 1024 or int(gpu[3]) > 10:
            raise RuntimeError("GPU is busy; leaving it untouched")
        os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1",
                          TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        manifest_path = ROOT / "manifests/model_nemotron.json"
        manifest = json.loads(manifest_path.read_text())
        if any(manifest[k] != v for k, v in MODEL.items()):
            raise ValueError("Pinned diarizer mismatch")
        model_path = ROOT / "models/nemotron"
        for filename, info in manifest["files"].items():
            if digest(model_path / filename) != info["sha256"]:
                raise ValueError("A pinned model file changed")
        output = HERE / "outputs/run_001"
        output.mkdir(parents=True, exist_ok=False)
        import numpy as np
        import soundfile as sf
        import torch
        from scipy.signal import resample_poly
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor
        from signal_methods import nonspeech_intervals, spectral_subtraction
        torch.set_num_threads(4)
        torch.manual_seed(0)
        torch.cuda.reset_peak_memory_stats()
        audio, rate = sf.read(source, dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        started = time.perf_counter()
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForAudioFrameClassification.from_pretrained(
            model_path, dtype=torch.float32, device_map={"": "cuda:0"}, local_files_only=True).eval()
        model_rate = processor.feature_extractor.sampling_rate

        def infer(signal, name):
            tick = time.perf_counter()
            common = math.gcd(rate, model_rate)
            signal = resample_poly(signal, model_rate // common, rate // common).astype(np.float32)
            inputs = processor(signal, sampling_rate=model_rate).to("cuda:0", dtype=model.dtype)
            with torch.inference_mode():
                logits = model(**inputs).logits
            raw = processor.extract_speaker_dict(logits, inputs.attention_mask)[0]
            segments = [{"start": float(s["Start"]), "end": float(s["End"]),
                         "speaker": str(s["Speaker"])} for s in raw]
            save(output / f"{name}_diarization.json", {"call_id": "1", "audio_sha256": SHA,
                  "variant": name, "segments": segments, "model": MODEL,
                  "input_signal_sha256": hashlib.sha256(signal.tobytes()).hexdigest()})
            return segments, time.perf_counter() - tick

        raw_segments, raw_seconds = infer(mono, "raw")
        if len({s["speaker"] for s in raw_segments}) != 2:
            raise RuntimeError("Expected two speakers in this confirmed QA1 pilot")
        noise_spans = nonspeech_intervals(raw_segments, len(mono) / rate)
        noise_tick = time.perf_counter()
        cleaned, noise_metadata = spectral_subtraction(mono.astype(np.float64), rate, noise_spans)
        # Save exactly the float32 samples supplied to the second diarization pass.
        cleaned = cleaned.astype(np.float32)
        sf.write(output / "denoised.wav", cleaned, rate, subtype="FLOAT")
        noise_seconds = time.perf_counter() - noise_tick
        clean_segments, clean_seconds = infer(cleaned, "denoised")
        if len({s["speaker"] for s in clean_segments}) != 2:
            raise RuntimeError("Processed audio did not retain two detected speakers")
        save(output / "noise_reduction.json", noise_metadata)
        if digest(source) != SHA:
            raise RuntimeError("Source audio changed")
        for p in [Path(__file__), HERE / "signal_methods.py"]:
            shutil.copy2(p, output / p.name)
        shutil.copy2(ROOT / "requirements.lock.txt", output / "remote_requirements.lock.txt")
        save(output / "summary.json", {
            "call_id": "1", "audio_sha256": SHA, "model": MODEL,
            "duration_seconds": len(mono) / rate, "native_sample_rate": rate,
            "source_channels": audio.shape[1], "speaker_count_forced": False,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_inputs": ["1_AUDIO.flac"], "transcript_used": False,
            "qa_labels_used": False, "human_roles_used": False,
            "ringtone_review_status": "not manually reviewed; no ringtone removed",
            "raw_diarization_seconds": raw_seconds, "denoised_diarization_seconds": clean_seconds,
            "noise_reduction_seconds": noise_seconds,
            "elapsed_seconds_including_model_load": time.perf_counter() - started,
            "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "output_sha256": {p.name: digest(p) for p in output.iterdir() if p.is_file()},
            "model_manifest_sha256": digest(manifest_path), "source_audio_unchanged": True,
            "full_call_accuracy_evaluated": False, "exact_paper_replication": False})
        print(json.dumps({"output": str(output), "raw_segments": len(raw_segments),
                          "denoised_segments": len(clean_segments), "source_unchanged": True}))


if __name__ == "__main__":
    main()
