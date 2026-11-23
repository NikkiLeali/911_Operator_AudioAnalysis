"""Isolated GPU experiments. Only the hash-verified QA1 input is accepted.

Downloads use public model repositories; inference uses local files exclusively.
Human listening references and rule-based corrections are not model inputs.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


ROOT = Path(os.environ.get("PILOT_ROOT", Path(__file__).resolve().parents[1]))
MODELS = {
    "context": {"repo": "diarizers-community/DiarizationLM-Gemma-4-E4B-v1",
                "revision": "a9de8b130e43ff2f647088e644be56f067102441"},
    "nemotron": {"repo": "nvidia/Nemotron-3-Diarization",
                 "revision": "52a432672732425e4c19765b9fec9b5810e6f4ba"},
    "vibevoice": {"repo": "microsoft/VibeVoice-ASR-HF",
                  "revision": "f22241c2062b3b25272bf117397e03d73381037a"},
}
QA1_SHA256 = "fe3d7e4347baefb33b0a3b98a371b975904d1d24d54f7629351c86fab05a30fd"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def check_inputs():
    manifest = json.loads((ROOT / "inputs/manifest.json").read_text())
    if manifest["call_ids"] != ["1"]:
        raise ValueError("This runner is restricted to QA1")
    for name, expected in manifest["sha256"].items():
        if digest(ROOT / "inputs" / name) != expected:
            raise ValueError(f"Input changed: {name}")
    if digest(ROOT / "inputs/1_AUDIO.flac") != QA1_SHA256:
        raise ValueError("Only the confirmed QA1 recording is authorized")
    return manifest


def download(name):
    from huggingface_hub import HfApi, snapshot_download
    spec = MODELS[name]
    info = HfApi().model_info(spec["repo"], revision=spec["revision"], files_metadata=True)
    allowed = [f.rfilename for f in info.siblings
               if f.rfilename.endswith((".json", ".safetensors", ".jinja", ".md", ".txt"))
               or Path(f.rfilename).name.startswith("LICENSE")]
    total = sum(f.size or 0 for f in info.siblings if f.rfilename in allowed)
    dest = ROOT / "models" / name
    existing = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file()) if dest.exists() else 0
    if shutil.disk_usage(ROOT).free - max(0, total - existing) < 20 * 1024**3:
        raise RuntimeError("Download would leave less than 20 GiB free on shared disk")
    print(json.dumps({"event": "download", "model": name, "bytes": total}), flush=True)
    snapshot_download(spec["repo"], revision=spec["revision"], local_dir=dest,
                      allow_patterns=allowed, max_workers=2)
    files = {str(p.relative_to(dest)): {"bytes": p.stat().st_size, "sha256": digest(p)}
             for p in dest.rglob("*") if p.is_file() and ".cache" not in p.parts}
    save(ROOT / "manifests" / f"model_{name}.json", {**spec, "files": files})
    print(json.dumps({"event": "download_complete", "model": name}), flush=True)


def gpu_preflight(gpu):
    # Visibility is set before importing torch. Never change GPU/system settings.
    rows = subprocess.check_output([
        "nvidia-smi", f"--id={gpu}", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True).strip().split(",")
    if int(rows[1]) > 1024 or int(rows[3]) > 10:
        raise RuntimeError(f"GPU {gpu} is in use; leaving it untouched")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this environment")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    return torch


def load_audio(rate):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    audio, original_rate = sf.read(ROOT / "inputs/1_AUDIO.flac", dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if original_rate != rate:
        common = math.gcd(original_rate, rate)
        audio = resample_poly(audio, rate // common, original_rate // common)
    return np.asarray(audio, dtype=np.float32)


def contextual_input(rows):
    """Adapt acoustic labels to the pretrained model's two-speaker text format.

    Unknown words need a provisional input label. Save that imputation explicitly;
    it never becomes a human reference or an acoustic identity assertion.
    """
    names = sorted({r["speaker"] for r in rows if r["speaker"] is not None})
    if len(names) != 2:
        raise ValueError("Context comparison expects QA1's confirmed two speakers")
    tag_for = {s: str(i + 1) for i, s in enumerate(names)}
    blocks, previous, imputed = [], None, []
    for i, row in enumerate(rows):
        speaker = row["speaker"] or row.get("dominant_speaker")
        if speaker not in tag_for:
            assigned = [r for r in rows if r["speaker"] is not None]
            nearest = min(assigned, key=lambda r: abs((r["start"] + r["end"]) - (row["start"] + row["end"])))
            speaker = nearest["speaker"]
        if row["speaker"] is None:
            imputed.append({"word_index": i, "input_speaker": speaker, "source": "acoustic_dominant_or_nearest"})
        tag = tag_for[speaker]
        if tag != previous:
            blocks.append(f"<speaker:{tag}>")
            previous = tag
        blocks.append(row["text"])
    return " ".join(blocks), {v: k for k, v in tag_for.items()}, imputed


def parse_completion(text):
    """Parse only speaker tags and word tokens; never execute generated content."""
    text = text.split("[eod]", 1)[0].split("<turn|>", 1)[0]
    items, speaker = [], None
    for piece in re.split(r"(<speaker:\s*\d+>)", text):
        match = re.fullmatch(r"<speaker:\s*(\d+)>", piece)
        if match:
            speaker = match.group(1)
        else:
            items.extend((word, speaker) for word in piece.split())
    return items


def transfer_exact_words(rows, completion, tag_to_speaker):
    """Preserve input words/times; unmatched or invalid generated labels abstain.

    Sequence alignment permits punctuation/case differences. Lexically changed
    output is never substituted into the source transcript. This intentionally
    makes fewer assumptions than transferring a changed word's nearby label.
    """
    from difflib import SequenceMatcher
    normalize = lambda s: re.sub(r"[^a-z0-9']", "", s.lower().replace("’", "'"))
    generated = parse_completion(completion)
    a = [normalize(r["text"]) for r in rows]
    b = [normalize(w) for w, _ in generated]
    result = [{**r, "acoustic_speaker": r["speaker"], "llm_speaker": None,
               "llm_alignment_status": "unmatched_generated_word"} for r in rows]
    matched = 0
    for block in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for offset in range(block.size):
            i, j = block.a + offset, block.b + offset
            if not a[i]:
                continue
            speaker = tag_to_speaker.get(generated[j][1])
            result[i]["llm_speaker"] = speaker
            result[i]["llm_alignment_status"] = "exact_word_match" if speaker else "invalid_speaker_label"
            matched += 1
    return result, {"input_words": len(rows), "generated_words": len(generated),
                    "exact_matched_words": matched,
                    "changed_acoustic_labels": sum(r["llm_speaker"] is not None and r["llm_speaker"] != r["acoustic_speaker"] for r in result),
                    "unmatched_words_abstained": sum(r["llm_speaker"] is None for r in result)}


def run_context(torch, output):
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    path = ROOT / "models/context"
    rows = json.loads((ROOT / "inputs/acoustic_alignment.json").read_text())["segments"]
    hypothesis, names, imputed = contextual_input(rows)
    if len(hypothesis) > 4000:
        raise ValueError("QA1 prompt exceeds the model's documented training chunk size")
    prompt = f"<|turn>user\n{hypothesis} --> <turn|>\n<|turn>model\n"
    save(output / "prompt.json", {"prompt": prompt, "input_imputations": imputed,
                                  "human_reference_used": False, "answer_pattern_rules_used": False})
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="eager", local_files_only=True).eval()
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=1536, do_sample=False, use_cache=True)
    generated = ids[:, inputs["input_ids"].shape[1]:]
    completion = tokenizer.decode(generated[0], skip_special_tokens=True)
    (output / "completion.txt").write_text(completion)
    resolved, diagnostics = transfer_exact_words(rows, completion, names)
    save(output / "alignment.json", {"call_id": "1", "audio_sha256": QA1_SHA256, "segments": resolved})
    return {**diagnostics, "generated_tokens": generated.shape[1], "generation_hit_limit": generated.shape[1] == 1536,
            "input_imputed_words": len(imputed), "full_call_accuracy_evaluated": False}


def run_nemotron(torch, output):
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor
    path = ROOT / "models/nemotron"
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModelForAudioFrameClassification.from_pretrained(
        path, dtype=torch.float32, device_map={"": "cuda:0"}, local_files_only=True).eval()
    rate = processor.feature_extractor.sampling_rate
    inputs = processor(load_audio(rate), sampling_rate=rate).to("cuda:0", dtype=model.dtype)
    with torch.inference_mode():
        logits = model(**inputs).logits
    segments = processor.extract_speaker_dict(logits, inputs.attention_mask)[0]
    save(output / "segments_raw.json", segments)
    canonical = [{"start": float(r["Start"]), "end": float(r["End"]), "speaker": str(r["Speaker"])} for r in segments]
    save(output / "diarization.json", {"call_id": "1", "audio_sha256": QA1_SHA256, "segments": canonical})
    return {"detected_speakers": len({s["speaker"] for s in canonical}), "segments": len(canonical),
            "sample_rate": rate, "speaker_count_forced": False, "full_call_accuracy_evaluated": False}


def canonical_vibevoice(parsed):
    """Keep unattributed events unknown; never invent a speaker for them."""
    if not isinstance(parsed, list):
        raise ValueError("VibeVoice did not return a segment list")
    result = []
    for row in parsed:
        if not isinstance(row, dict) or not {"Start", "End", "Content"} <= row.keys():
            raise ValueError("VibeVoice segment is missing text or timing")
        start, end = float(row["Start"]), float(row["End"])
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end <= 128.498):
            raise ValueError("VibeVoice segment has invalid QA1 timing")
        result.append({"start": start, "end": end,
                       "speaker": str(row["Speaker"]) if row.get("Speaker") is not None else None,
                       "text": row["Content"]})
    return result


def run_vibevoice(torch, output):
    from transformers import AutoProcessor, VibeVoiceAsrForConditionalGeneration
    path = ROOT / "models/vibevoice"
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = VibeVoiceAsrForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="eager", local_files_only=True).eval()
    # Transformers 5.24 reads this from config; generate() rejects the kwarg.
    model.config.acoustic_tokenizer_chunk_size = 240000
    inputs = processor.apply_transcription_request(audio=load_audio(24000)).to("cuda:0", model.dtype)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
    generated = ids[:, inputs["input_ids"].shape[1]:]
    raw = processor.decode(generated)[0]
    parsed = processor.decode(generated, return_format="parsed")[0]
    (output / "completion.txt").write_text(raw)
    save(output / "transcript.json", {"call_id": "1", "audio_sha256": QA1_SHA256, "segments": parsed})
    canonical = canonical_vibevoice(parsed)
    save(output / "diarization.json", {"call_id": "1", "audio_sha256": QA1_SHA256, "segments": canonical})
    return {"parsed_successfully": True, "generated_tokens": generated.shape[1],
            "acoustic_tokenizer_chunk_samples": 240000,
            "generation_hit_limit": generated.shape[1] == 4096,
            "detected_speakers": len({s["speaker"] for s in canonical if s["speaker"] is not None}),
            "unattributed_segments": sum(s["speaker"] is None for s in canonical),
            "transcript_is_new_model_output": True, "full_call_accuracy_evaluated": False}


def run(name, gpu):
    import fcntl
    with (ROOT / "pilot.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_inputs()
        manifest = json.loads((ROOT / "manifests" / f"model_{name}.json").read_text())
        if manifest["revision"] != MODELS[name]["revision"]:
            raise ValueError("Downloaded model revision does not match this experiment")
        for relative, metadata in manifest["files"].items():
            if (ROOT / "models" / name / relative).stat().st_size != metadata["bytes"]:
                raise ValueError(f"Incomplete model file: {relative}")
        output = ROOT / "outputs" / name
        if (output / "summary.json").exists():
            raise RuntimeError("Completed output already exists; preserve it and choose a new experiment directory")
        output.mkdir(parents=True, exist_ok=True)
        shutil.copy2(__file__, output / "runner.py")
        torch = gpu_preflight(gpu)
        start = time.monotonic()
        print(json.dumps({"event": "inference_start", "model": name, "call_id": "1", "gpu": gpu}), flush=True)
        result = globals()[f"run_{name}"](torch, output)
        torch.cuda.synchronize()
        result.update(call_id="1", audio_sha256=QA1_SHA256, model=MODELS[name],
                      elapsed_seconds=time.monotonic() - start,
                      peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                      completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      script_sha256=digest(__file__), human_reference_used_for_inference=False)
        save(output / "summary.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "run"])
    parser.add_argument("model", choices=list(MODELS))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.action == "download":
        download(args.model)
    else:
        run(args.model, args.gpu)
