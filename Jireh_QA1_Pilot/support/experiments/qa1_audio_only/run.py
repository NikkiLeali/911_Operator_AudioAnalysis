"""Extract paper-derived features from QA1 audio and its new audio-only timeline.

No baseline, words, speaker-role anchors, or QA-label table is an input. Comparison
is a separate command run after this output has been written and hashed.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import numpy as np
import soundfile as sf
from acoustic_pilot import acoustic_frames, complete_timeline, conversation_events, summarize_frames, timing_summary
from signal_methods import MFCC_CONFIG, mfcc_frames, resample_audio

SHA = "fe3d7e4347baefb33b0a3b98a371b975904d1d24d54f7629351c86fab05a30fd"


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, d):
    Path(p).write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def table(p, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def install_data_guard(allowed_paths):
    """Reject Python file reads from project data outside explicit QA1 inputs.

soundfile's native file I/O is not covered by Python's audit hook; its two fixed
input paths are separately hash-checked. This is an extra guard, not a sandbox.
"""
    allowed = {Path(p).resolve() for p in allowed_paths}
    reads = set()
    root = (PROJECT / "data").resolve()
    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        flags = args[2]
        write_only = isinstance(flags, int) and bool(flags & os.O_WRONLY)
        if path.is_relative_to(root) and not write_only:
            if path not in allowed:
                raise PermissionError(f"Audio-only extraction attempted an undeclared data read: {path}")
            reads.add(str(path.relative_to(PROJECT)))
    sys.addaudithook(audit)
    return reads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="run_001")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        parser.error("Use a simple new folder name")
    if Path(sys.prefix).resolve() != (HERE / ".venv").resolve():
        raise RuntimeError("Use experiments/qa1_audio_only/.venv/bin/python")
    os.umask(0o077)
    audio_path = PROJECT / "data/01_prepared_audio/1_AUDIO.flac"
    remote = PROJECT / "data/10_qa1_audio_only/remote/run_001"
    paths = [audio_path, *[p for p in remote.iterdir() if p.is_file()]]
    reads = install_data_guard(paths)
    hashes = {str(p.relative_to(PROJECT)): digest(p) for p in paths}
    if digest(audio_path) != SHA:
        raise ValueError("Only confirmed QA1 is accepted")
    metadata = json.loads((remote / "summary.json").read_text())
    if metadata["call_id"] != "1" or metadata["audio_sha256"] != SHA:
        raise ValueError("Remote artifacts are not QA1")
    if any(metadata[k] for k in ["transcript_used", "qa_labels_used", "human_roles_used"]):
        raise ValueError("Remote inference was not audio-only")
    for name, h in metadata["output_sha256"].items():
        if digest(remote / name) != h:
            raise ValueError("Transferred inference artifact hash mismatch")
    output = PROJECT / "data/10_qa1_audio_only" / args.run_name
    output.mkdir(parents=True, exist_ok=False)
    (output / "source").mkdir()
    for p in [Path(__file__), HERE / "signal_methods.py", HERE / "diarize.py",
              HERE / "method_audit.json", HERE / "requirements.txt", PROJECT / "src/acoustic_pilot.py"]:
        shutil.copy2(p, output / "source" / p.name)
    shutil.copy2(HERE / "method_audit.json", output / "method_audit.json")
    (output / "requirements.lock.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    original, rate = sf.read(audio_path, dtype="float64", always_2d=True)
    raw = original.mean(axis=1)
    denoised, cleaned_rate = sf.read(remote / "denoised.wav", dtype="float64")
    if cleaned_rate != rate or denoised.shape != raw.shape:
        raise ValueError("Processed waveform lost original sample coordinates")
    sf.write(output / "audio_raw.wav", raw, rate, subtype="FLOAT")
    shutil.copy2(remote / "denoised.wav", output / "audio_denoised.wav")
    duration = len(raw) / rate
    parts = [{"part": 1, "start": 0.0, "end": duration}]
    all_mfcc, vectors, all_common, all_common_frames, all_intervals = [], [], [], [], []
    summary = {"call_id": "1", "audio_sha256": SHA, "duration_seconds": duration,
               "native_sample_rate": rate, "source_channels": original.shape[1],
               "mfcc_config": MFCC_CONFIG, "variants": {}, "transcript_used": False,
               "qa_labels_used": False, "semantic_roles_assigned": False,
               "exact_paper_replication": False, "full_call_accuracy_evaluated": False,
               "qa_predictions_generated": False, "classifier_trained": False,
               "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    for variant, audio in [("raw", raw), ("denoised", denoised)]:
        start_clock = time.perf_counter()
        d = json.loads((remote / f"{variant}_diarization.json").read_text())
        if d["call_id"] != "1" or d["audio_sha256"] != SHA:
            raise ValueError("Diarization source mismatch")
        timeline = complete_timeline(d["segments"], parts, duration)
        events = conversation_events(timeline)
        conversation, timing = timing_summary(timeline, events)
        speakers = sorted({s for r in timeline for s in r["speakers"]})
        if len(speakers) != 2:
            raise ValueError("This confirmed QA1 comparison expects two speakers")
        save(output / f"timeline_{variant}.json", {"call_id": "1", "audio_sha256": SHA,
                                                  "parts": parts, "intervals": timeline, "events": events})
        table(output / f"events_{variant}.csv", [{"call_id": "1", "variant": variant,
              **{k: json.dumps(v) if isinstance(v, list) else v for k, v in e.items()}} for e in events])
        sample = resample_audio(audio, rate)
        views = {"full_interaction": [{"start": 0.0, "end": duration, "interval_id": -1}]}
        views.update({f"speaker_{s}": [r for r in timeline if r["speakers"] == [s]] for s in speakers})
        for view, spans in views.items():
            matrices, coverage, skipped = [], 0.0, 0
            for span in spans:
                values, times = mfcc_frames(sample, span["start"], span["end"])
                if not len(values):
                    skipped += 1
                    continue
                matrices.append(values)
                coverage += float(times[-1, 1] - times[0, 0])
                for row, t in zip(values, times):
                    all_mfcc.append({"call_id": "1", "variant": variant, "view": view,
                        "interval_id": span["interval_id"], "start": float(t[0]), "end": float(t[1]),
                        "time_seconds": float(t[2]), **{f"mfcc_{i+1:02}": float(v) for i, v in enumerate(row)}})
            matrix = np.concatenate(matrices) if matrices else np.empty((0, 12))
            vectors.append({"call_id": "1", "variant": variant, "view": view,
                "frame_count": len(matrix), "eligible_interval_count": len(matrices),
                "short_intervals_skipped": skipped, "frame_union_seconds": coverage,
                "input_interval_seconds": sum(r["end"] - r["start"] for r in spans),
                "pooling": "frame_mean; implementation choice not specified by Chin",
                **{f"mfcc_{i+1:02}": float(matrix[:, i].mean()) if len(matrix) else None for i in range(12)}})
        # Shared first-paper descriptors are diagnostics, separate from MFCCs.
        frames, intervals = [], []
        for span in timeline:
            if len(span["speakers"]) != 1:
                continue
            measured, quality = acoustic_frames(audio, rate, span, .04, 75, 500)
            frames.extend({"call_id": "1", "variant": variant, **f} for f in measured)
            intervals.append({"call_id": "1", "variant": variant, "interval_id": span["interval_id"],
                "speaker": span["speakers"][0], "start": span["start"], "end": span["end"],
                "basic_status": quality["status"], **quality, **summarize_frames(measured)})
        all_common_frames.extend(frames)
        all_intervals.extend(intervals)
        for row in timing:
            s = row["speaker"]
            chosen = [f for f in frames if f["speaker"] == s]
            all_common.append({"call_id": "1", "variant": variant, **row,
                "eligible_acoustic_seconds": sum(r["eligible_seconds"] for r in intervals if r["speaker"] == s and r["basic_status"] == "extracted"),
                **summarize_frames(chosen)})
        summary["variants"][variant] = {"conversation": conversation,
            "detected_speakers": speakers, "exclusive_interval_count": len(intervals),
            "basic_extracted_intervals": sum(r["basic_status"] == "extracted" for r in intervals),
            "feature_extraction_seconds": time.perf_counter() - start_clock}
    table(output / "mfcc_frames.csv", all_mfcc)
    table(output / "mfcc_12_vectors.csv", vectors)
    table(output / "common_paper1_speaker_features.csv", all_common)
    table(output / "common_paper1_frames.csv", all_common_frames)
    table(output / "common_paper1_intervals.csv", all_intervals)
    summary["source_sha256"] = hashes
    summary["python_data_reads"] = sorted(reads)
    summary["native_soundfile_reads"] = [str(audio_path.relative_to(PROJECT)), str((remote / "denoised.wav").relative_to(PROJECT))]
    summary["source_files_unchanged"] = all(digest(PROJECT / p) == h for p, h in hashes.items())
    if not summary["source_files_unchanged"]:
        raise RuntimeError("An input changed during extraction")
    save(output / "summary.json", summary)
    print(json.dumps({"output": str(output), "mfcc_vectors": len(vectors), "mfcc_dimensions": 12,
                      "transcript_used": False, "source_unchanged": True}))


if __name__ == "__main__":
    main()
