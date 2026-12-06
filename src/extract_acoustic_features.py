"""Extract pilot eGeMAPSv02 features per diarized turn, without joining audio."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import opensmile
import pandas as pd
import pyarrow
import soundfile as sf

from utils import get_call_id

ROOT = Path(__file__).resolve().parent.parent
ROLES = ROOT / "data/05_descriptive_stats/finalized_speaker_roles.csv"
AUDIO = ROOT / "data/01_audio"
DIARIZATION = ROOT / "data/03_diarization"
OUTPUT = ROOT / "data/06_acoustic_features/batch_egemaps_v2"
MARGIN = 0.05
PREFIXES = ("F0semitoneFrom27.5Hz_", "loudness_", "jitterLocal_",
            "shimmerLocaldB_", "HNRdBACF_")
LLDS = (
    "F0semitoneFrom27.5Hz_sma3nz", "Loudness_sma3", "jitterLocal_sma3nz",
    "shimmerLocaldB_sma3nz", "HNRdBACF_sma3nz",
)
TRACK = ("call_id", "operator_id", "speaker_label", "assignment_source",
         "speaker_assignment_error", "turn_id", "turn_start_sec", "turn_end_sec",
         "audio_start_sec", "audio_end_sec")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_roles(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"call_id", "operator_id", "speaker_label", "assignment_status",
                    "speaker_assignment_error", "provisional_eligible"}
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise ValueError("Finalized roles missing required columns")
        rows = list(reader)
    if len({r["call_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate call IDs in finalized roles")
    eligible = [r for r in rows if r["provisional_eligible"] == "yes"]
    if len(eligible) != 608 or len({r["operator_id"] for r in eligible}) != 74:
        raise ValueError("Expected 608 eligible calls representing 74 operators")
    for row in eligible:
        if (not row["call_id"].isdigit() or not row["operator_id"] or not row["speaker_label"]
                or row["assignment_status"] not in ("manual", "automatic")):
            raise ValueError("Invalid eligible role record")
    return sorted(eligible, key=lambda row: int(row["call_id"]))


def feature_extractors():
    functionals = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                  feature_level=opensmile.FeatureLevel.Functionals)
    lld = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                          feature_level=opensmile.FeatureLevel.LowLevelDescriptors)
    hsf_names = [name for name in functionals.feature_names if name.startswith(PREFIXES)]
    if len(functionals.feature_names) != 88 or len(hsf_names) != 26:
        raise ValueError("Expected 88 total and 26 selected eGeMAPSv02 functionals")
    if len(lld.feature_names) != 25 or not set(LLDS) <= set(lld.feature_names):
        raise ValueError("Expected 25 total LLDs including all five selected descriptors")
    return functionals, lld, hsf_names


def extract_call(role, audio_path, diar_path, functionals, lld, hsf_names):
    call_id = role["call_id"]
    diar = json.loads(diar_path.read_text(encoding="utf-8"))
    if str(diar.get("call_id")) != call_id or diar.get("audio_file") != audio_path.name:
        raise ValueError("Diarization call ID or audio filename mismatch")
    source_turns = diar.get("exclusive_segments", diar.get("segments"))
    if not isinstance(source_turns, list):
        raise ValueError("Diarization does not contain usable turn segments")
    speaker = role["speaker_label"].upper()
    selected = [(index, turn) for index, turn in enumerate(source_turns, 1)
                if isinstance(turn, dict) and str(turn.get("speaker", "")).upper() == speaker]
    if not selected:
        raise ValueError("Assigned speaker has no diarized turns")
    audio, rate = sf.read(audio_path, dtype="float32", always_2d=True)
    if not len(audio) or not audio.shape[1] or rate <= 0:
        raise ValueError("Audio contains no samples or has an invalid sample rate")
    signal = audio[:, 0]
    peak = float(np.max(np.abs(signal)))
    overrange_fraction = float(np.mean(np.abs(signal) > 1))
    turns, frames = [], []
    for index, turn in selected:
        start, end = float(turn["start"]), float(turn["end"])
        if not np.isfinite(start) or not np.isfinite(end) or start < 0 or end <= start:
            raise ValueError(f"Invalid timestamps for diarization turn {index}")
        start_sample = min(len(signal), max(0, round(start * rate)))
        end_sample = min(len(signal), round(end * rate))
        base = {
            "call_id": call_id, "operator_id": role["operator_id"], "speaker_label": speaker,
            "assignment_source": role["assignment_status"],
            "speaker_assignment_error": role["speaker_assignment_error"],
            "turn_id": index, "turn_start_sec": start, "turn_end_sec": end,
            "audio_start_sec": start_sample / rate, "audio_end_sec": end_sample / rate,
        }
        duration = max(0, end_sample - start_sample) / rate
        turn_row = {**base, "duration_sec": duration, "sample_rate_hz": rate,
                    "audio_channels": audio.shape[1], "audio_channel_used": 0,
                    "audio_peak": peak, "audio_overrange_fraction": overrange_fraction,
                    "turn_clipped_to_audio": start_sample != round(start * rate) or end_sample != round(end * rate),
                    "hsf_finite_count": 0, "frame_count": 0, "f0_valid_frames": 0,
                    "loudness_valid_frames": 0, "quality_status": "", "opensmile_warnings": ""}
        turn_row.update({name: np.nan for name in hsf_names})
        if end_sample <= start_sample:
            turn_row["quality_status"] = "no_audio_samples"
            if turn_row["turn_clipped_to_audio"]:
                turn_row["quality_status"] += ";clipped_to_audio"
            turns.append(turn_row)
            continue
        chunk = signal[start_sample:end_sample]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            functional = functionals.process_signal(chunk, rate)
            descriptors = lld.process_signal(chunk, rate)
        turn_row["opensmile_warnings"] = "; ".join(dict.fromkeys(str(w.message) for w in caught))
        if len(functional) != 1 or not set(hsf_names) <= set(functional.columns):
            raise ValueError(f"Unexpected functionals output for turn {index}")
        if not set(LLDS) <= set(descriptors.columns):
            raise ValueError(f"Missing LLD descriptors for turn {index}")
        values = functional.iloc[0][hsf_names].astype(float)
        values = values.where(np.isfinite(values), np.nan)
        turn_row.update(values.to_dict())
        turn_row["hsf_finite_count"] = int(values.notna().sum())
        starts = descriptors.index.get_level_values(0).total_seconds().to_numpy()
        ends = descriptors.index.get_level_values(1).total_seconds().to_numpy()
        centers = (starts + ends) / 2
        keep = (centers >= MARGIN) & (centers <= duration - MARGIN)
        kept = descriptors.loc[keep, list(LLDS)].copy().reset_index(drop=True)
        kept = kept.where(np.isfinite(kept), np.nan)
        turn_row["frame_count"] = len(kept)
        turn_row["f0_valid_frames"] = int((kept[LLDS[0]] > 0).sum())
        turn_row["loudness_valid_frames"] = int((kept[LLDS[1]] > 0).sum())
        quality = []
        if caught:
            quality.append("opensmile_warning")
        if turn_row["hsf_finite_count"] < 26:
            quality.append("nonfinite_hsf")
        if kept.empty:
            quality.append("no_interior_frames")
        if not turn_row["f0_valid_frames"]:
            quality.append("no_valid_f0")
        if not turn_row["loudness_valid_frames"]:
            quality.append("no_valid_loudness")
        if turn_row["turn_clipped_to_audio"]:
            quality.append("clipped_to_audio")
        turn_row["quality_status"] = ";".join(quality) or "ok"
        turns.append(turn_row)
        if not kept.empty:
            for key, value in base.items():
                kept[key] = value
            kept["frame_start_sec_within_turn"] = starts[keep]
            kept["frame_end_sec_within_turn"] = ends[keep]
            kept["frame_center_sec_within_turn"] = centers[keep]
            kept["frame_center_sec"] = start_sample / rate + centers[keep]
            kept["f0_valid"] = kept[LLDS[0]].notna() & (kept[LLDS[0]] > 0)
            kept["loudness_valid"] = kept[LLDS[1]].notna() & (kept[LLDS[1]] > 0)
            frames.append(kept)
    frame_columns = [*TRACK, "frame_start_sec_within_turn", "frame_end_sec_within_turn",
                     "frame_center_sec_within_turn", "frame_center_sec", "f0_valid",
                     "loudness_valid", *LLDS]
    turn_frame = pd.DataFrame(turns)
    frame_frame = pd.concat(frames, ignore_index=True)[frame_columns] if frames else pd.DataFrame(columns=frame_columns)
    return turn_frame, frame_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Process at most this many incomplete calls")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    roles = load_roles(ROLES)
    functionals, lld, hsf_names = feature_extractors()
    identity = {
        "roles_sha256": digest(ROLES), "script_sha256": digest(Path(__file__)),
        "opensmile": opensmile.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__, "soundfile": sf.__version__,
        "boundary_margin_sec": MARGIN, "hsf_names": hsf_names, "lld_names": list(LLDS),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = OUTPUT / "run_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("Existing run manifest differs; do not mix extraction runs")
    else:
        with manifest.open("x", encoding="utf-8") as file:
            json.dump(identity, file, indent=2)
    paths = {}
    for path in AUDIO.glob("*.mp3"):
        call_id = get_call_id(path)
        if call_id in paths:
            raise ValueError(f"Multiple audio files for call {call_id}")
        paths[call_id] = path
    failures = OUTPUT / "failures.jsonl"
    completed = skipped = attempted = failed = 0
    started = time.monotonic()
    for position, role in enumerate(roles, 1):
        call_id = role["call_id"]
        target = OUTPUT / f"call_{call_id}"
        diar = DIARIZATION / f"{call_id}_DIARIZATION.json"
        audio = paths.get(call_id)
        try:
            if audio is None or not diar.is_file():
                raise FileNotFoundError("Audio or diarization file missing")
            input_identity = {"audio_sha256": digest(audio), "diarization_sha256": digest(diar)}
            if target.exists():
                metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
                if metadata["inputs"] != input_identity or not all(
                    (target / name).is_file() for name in ("turns.parquet", "frames.parquet")
                ):
                    raise ValueError("Existing output does not match inputs or is incomplete")
                skipped += 1
                continue
            if args.limit is not None and attempted >= args.limit:
                continue
            attempted += 1
            turns, frames = extract_call(role, audio, diar, functionals, lld, hsf_names)
            with tempfile.TemporaryDirectory(prefix=f".call_{call_id}_", dir=OUTPUT) as temp:
                temp_path = Path(temp)
                turns.to_parquet(temp_path / "turns.parquet", index=False)
                frames.to_parquet(temp_path / "frames.parquet", index=False)
                (temp_path / "metadata.json").write_text(json.dumps({
                    "call_id": call_id, "inputs": input_identity,
                    "turn_count": len(turns), "frame_count": len(frames),
                    "quality_counts": turns["quality_status"].value_counts().to_dict(),
                }, indent=2), encoding="utf-8")
                os.rename(temp_path, target)
            completed += 1
            print(f"[{position}/{len(roles)}] call {call_id}: {len(turns)} turns, {len(frames)} frames", flush=True)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            failed += 1
            with failures.open("a", encoding="utf-8") as file:
                file.write(json.dumps({"call_id": call_id, "error_type": type(error).__name__,
                                       "error": str(error), "timestamp": time.time()}) + "\n")
            print(f"[{position}/{len(roles)}] call {call_id}: FAILED: {error}", flush=True)
    print(f"Completed now: {completed}; already complete: {skipped}; failures: {failed}; "
          f"elapsed: {time.monotonic() - started:.1f}s", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
