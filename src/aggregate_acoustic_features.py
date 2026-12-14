"""Aggregate the extracted eGeMAPSv02 partitions into one row per call."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ROLES = ROOT / "data/07_speaker_roles/finalized_speaker_roles.csv"
INPUT = ROOT / "data/06_acoustic_features/batch_egemaps_v2"
OUTPUT = ROOT / "data/06_acoustic_features/call_level_features.csv"
DESCRIPTORS = {
    "f0": "F0semitoneFrom27.5Hz_sma3nz",
    "loudness": "Loudness_sma3",
    "jitter": "jitterLocal_sma3nz",
    "shimmer": "shimmerLocaldB_sma3nz",
    "hnr": "HNRdBACF_sma3nz",
}
QUALITY = (
    "opensmile_warning", "nonfinite_hsf", "no_interior_frames",
    "no_valid_f0", "no_valid_loudness", "clipped_to_audio", "no_audio_samples",
)
IDENTITY = ("call_id", "operator_id", "speaker_label", "assignment_source",
            "speaker_assignment_error")
OTHER_FLAGS = ("general_error_flag", "validation_error_flag", "diarization_label_check")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_inputs():
    with ROLES.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"call_id", "operator_id", "speaker_label", "assignment_status",
                    "speaker_assignment_error", "provisional_eligible", *OTHER_FLAGS}
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise ValueError("Finalized roles missing required columns")
        all_roles = list(reader)
    if len({r["call_id"] for r in all_roles}) != len(all_roles):
        raise ValueError("Duplicate call IDs in finalized roles")
    roles = [r for r in all_roles if r["provisional_eligible"] == "yes"]
    if len(roles) != 608 or len({r["operator_id"] for r in roles}) != 74:
        raise ValueError("Expected 608 eligible calls and 74 operators")
    if any(not r["call_id"].isdigit() or not r["operator_id"] or not r["speaker_label"]
           or r["assignment_status"] not in ("manual", "automatic") for r in roles):
        raise ValueError("Invalid eligible role record")
    manifest = json.loads((INPUT / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest["roles_sha256"] != digest(ROLES):
        raise ValueError("Extraction manifest does not match finalized roles")
    hsf_names = manifest["hsf_names"]
    if len(hsf_names) != 26 or len(set(hsf_names)) != 26:
        raise ValueError("Expected 26 distinct extracted functionals")
    if manifest["lld_names"] != list(DESCRIPTORS.values()):
        raise ValueError("Extracted descriptor list does not match expected descriptors")
    margin = manifest["boundary_margin_sec"]
    if not isinstance(margin, (int, float)) or not np.isfinite(margin) or margin < 0:
        raise ValueError("Invalid boundary margin")
    expected = {f"call_{r['call_id']}" for r in roles}
    actual = {p.name for p in INPUT.glob("call_*") if p.is_dir()}
    if expected != actual:
        raise ValueError(f"Partition mismatch: {len(expected - actual)} missing, "
                         f"{len(actual - expected)} unexpected")
    return sorted(roles, key=lambda r: int(r["call_id"])), hsf_names, margin


def valid_mask(name, frames):
    values = frames[DESCRIPTORS[name]].to_numpy(dtype=float)
    finite = np.isfinite(values)
    if name in ("f0", "loudness"):
        return finite & (values > 0)
    voiced = valid_mask("f0", frames)
    if name in ("jitter", "shimmer"):
        return finite & voiced & (values > 0)
    return finite & voiced & (values != 0)


def verify_partition(role, turns, frames, metadata, hsf_names):
    if metadata["call_id"] != role["call_id"]:
        raise ValueError("Partition metadata call ID mismatch")
    if len(turns) != metadata["turn_count"] or len(frames) != metadata["frame_count"]:
        raise ValueError("Partition row counts do not match metadata")
    if turns.empty or turns["turn_id"].duplicated().any():
        raise ValueError("Missing or duplicate turns")
    if frames.duplicated(["turn_id", "frame_center_sec_within_turn"]).any():
        raise ValueError("Duplicate frame centers within a turn")
    if not set(frames["turn_id"]) <= set(turns["turn_id"]):
        raise ValueError("Frame refers to an unknown turn")
    expected = {
        "call_id": role["call_id"], "operator_id": role["operator_id"],
        "speaker_label": role["speaker_label"].upper(),
        "assignment_source": role["assignment_status"],
        "speaker_assignment_error": role["speaker_assignment_error"],
    }
    for data in (turns, frames):
        for column, value in expected.items():
            if not (data[column] == value).all():
                raise ValueError(f"Partition role mismatch: {column}")
    durations = turns["duration_sec"].to_numpy(dtype=float)
    if not np.isfinite(durations).all() or (durations < 0).any():
        raise ValueError("Invalid turn duration")
    if not np.allclose(durations, turns["audio_end_sec"] - turns["audio_start_sec"],
                       rtol=0, atol=1e-8):
        raise ValueError("Turn duration does not match audio timestamps")
    counts = frames.groupby("turn_id").size().reindex(turns["turn_id"], fill_value=0)
    if not np.array_equal(counts.to_numpy(), turns["frame_count"].to_numpy()):
        raise ValueError("Frame counts do not match turn records")
    for name in ("f0", "loudness"):
        valid = valid_mask(name, frames)
        if not np.array_equal(valid, frames[f"{name}_valid"].to_numpy()):
            raise ValueError(f"Frame validity mismatch: {name}")
        counts = frames.assign(valid=valid).groupby("turn_id")["valid"].sum()
        counts = counts.reindex(turns["turn_id"], fill_value=0)
        if not np.array_equal(counts.to_numpy(), turns[f"{name}_valid_frames"].to_numpy()):
            raise ValueError(f"Turn validity count mismatch: {name}")
    if not set(hsf_names) <= set(turns.columns):
        raise ValueError("Missing turn functionals")
    if turns["quality_status"].value_counts().to_dict() != metadata["quality_counts"]:
        raise ValueError("Turn quality counts do not match metadata")


def aggregate_call(role, turns, frames, metadata, hsf_names, margin):
    verify_partition(role, turns, frames, metadata, hsf_names)
    result = {
        "call_id": role["call_id"], "operator_id": role["operator_id"],
        "speaker_label": role["speaker_label"].upper(),
        "assignment_source": role["assignment_status"],
        "speaker_assignment_error": role["speaker_assignment_error"],
        **{name: role[name] for name in OTHER_FLAGS},
        "turn_count": len(turns),
        "turns_shorter_than_0_5s": int((turns["duration_sec"] < 0.5).sum()),
        "turns_shorter_than_1s": int((turns["duration_sec"] < 1).sum()),
        "speech_duration_sec": float(turns["duration_sec"].sum()),
        "frame_count": len(frames),
    }
    usable = (turns["f0_valid_frames"] > 0) & (turns["loudness_valid_frames"] > 0)
    result["usable_turn_count"] = int(usable.sum())
    result["usable_speech_duration_sec"] = float(turns.loc[usable, "duration_sec"].sum())
    result["usable_interior_duration_sec"] = float(
        np.maximum(turns.loc[usable, "duration_sec"] - 2 * margin, 0).sum()
    )
    statuses = turns["quality_status"].str.split(";")
    known = {"ok", *QUALITY}
    unknown = {item for status in statuses for item in status} - known
    if unknown:
        raise ValueError(f"Unexpected extraction quality flags: {sorted(unknown)}")
    result["turns_with_quality_flags"] = int((turns["quality_status"] != "ok").sum())
    for flag in QUALITY:
        result[f"turns_{flag}"] = int(statuses.map(lambda parts: flag in parts).sum())
    result["opensmile_warning_messages"] = " | ".join(sorted({
        message for message in turns["opensmile_warnings"] if message
    }))
    result["audio_peak"] = float(turns["audio_peak"].iloc[0])
    result["audio_overrange_fraction"] = float(turns["audio_overrange_fraction"].iloc[0])

    durations = turns.set_index("turn_id")["duration_sec"]
    for name, column in DESCRIPTORS.items():
        valid = valid_mask(name, frames)
        values = frames.loc[valid, column].to_numpy(dtype=float)
        result[f"{name}_valid_frames"] = len(values)
        result[f"{name}_valid_turns"] = int(frames.loc[valid, "turn_id"].nunique())
        if len(values):
            p10, p20, p50, p80, p90 = np.percentile(values, [10, 20, 50, 80, 90])
            stats = (np.mean(values), np.std(values, ddof=0), p10, p20, p50,
                     p80, p90, p90 - p10, p80 - p20)
        else:
            stats = (np.nan,) * 9
        for stat, value in zip(("mean", "sd", "p10", "p20", "median", "p80",
                                "p90", "p90_p10", "p80_p20"), stats):
            result[f"{name}_pooled_{stat}"] = float(value)

        per_turn = frames.loc[valid, ["turn_id", column]].copy()
        per_turn[column] = per_turn[column].astype(float)
        if not per_turn.empty:
            grouped = per_turn.groupby("turn_id")[column]
            deviations = grouped.agg(lambda x: np.std(x.to_numpy(dtype=float), ddof=0))
            ranges = grouped.agg(lambda x: np.percentile(x, 90) - np.percentile(x, 10))
            weights = durations.loc[deviations.index].to_numpy(dtype=float)
            if (weights <= 0).any():
                raise ValueError("A turn with valid frames has zero duration")
            result[f"{name}_within_turn_sd_duration_weighted"] = float(
                np.average(deviations.to_numpy(), weights=weights))
            result[f"{name}_within_turn_p90_p10_duration_weighted"] = float(
                np.average(ranges.to_numpy(), weights=weights))
        else:
            result[f"{name}_within_turn_sd_duration_weighted"] = np.nan
            result[f"{name}_within_turn_p90_p10_duration_weighted"] = np.nan

    weights = turns["duration_sec"].to_numpy(dtype=float)
    for name in hsf_names:
        values = turns[name].to_numpy(dtype=float)
        valid = np.isfinite(values) & (weights > 0)
        result[f"turn_functional_{name}_valid_turns"] = int(valid.sum())
        result[f"turn_functional_{name}_duration_weighted"] = (
            float(np.average(values[valid], weights=weights[valid])) if valid.any() else np.nan
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="Replace the existing call-level CSV")
    args = parser.parse_args()
    if OUTPUT.exists() and not args.overwrite:
        raise FileExistsError(f"{OUTPUT} already exists; use --overwrite to replace it")
    roles, hsf_names, margin = load_inputs()
    rows = []
    for position, role in enumerate(roles, 1):
        partition = INPUT / f"call_{role['call_id']}"
        try:
            turns = pd.read_parquet(partition / "turns.parquet")
            frames = pd.read_parquet(partition / "frames.parquet")
            metadata = json.loads((partition / "metadata.json").read_text(encoding="utf-8"))
            rows.append(aggregate_call(role, turns, frames, metadata, hsf_names, margin))
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"Aggregation failed for call {role['call_id']}: {error}") from error
        if position % 50 == 0 or position == len(roles):
            print(f"Aggregated {position}/{len(roles)} calls", flush=True)
    result = pd.DataFrame(rows)
    if len(result) != len(roles) or result["call_id"].duplicated().any():
        raise ValueError("Output must contain one unique row per eligible call")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=OUTPUT.parent, prefix=".call_level_", suffix=".tmp",
                                     delete=False) as file:
        temp_path = Path(file.name)
        try:
            result.to_csv(file, index=False)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp_path, OUTPUT)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Saved {len(result)} calls x {len(result.columns)} columns to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
