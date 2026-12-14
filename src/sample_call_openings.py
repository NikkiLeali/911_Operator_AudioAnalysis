"""Sample transcript openings for blinded, local linguistic-pattern review."""

import csv
import json
import math
import random
from pathlib import Path

from utils import get_call_id

ROOT = Path(__file__).resolve().parent.parent
ALIGNED_DIR = ROOT / "data/04_aligned"
OUTPUT_DIR = ROOT / "data/07_speaker_roles"
VALIDATION_CSV = OUTPUT_DIR / "speaker_role_validation.csv"
REVIEW_FILE = OUTPUT_DIR / "call_openings_review.txt"
SAMPLE_IDS_FILE = OUTPUT_DIR / "call_openings_sample_ids.csv"
SEED = 20261205
SAMPLE_SIZE = 50
CUTOFF_SECONDS = 30


def validation_call_ids(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "call_id" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a call_id column")
        ids = [(row.get("call_id") or "").strip() for row in reader]
    if not ids or any(not call_id.isdigit() for call_id in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{path} must contain unique, numeric validation call IDs")
    return set(ids)


def sample_paths(directory, excluded_ids, seed=SEED, sample_size=SAMPLE_SIZE):
    paths_by_id = {}
    for path in directory.glob("*_ALIGNED.json"):
        call_id = get_call_id(path)
        if call_id in paths_by_id:
            raise ValueError(f"Duplicate aligned transcript call ID: {call_id}")
        paths_by_id[call_id] = path
    eligible = sorted(
        (call_id for call_id in paths_by_id if call_id not in excluded_ids),
        key=lambda call_id: (int(call_id), call_id),
    )
    if len(eligible) < sample_size:
        raise ValueError(f"Need {sample_size} eligible aligned transcripts; found {len(eligible)}")
    selected = random.Random(seed).sample(eligible, sample_size)
    return [(call_id, paths_by_id[call_id]) for call_id in selected]


def opening_segments(path, call_id):
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict) or str(data.get("call_id")) != call_id:
        raise ValueError(f"{path.name}: call ID does not match the filename")
    segments = data.get("segments")
    if not isinstance(segments, list):
        raise ValueError(f"{path.name}: segments must be a list")
    opening = []
    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError(f"{path.name}: segment must be an object")
        start, end = segment.get("start"), segment.get("end")
        speaker, text = segment.get("speaker"), segment.get("text")
        if (
            not isinstance(start, (int, float)) or isinstance(start, bool) or not math.isfinite(start)
            or not isinstance(end, (int, float)) or isinstance(end, bool) or not math.isfinite(end)
            or start < 0 or end < start
            or (speaker is not None and (not isinstance(speaker, str) or not speaker))
            or not isinstance(text, str)
        ):
            raise ValueError(f"{path.name}: segment has invalid timestamps, speaker, or text")
        if start < CUTOFF_SECONDS:
            opening.append(segment)
    return sorted(opening, key=lambda segment: (segment["start"], segment["end"]))


def format_review(sample):
    lines = [
        "CALL OPENINGS: BLINDED PATTERN-DEVELOPMENT REVIEW",
        f"Random seed: {SEED}; sample size: {len(sample)}",
        "Call-taker labels are for manual review; no algorithmic assignments are shown.",
        "Full transcript segments starting before 30 seconds are included.",
        "Segments extending beyond 30 seconds are marked [CROSSES 30 SECONDS].",
        "Timestamps are the original segment timestamps, in seconds.",
        "",
    ]
    for call_id, segments in sample:
        lines.extend([
            "=" * 70,
            f"Call ID: {call_id}",
            "Manually identified call-taker speaker: ____________________",
            "Reviewer notes: __________________________________________",
            "",
        ])
        if not segments:
            lines.append("[No transcript segments start before 30 seconds.]")
        for segment in segments:
            speaker = segment["speaker"] if segment["speaker"] is not None else "UNASSIGNED"
            boundary = " [CROSSES 30 SECONDS]" if segment["end"] > CUTOFF_SECONDS else ""
            lines.append(
                f"[{segment['start']} - {segment['end']} s] {speaker}{boundary}: "
                f"{segment['text']}"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    excluded = validation_call_ids(VALIDATION_CSV)
    selected = sample_paths(ALIGNED_DIR, excluded)
    sample = [(call_id, opening_segments(path, call_id)) for call_id, path in selected]
    review = format_review(sample)

    for path in (REVIEW_FILE, SAMPLE_IDS_FILE):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing review output: {path}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with REVIEW_FILE.open("x", encoding="utf-8") as file:
        file.write(review)
    with SAMPLE_IDS_FILE.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["call_id"])
        writer.writerows((call_id,) for call_id, _ in sample)

    crossing_count = sum(
        any(segment["end"] > CUTOFF_SECONDS for segment in segments)
        for _, segments in sample
    )
    print(f"Seed: {SEED}; sampled calls: {len(sample)}")
    print(f"Existing validation calls excluded: {len(excluded)}")
    print(f"Sampled calls with segments crossing 30 seconds: {crossing_count}")
    print(f"Blinded review file: {REVIEW_FILE}")
    print(f"Sampled call IDs: {SAMPLE_IDS_FILE}")


if __name__ == "__main__":
    main()
