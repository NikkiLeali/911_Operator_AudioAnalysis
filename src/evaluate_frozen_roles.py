"""Prepare blinded holdout review or evaluate the frozen opening-based method."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from frozen_role_method import VERSION, assess_opening
from sample_call_openings import ALIGNED_DIR, OUTPUT_DIR, format_review, opening_segments

HOLDOUT = OUTPUT_DIR / "speaker_role_validation.csv"
ANNOTATIONS = OUTPUT_DIR / "call_taker_annotations.csv"
MANUAL = OUTPUT_DIR / "frozen_role_validation_manual.csv"
OPENINGS = OUTPUT_DIR / "frozen_role_validation_openings.txt"
FIELDS = ("call_id", "manual_speaker", "speaker_assignment_error", "reviewer_notes")


def read_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not set(required) <= set(reader.fieldnames):
            raise ValueError(f"{path.name} is missing required columns")
        rows = list(reader)
    if any(not (row.get("call_id") or "").isdigit() for row in rows):
        raise ValueError(f"{path.name} contains an invalid call ID")
    if len({row["call_id"] for row in rows}) != len(rows):
        raise ValueError(f"{path.name} contains duplicate call IDs")
    return rows


def prepare(holdout_path, annotations_path, manual_path, openings_path, aligned_dir):
    holdout = read_rows(holdout_path, ("call_id", "manual_confirmed_speaker", "reviewer_notes"))
    annotations = read_rows(annotations_path, FIELDS[:1] + (
        "speaker_label", "speaker_assignment_error", "reviewer_notes",
    ))
    if len(holdout) != 50:
        raise ValueError("Expected exactly 50 held-out calls")
    by_id = {row["call_id"]: row for row in annotations}
    if any(path.exists() for path in (manual_path, openings_path)):
        raise FileExistsError("Refusing to overwrite an existing validation review file")
    manual = []
    sample = []
    for row in holdout:
        call_id = row["call_id"]
        if call_id not in by_id:
            raise ValueError(f"Annotation CSV is missing held-out call {call_id}")
        annotation = by_id[call_id]
        old_label = row["manual_confirmed_speaker"].strip().upper()
        label = annotation["speaker_label"].strip().upper()
        if old_label and label and old_label != label:
            raise ValueError(f"Conflicting manual labels for call {call_id}; reconcile first")
        old_notes, notes = row["reviewer_notes"].strip(), annotation["reviewer_notes"].strip()
        if old_notes and notes and old_notes != notes:
            notes = f"Original validation notes: {old_notes}\nAnnotation notes: {notes}"
        else:
            notes = notes or old_notes
        flag = annotation["speaker_assignment_error"].strip()
        if flag not in ("", "yes", "no"):
            raise ValueError(f"Invalid error flag for call {call_id}")
        segments = opening_segments(aligned_dir / f"{call_id}_ALIGNED.json", call_id)
        speakers = {segment["speaker"].upper() for segment in segments if segment["speaker"]}
        label = label or old_label
        if label and label != "UNRESOLVED" and label not in speakers:
            raise ValueError(f"Manual speaker for call {call_id} is absent from the opening")
        manual.append({
            "call_id": call_id, "manual_speaker": label,
            "speaker_assignment_error": flag, "reviewer_notes": notes,
        })
        sample.append((call_id, segments))
    with manual_path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(manual)
    review = format_review(sample).splitlines()
    review[0] = "CALL OPENINGS: BLINDED HELD-OUT VALIDATION REVIEW"
    review[1] = f"Held-out sample size: {len(sample)}"
    review.insert(2, "Record labels, flags, and notes in frozen_role_validation_manual.csv; this text file is reference only.")
    with openings_path.open("x", encoding="utf-8") as file:
        file.write("\n".join(review) + "\n")
    print(f"Prepared {len(manual)} holdout calls; {sum(bool(r['manual_speaker']) for r in manual)} already labeled.")
    print(f"Blinded review CSV: {manual_path}")
    print(f"Local transcript openings: {openings_path}")


def evaluate(manual_path, holdout_path, aligned_dir):
    rows = read_rows(manual_path, FIELDS)
    holdout = read_rows(holdout_path, ("call_id",))
    if len(rows) != 50 or len(holdout) != 50 or (
        {row["call_id"] for row in rows} != {row["call_id"] for row in holdout}
    ):
        raise ValueError("Manual review must contain exactly the 50 held-out call IDs")
    automated = Counter()
    reliable = Counter()
    provisional = Counter()
    reference = Counter()
    for row in rows:
        call_id = row["call_id"]
        label = row["manual_speaker"].strip().upper()
        flag = row["speaker_assignment_error"].strip()
        if flag not in ("", "yes", "no"):
            raise ValueError(f"Invalid error flag for call {call_id}")
        segments = opening_segments(aligned_dir / f"{call_id}_ALIGNED.json", call_id)
        speakers = {segment["speaker"].upper() for segment in segments if segment["speaker"]}
        if label and label != "UNRESOLVED" and label not in speakers:
            raise ValueError(f"Manual speaker for call {call_id} is absent from the opening")
        result = assess_opening(segments)
        automated[result["status"]] += 1
        if not label:
            reference["missing"] += 1
        elif label == "UNRESOLVED":
            reference["manual_unresolved"] += 1
        elif flag == "yes":
            reference["flagged_error"] += 1
        else:
            reference["reliable" if flag == "no" else "flag_not_reviewed"] += 1
            bucket = reliable if flag == "no" else provisional
            outcome = result["status"]
            if outcome == "assigned":
                outcome = "correct" if result["candidate"] == label else "incorrect"
            bucket[outcome] += 1
    print(f"Frozen method: {VERSION}")
    print("Automated status (all 50):", dict(automated))
    print("Manual-reference availability:", dict(reference))
    for name, result in (("Reviewed error flag: no", reliable),
                         ("Provisional: error flag not reviewed", provisional)):
        assigned = result["correct"] + result["incorrect"]
        accuracy = f"{100 * result['correct'] / assigned:.1f}%" if assigned else "not estimable"
        print(f"{name}: correct={result['correct']}, incorrect={result['incorrect']}, "
              f"ambiguous={result['ambiguous']}, unresolved={result['unresolved']}, "
              f"accuracy among assigned={accuracy} ({assigned} assigned)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "evaluate"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(HOLDOUT, ANNOTATIONS, MANUAL, OPENINGS, ALIGNED_DIR)
    else:
        evaluate(MANUAL, HOLDOUT, ALIGNED_DIR)


if __name__ == "__main__":
    main()
