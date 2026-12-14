"""Create a local role dataset using manual decisions and the frozen method."""

import csv
from collections import Counter

from frozen_role_method import VERSION, assess_opening
from sample_call_openings import ALIGNED_DIR, OUTPUT_DIR, VALIDATION_CSV, opening_segments, validation_call_ids

GENERAL = OUTPUT_DIR / "call_taker_annotations.csv"
VALIDATION = OUTPUT_DIR / "frozen_role_validation_manual.csv"
OUTPUT = OUTPUT_DIR / "consolidated_speaker_roles.csv"
FIELDS = (
    "call_id", "assignment_status", "speaker_label", "manual_decision",
    "speaker_assignment_error", "reviewer_notes", "general_reviewer_notes",
    "validation_reviewer_notes", "general_manual_decision", "validation_manual_decision",
    "general_error_flag", "validation_error_flag", "method_version",
)


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not set(required) <= set(reader.fieldnames):
            raise ValueError(f"{path.name} has missing columns")
        rows = list(reader)
    if any(not (row.get("call_id") or "").isdigit() for row in rows):
        raise ValueError(f"{path.name} has an invalid call ID")
    if len({row["call_id"] for row in rows}) != len(rows):
        raise ValueError(f"{path.name} has duplicate call IDs")
    return rows


def consolidate(general, validation, aligned_dir):
    general_by_id = {r["call_id"]: r for r in general}
    if len(general_by_id) != len(general):
        raise ValueError("Duplicate general annotation call ID")
    validation_by_id = {r["call_id"]: r for r in validation}
    if len(validation_by_id) != len(validation):
        raise ValueError("Duplicate validation call ID")
    aligned_ids = {path.name.removesuffix("_ALIGNED.json")
                   for path in aligned_dir.glob("*_ALIGNED.json")}
    if set(general_by_id) != aligned_ids or set(validation_by_id) - aligned_ids:
        raise ValueError("Annotation call IDs do not match available aligned transcripts")
    output = []
    for call_id in sorted(general_by_id, key=int):
        general_row = general_by_id[call_id]
        validation_row = validation_by_id.get(call_id, {})
        labels = {
            label.strip().upper() for label in (
                general_row["speaker_label"], validation_row.get("manual_speaker", "")
            ) if label.strip()
        }
        flags = {
            flag.strip() for flag in (
                general_row["speaker_assignment_error"],
                validation_row.get("speaker_assignment_error", ""),
            ) if flag.strip()
        }
        if len(labels) > 1 or len(flags) > 1:
            raise ValueError(f"Conflicting manual annotations for call {call_id}")
        if flags - {"yes", "no"}:
            raise ValueError(f"Invalid error flag for call {call_id}")
        label = next(iter(labels), "")
        segments = opening_segments(aligned_dir / f"{call_id}_ALIGNED.json", call_id)
        speakers = {segment["speaker"].upper() for segment in segments if segment["speaker"]}
        if label and label != "UNRESOLVED" and label not in speakers:
            raise ValueError(f"Manual speaker absent from opening for call {call_id}")
        if label == "UNRESOLVED":
            status, speaker, version = "unresolved", "", ""
        elif label:
            status, speaker, version = "manual", label, ""
        else:
            result = assess_opening(segments)
            status = "automatic" if result["status"] == "assigned" else result["status"]
            speaker, version = result["candidate"] or "", VERSION
        general_notes = general_row["reviewer_notes"]
        validation_notes = validation_row.get("reviewer_notes", "")
        notes = general_notes
        if validation_notes and validation_notes != general_notes:
            notes = f"{general_notes}\n{validation_notes}".strip()
        output.append({
            "call_id": call_id, "assignment_status": status, "speaker_label": speaker,
            "manual_decision": label, "speaker_assignment_error": next(iter(flags), ""),
            "reviewer_notes": notes, "general_reviewer_notes": general_notes,
            "validation_reviewer_notes": validation_notes,
            "general_manual_decision": general_row["speaker_label"],
            "validation_manual_decision": validation_row.get("manual_speaker", ""),
            "general_error_flag": general_row["speaker_assignment_error"],
            "validation_error_flag": validation_row.get("speaker_assignment_error", ""),
            "method_version": version,
        })
    return output


def main():
    general = read_csv(GENERAL, ("call_id", "speaker_label", "speaker_assignment_error", "reviewer_notes"))
    validation = read_csv(VALIDATION, ("call_id", "manual_speaker", "speaker_assignment_error", "reviewer_notes"))
    if len(general) != 641 or len(validation) != 50:
        raise ValueError("Expected 641 general calls and 50 held-out validation calls")
    if {row["call_id"] for row in validation} != validation_call_ids(VALIDATION_CSV):
        raise ValueError("Validation annotations do not match held-out call IDs")
    rows = consolidate(general, validation, ALIGNED_DIR)
    with OUTPUT.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    totals = Counter(row["assignment_status"] for row in rows)
    for status in ("manual", "automatic", "ambiguous", "unresolved"):
        print(f"{status}: {totals[status]} ({100 * totals[status] / len(rows):.1f}%)")
    print(f"Requires manual review: {totals['ambiguous'] + totals['unresolved']}")
    print(f"Saved locally: {OUTPUT}")


if __name__ == "__main__":
    main()
