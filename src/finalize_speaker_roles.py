"""Finalize a local role snapshot and prepare a blinded automatic-call audit."""

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from consolidate_speaker_roles import FIELDS as ROLE_FIELDS
from sample_call_openings import OUTPUT_DIR
from utils import get_call_id

ROOT = Path(__file__).resolve().parent.parent
SOURCE = OUTPUT_DIR / "consolidated_speaker_roles.csv"
QA = ROOT / "data/05_descriptive_stats/qa_data.csv"
MAPPING = OUTPUT_DIR / "operator_pseudonym_mapping.csv"
DIARIZATION = ROOT / "data/03_diarization"
AUDIO = ROOT / "data/01_audio"
FINAL = OUTPUT_DIR / "finalized_speaker_roles.csv"
OPERATORS = OUTPUT_DIR / "eligible_operator_counts.csv"
AUDIT = OUTPUT_DIR / "automatic_role_audit.csv"
SEED = 20261205
AUDIT_SIZE = 30


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not set(required) <= set(reader.fieldnames):
            raise ValueError(f"{path.name} is missing required columns")
        rows = list(reader)
    if any(not (r.get("call_id") or "").isdigit() for r in rows):
        raise ValueError(f"{path.name} contains an invalid call ID")
    if len({r["call_id"] for r in rows}) != len(rows):
        raise ValueError(f"{path.name} contains duplicate call IDs")
    return rows


def operator_ids(qa_rows, mapping_rows):
    names = sorted({row["call_taker"].strip() for row in qa_rows if row["call_taker"].strip()})
    pseudonyms = {name: f"Operator {i:03d}" for i, name in enumerate(names, 1)}
    by_id = {row["call_id"]: pseudonyms.get(row["call_taker"].strip(), "") for row in qa_rows}
    saved = {row["call_id"]: row["operator_id"].strip() for row in mapping_rows}
    if len(saved) != len(mapping_rows) or saved != by_id:
        raise ValueError("Saved pseudonymous operator IDs disagree with QA data")
    return by_id


def finalize(rows, operator_by_call, diarization_dir):
    result = []
    issues = Counter()
    for row in rows:
        call_id = row["call_id"]
        status = row["assignment_status"]
        label = row["speaker_label"].strip().upper()
        flag = row["speaker_assignment_error"].strip()
        if status not in {"manual", "automatic", "ambiguous", "unresolved"}:
            raise ValueError(f"Unknown assignment status for call {call_id}")
        if flag not in {"", "yes", "no"}:
            raise ValueError(f"Invalid error flag for call {call_id}")
        assigned = status in {"manual", "automatic"}
        if assigned and not label:
            issues["assigned_missing_label"] += 1
        if not assigned and label:
            issues["unassigned_with_label"] += 1
        if status == "manual" and label != row["manual_decision"].strip().upper():
            raise ValueError(f"Manual decision conflicts with assigned label for call {call_id}")
        if status == "automatic" and row["manual_decision"].strip():
            raise ValueError(f"Automatic assignment has a manual decision for call {call_id}")
        path = diarization_dir / f"{call_id}_DIARIZATION.json"
        check = "not_assigned"
        if assigned and label:
            if not path.is_file():
                check = "missing_diarization"
                issues[check] += 1
            else:
                data = json.loads(path.read_text(encoding="utf-8"))
                if str(data.get("call_id")) != call_id:
                    raise ValueError(f"Diarization call ID mismatch for call {call_id}")
                speakers = data.get("speakers")
                if not isinstance(speakers, list) or not all(isinstance(s, str) for s in speakers):
                    raise ValueError(f"Invalid diarization speakers for call {call_id}")
                check = "label_present" if label in {s.upper() for s in speakers} else "label_absent"
                if check == "label_absent":
                    issues[check] += 1
        operator = operator_by_call.get(call_id, "")
        reasons = []
        if not assigned:
            reasons.append("no_assigned_speaker")
        elif not label:
            reasons.append("missing_speaker_label")
        elif check != "label_present":
            reasons.append(check)
        if flag == "yes":
            reasons.append("flagged_speaker_assignment_error")
        if not operator:
            reasons.append("missing_operator_id")
        result.append({
            **row, "operator_id": operator, "diarization_label_check": check,
            "provisional_eligible": "yes" if not reasons else "no",
            "ineligibility_reasons": ";".join(reasons),
        })
    return result, issues


def build_audit(rows, audio_dir):
    paths = {}
    for path in audio_dir.glob("*.mp3"):
        call_id = get_call_id(path)
        if call_id in paths:
            raise ValueError(f"Multiple audio files for call {call_id}")
        paths[call_id] = path
    pool = sorted((r for r in rows if r["assignment_status"] == "automatic"),
                  key=lambda r: int(r["call_id"]))
    if len(pool) < AUDIT_SIZE:
        raise ValueError(f"Need {AUDIT_SIZE} automatic assignments for the audit")
    chosen = random.Random(SEED).sample(pool, AUDIT_SIZE)
    if any(row["call_id"] not in paths for row in chosen):
        raise ValueError("A sampled audit call has no matching audio")
    return [{
        "call_id": row["call_id"], "operator_id": row["operator_id"],
        "audio_file": str(paths[row["call_id"]].relative_to(ROOT)),
        "manual_confirmed_speaker": "", "speaker_assignment_error": "",
        "reviewer_notes": "",
    } for row in chosen]


def write_new(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    outputs = (FINAL, OPERATORS, AUDIT)
    if any(path.exists() for path in outputs):
        raise FileExistsError("Refusing to overwrite an existing finalization or audit file")
    before = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    rows = read_csv(SOURCE, ROLE_FIELDS)
    qa = read_csv(QA, ("call_id", "call_taker"))
    mapping = read_csv(MAPPING, ("call_id", "operator_id"))
    if len(rows) != 641:
        raise ValueError("Expected 641 consolidated calls")
    operators = operator_ids(qa, mapping)
    finalized, issues = finalize(rows, operators, DIARIZATION)
    audit = build_audit(finalized, AUDIO)
    if before != hashlib.sha256(SOURCE.read_bytes()).hexdigest():
        raise RuntimeError("Annotations changed during finalization; retry with review paused")
    counts = Counter(row["operator_id"] for row in finalized if row["provisional_eligible"] == "yes")
    operator_rows = [{"operator_id": operator, "eligible_calls": count}
                     for operator, count in sorted(counts.items())]
    write_new(FINAL, (*ROLE_FIELDS, "operator_id", "diarization_label_check",
                      "provisional_eligible", "ineligibility_reasons"), finalized)
    write_new(OPERATORS, ("operator_id", "eligible_calls"), operator_rows)
    write_new(AUDIT, ("call_id", "operator_id", "audio_file", "manual_confirmed_speaker",
                      "speaker_assignment_error", "reviewer_notes"), audit)
    print("Source SHA-256:", before)
    print("Assignment status:", dict(Counter(r["assignment_status"] for r in finalized)))
    print("Error flags:", dict(Counter(r["speaker_assignment_error"] or "unreviewed" for r in finalized)))
    print("Checks:", dict(issues))
    print("Provisionally eligible calls:", sum(counts.values()), "operators:", len(counts))
    print("Eligible calls per operator distribution:", dict(sorted(Counter(counts.values()).items())))
    print(f"Blinded audit: {len(audit)} automatic calls; seed {SEED}.")


if __name__ == "__main__":
    main()
