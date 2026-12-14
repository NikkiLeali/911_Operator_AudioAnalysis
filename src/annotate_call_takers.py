"""Local, manual review of aligned call openings."""

import argparse
import csv
import json
import math
import mimetypes
import os
import re
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from sample_call_openings import CUTOFF_SECONDS, OUTPUT_DIR, opening_segments
from utils import get_call_id

ROOT = Path(__file__).resolve().parent.parent
REVIEW = OUTPUT_DIR / "call_openings_review.txt"
AUDIO_DIR = ROOT / "data/01_audio"
ALIGNED_DIR = ROOT / "data/04_aligned"
ANNOTATIONS = OUTPUT_DIR / "call_taker_annotations.csv"
PAGE = ROOT / "src/call_taker_annotation.html"
FIELDS = ("call_id", "speaker_label", "speaker_assignment_error", "reviewer_notes")
SEGMENT = re.compile(
    r"^\[([\d.]+) - ([\d.]+) s\] (\S+)"
    r"(?: \[CROSSES 30 SECONDS\])?: (.*)$"
)


def parse_review(path):
    text = path.read_text(encoding="utf-8")
    blocks = re.split(r"^={10,}[ \t]*$", text, flags=re.MULTILINE)[1:]
    calls = []
    for block in blocks:
        call_id = re.search(r"^Call ID:[ \t]*(\d+)[ \t]*$", block, re.MULTILINE)
        label = re.search(
            r"^Manually identified call-taker speaker:[ \t]*(.*)$", block, re.MULTILINE
        )
        note = re.search(r"^Reviewer notes:[ \t]*(.*)$", block, re.MULTILINE)
        if not call_id or not label or not note:
            raise ValueError("A review block is missing its call ID, label, or notes")
        segments = []
        for line in block.splitlines():
            match = SEGMENT.fullmatch(line)
            if match:
                start, end, speaker, content = match.groups()
                segments.append({
                    "start": float(start), "end": float(end),
                    "speaker": speaker.upper(), "text": content,
                    "crosses_cutoff": "[CROSSES 30 SECONDS]" in line,
                })
        speakers = sorted({row["speaker"] for row in segments} - {"UNASSIGNED"})
        original_label = label.group(1).strip()
        if not original_label.strip("_ "):
            original_label = ""
        elif original_label.lower() == "unresolved":
            original_label = "UNRESOLVED"
        else:
            original_label = original_label.upper()
            if original_label not in speakers:
                raise ValueError(f"Existing label for call {call_id.group(1)} is not in its opening")
        notes = note.group(1).strip()
        if not notes.strip("_ "):
            notes = ""
        calls.append({
            "call_id": call_id.group(1), "segments": segments, "speakers": speakers,
            "initial": {
                "call_id": call_id.group(1), "speaker_label": original_label,
                "speaker_assignment_error": "", "reviewer_notes": notes,
            },
        })
    if not calls or len({call["call_id"] for call in calls}) != len(calls):
        raise ValueError("Review must contain distinct calls")
    return calls


def load_calls(review, aligned_dir):
    existing = parse_review(review)
    calls_by_id = {call["call_id"]: call for call in existing}
    paths_by_id = {}
    for path in aligned_dir.glob("*_ALIGNED.json"):
        call_id = get_call_id(path)
        if call_id in paths_by_id:
            raise ValueError(f"Multiple aligned transcripts for call {call_id}")
        paths_by_id[call_id] = path
    missing = set(calls_by_id) - set(paths_by_id)
    if missing:
        raise ValueError(f"Existing review calls missing aligned transcripts: {sorted(missing)}")
    if not paths_by_id:
        raise ValueError("No aligned transcripts found")
    for call_id in sorted(set(paths_by_id) - set(calls_by_id), key=int):
        segments = [{
            "start": row["start"], "end": row["end"],
            "speaker": row["speaker"].upper() if row["speaker"] is not None else "UNASSIGNED",
            "text": row["text"], "crosses_cutoff": row["end"] > CUTOFF_SECONDS,
        } for row in opening_segments(paths_by_id[call_id], call_id)]
        calls_by_id[call_id] = {
            "call_id": call_id,
            "segments": segments,
            "speakers": sorted({row["speaker"] for row in segments} - {"UNASSIGNED"}),
            "initial": {
                "call_id": call_id, "speaker_label": "",
                "speaker_assignment_error": "", "reviewer_notes": "",
            },
        }
    return list(calls_by_id.values())


def validate_annotation(row, call, allow_uncertain=False):
    if set(row) != set(FIELDS) or row["call_id"] != call["call_id"]:
        raise ValueError("Annotation fields or call ID do not match")
    if any(not isinstance(row[field], str) for field in FIELDS):
        raise ValueError("Annotation values must be strings")
    if row["speaker_label"] not in ["", "UNRESOLVED", *call["speakers"]]:
        raise ValueError("Speaker label is not an available choice")
    valid_flags = ("", "yes", "no", "uncertain") if allow_uncertain else ("", "yes", "no")
    if row["speaker_assignment_error"] not in valid_flags:
        raise ValueError("Invalid speaker-assignment error decision")


def save_annotations(path, rows, fields=FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


class ReviewStore:
    def __init__(self, review, audio_dir, annotations, aligned_dir):
        self.calls = load_calls(review, aligned_dir)
        self.annotations_path = annotations
        self.audio = {}
        for path in audio_dir.glob("*.mp3"):
            call_id = get_call_id(path)
            if call_id in self.audio:
                raise ValueError(f"Multiple audio files for call {call_id}")
            self.audio[call_id] = path
        if annotations.exists():
            with annotations.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                if reader.fieldnames != list(FIELDS):
                    raise ValueError("Existing annotation CSV has unexpected columns")
                rows = list(reader)
            if len({r["call_id"] for r in rows}) != len(rows):
                raise ValueError("Existing annotation CSV does not match the review calls")
            by_id = {row["call_id"]: row for row in rows}
            if set(by_id) - {call["call_id"] for call in self.calls}:
                raise ValueError("Existing annotation CSV contains unknown calls")
            review_ids = {call["call_id"] for call in parse_review(review)}
            if not review_ids <= set(by_id):
                raise ValueError("Existing annotation CSV is missing previously reviewed calls")
            all_ids = {call["call_id"] for call in self.calls}
            if set(by_id) != review_ids and set(by_id) != all_ids:
                raise ValueError("Existing annotation CSV is incomplete; refusing to replace it")
            self.rows = [by_id.get(call["call_id"], call["initial"].copy())
                         for call in self.calls]
            for row, call in zip(self.rows, self.calls):
                validate_annotation(row, call)
            if len(self.rows) != len(rows):
                save_annotations(annotations, self.rows)
        else:
            self.rows = [call["initial"].copy() for call in self.calls]
            save_annotations(annotations, self.rows)

    def update(self, index, row):
        validate_annotation(row, self.calls[index])
        rows = self.rows.copy()
        rows[index] = row
        save_annotations(self.annotations_path, rows)
        self.rows = rows

    def state(self, index):
        call = self.calls[index]
        return {
            "index": index, "total": len(self.calls),
            "labeled": sum(bool(row["speaker_label"]) for row in self.rows),
            "error_reviewed": sum(bool(row["speaker_assignment_error"]) for row in self.rows),
            "call": {key: call[key] for key in ("call_id", "segments", "speakers")},
            "annotation": self.rows[index],
            "audio_available": call["call_id"] in self.audio,
        }

    def resume_index(self):
        return next((i for i, row in enumerate(self.rows)
                     if not row["speaker_label"] or not row["speaker_assignment_error"]), 0)


class ValidationReviewStore(ReviewStore):
    def __init__(self, manual_path, holdout_path, aligned_dir, audio_dir):
        manual_fields = ("call_id", "manual_speaker", "speaker_assignment_error", "reviewer_notes")
        with manual_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != list(manual_fields):
                raise ValueError("Validation CSV has unexpected columns")
            manual = list(reader)
        with holdout_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or "call_id" not in reader.fieldnames:
                raise ValueError("Holdout CSV is missing call IDs")
            holdout_ids = [row["call_id"] for row in reader]
        manual_ids = [row["call_id"] for row in manual]
        if (len(holdout_ids) != 50 or len(set(holdout_ids)) != 50
                or len(manual_ids) != 50 or len(set(manual_ids)) != 50
                or set(manual_ids) != set(holdout_ids)
                or any(not call_id.isdigit() for call_id in manual_ids)):
            raise ValueError("Validation CSV must contain exactly the 50 held-out call IDs")
        self.annotations_path = manual_path
        self.calls = []
        self.rows = []
        for item in manual:
            call_id = item["call_id"]
            segments = [{
                "start": row["start"], "end": row["end"],
                "speaker": row["speaker"].upper() if row["speaker"] is not None else "UNASSIGNED",
                "text": row["text"], "crosses_cutoff": row["end"] > CUTOFF_SECONDS,
            } for row in opening_segments(aligned_dir / f"{call_id}_ALIGNED.json", call_id)]
            call = {
                "call_id": call_id, "segments": segments,
                "speakers": sorted({row["speaker"] for row in segments} - {"UNASSIGNED"}),
            }
            row = {
                "call_id": call_id, "speaker_label": item["manual_speaker"].strip().upper(),
                "speaker_assignment_error": item["speaker_assignment_error"],
                "reviewer_notes": item["reviewer_notes"],
            }
            validate_annotation(row, call)
            self.calls.append(call)
            self.rows.append(row)
        self.audio = {}
        for path in audio_dir.glob("*.mp3"):
            call_id = get_call_id(path)
            if call_id in self.audio:
                raise ValueError(f"Multiple audio files for call {call_id}")
            self.audio[call_id] = path

    def update(self, index, row):
        validate_annotation(row, self.calls[index])
        rows = self.rows.copy()
        rows[index] = row
        manual = [{
            "call_id": item["call_id"], "manual_speaker": item["speaker_label"],
            "speaker_assignment_error": item["speaker_assignment_error"],
            "reviewer_notes": item["reviewer_notes"],
        } for item in rows]
        save_annotations(self.annotations_path, manual, (
            "call_id", "manual_speaker", "speaker_assignment_error", "reviewer_notes",
        ))
        self.rows = rows

    def state(self, index):
        return {**super().state(index), "review_mode": "held-out validation"}


class RemainingReviewStore(ReviewStore):
    def __init__(self, dataset_path, aligned_dir, audio_dir):
        from consolidate_speaker_roles import FIELDS as DATASET_FIELDS, read_csv

        dataset = read_csv(dataset_path, DATASET_FIELDS)
        if not dataset or any(row["assignment_status"] not in (
                "manual", "automatic", "ambiguous", "unresolved") for row in dataset):
            raise ValueError("Invalid consolidated dataset")
        self.annotations_path = dataset_path
        self.dataset = dataset
        self.dataset_fields = DATASET_FIELDS
        self.indices = [i for i, row in enumerate(dataset)
                        if row["assignment_status"] in ("ambiguous", "unresolved")]
        if not self.indices:
            raise ValueError("No ambiguous or unresolved calls remain to review")
        self.calls, self.rows = [], []
        for index in self.indices:
            item = dataset[index]
            call_id = item["call_id"]
            segments = [{
                "start": row["start"], "end": row["end"],
                "speaker": row["speaker"].upper() if row["speaker"] is not None else "UNASSIGNED",
                "text": row["text"], "crosses_cutoff": row["end"] > CUTOFF_SECONDS,
            } for row in opening_segments(aligned_dir / f"{call_id}_ALIGNED.json", call_id)]
            call = {"call_id": call_id, "segments": segments,
                    "speakers": sorted({row["speaker"] for row in segments} - {"UNASSIGNED"})}
            row = {
                "call_id": call_id,
                "speaker_label": item["manual_decision"],
                "speaker_assignment_error": item["speaker_assignment_error"],
                "reviewer_notes": item["reviewer_notes"],
            }
            validate_annotation(row, call)
            self.calls.append(call)
            self.rows.append(row)
        self.audio = {}
        for path in audio_dir.glob("*.mp3"):
            call_id = get_call_id(path)
            if call_id in self.audio:
                raise ValueError(f"Multiple audio files for call {call_id}")
            self.audio[call_id] = path

    def update(self, index, row):
        validate_annotation(row, self.calls[index])
        dataset = self.dataset.copy()
        item = dataset[self.indices[index]].copy()
        item["manual_decision"] = row["speaker_label"]
        item["speaker_assignment_error"] = row["speaker_assignment_error"]
        item["reviewer_notes"] = row["reviewer_notes"]
        if row["speaker_label"] and row["speaker_label"] != "UNRESOLVED":
            item["assignment_status"] = "manual"
            item["speaker_label"] = row["speaker_label"]
        elif row["speaker_label"] == "UNRESOLVED":
            item["assignment_status"] = "unresolved"
            item["speaker_label"] = ""
        else:
            if item["manual_decision"] != self.dataset[self.indices[index]]["manual_decision"]:
                raise ValueError("Choose a speaker or unresolved; existing manual decisions cannot be cleared")
        dataset[self.indices[index]] = item
        save_annotations(self.annotations_path, dataset, self.dataset_fields)
        self.dataset = dataset
        self.rows[index] = row

    def state(self, index):
        return {**super().state(index), "review_mode": "ambiguous and unresolved calls"}

    def resume_index(self):
        return next((i for i, row in enumerate(self.rows)
                     if not row["speaker_label"]), 0)


class AuditReviewStore(ReviewStore):
    def __init__(self, audit_path, diarization_dir, audio_dir):
        audit_fields = (
            "call_id", "operator_id", "audio_file", "manual_confirmed_speaker",
            "speaker_assignment_error", "reviewer_notes",
        )
        with audit_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != list(audit_fields):
                raise ValueError("Audit CSV has unexpected columns")
            audit = list(reader)
        ids = [row["call_id"] for row in audit]
        if len(ids) != 30 or len(set(ids)) != 30 or any(not item.isdigit() for item in ids):
            raise ValueError("Audit CSV must have 30 unique numeric call IDs")
        self.annotations_path = audit_path
        self.audit, self.audit_fields = audit, audit_fields
        self.calls, self.rows = [], []
        self.audio = {}
        for path in audio_dir.glob("*.mp3"):
            call_id = get_call_id(path)
            if call_id in self.audio:
                raise ValueError(f"Multiple audio files for call {call_id}")
            self.audio[call_id] = path
        for item in audit:
            call_id = item["call_id"]
            audio_path = self.audio.get(call_id)
            if audio_path is None:
                raise ValueError(f"Missing audio for audit call {call_id}")
            if (ROOT / item["audio_file"]).resolve() != audio_path.resolve():
                raise ValueError(f"Audit audio path does not match call {call_id}")
            path = diarization_dir / f"{call_id}_DIARIZATION.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            if str(data.get("call_id")) != call_id:
                raise ValueError(f"Diarization call ID mismatch for call {call_id}")
            segments = []
            for entry in data["segments"]:
                start, end, speaker = entry["start"], entry["end"], entry["speaker"]
                if (not isinstance(start, (int, float)) or isinstance(start, bool)
                        or not isinstance(end, (int, float)) or isinstance(end, bool)
                        or not math.isfinite(start) or not math.isfinite(end)
                        or start < 0 or end < start or not isinstance(speaker, str) or not speaker):
                    raise ValueError(f"Invalid diarization segment for call {call_id}")
                segments.append({"start": start, "end": end, "speaker": speaker.upper()})
            if not segments:
                raise ValueError(f"No diarization segments for call {call_id}")
            segments.sort(key=lambda row: (row["start"], row["end"], row["speaker"]))
            call = {"call_id": call_id, "segments": segments,
                    "speakers": sorted({row["speaker"] for row in segments})}
            row = {
                "call_id": call_id, "speaker_label": item["manual_confirmed_speaker"].strip().upper(),
                "speaker_assignment_error": item["speaker_assignment_error"],
                "reviewer_notes": item["reviewer_notes"],
            }
            validate_annotation(row, call, allow_uncertain=True)
            self.calls.append(call)
            self.rows.append(row)

    def update(self, index, row):
        validate_annotation(row, self.calls[index], allow_uncertain=True)
        audit = self.audit.copy()
        item = audit[index].copy()
        item["manual_confirmed_speaker"] = row["speaker_label"]
        item["speaker_assignment_error"] = row["speaker_assignment_error"]
        item["reviewer_notes"] = row["reviewer_notes"]
        audit[index] = item
        save_annotations(self.annotations_path, audit, self.audit_fields)
        self.audit = audit
        self.rows[index] = row

    def state(self, index):
        state = super().state(index)
        return {
            **state, "review_mode": "blinded audio audit", "audit_mode": True,
            "completed": sum(bool(r["speaker_label"]) and bool(r["speaker_assignment_error"])
                             for r in self.rows),
        }


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def allowed_host(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def send_bytes(self, status, content, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; media-src 'self'")
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, status, value):
            self.send_bytes(status, json.dumps(value).encode("utf-8"), "application/json")

        def get_index(self, query):
            value = parse_qs(query).get("index", [""])[0]
            if value == "":
                return store.resume_index()
            if not value.isdigit() or int(value) >= len(store.calls):
                raise ValueError("Invalid call index")
            return int(value)

        def do_GET(self):
            if not self.allowed_host():
                self.send_error(403)
                return
            url = urlsplit(self.path)
            try:
                if url.path == "/":
                    self.send_bytes(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/call":
                    self.send_json(200, store.state(self.get_index(url.query)))
                elif url.path == "/audio":
                    index = self.get_index(url.query)
                    audio = store.audio.get(store.calls[index]["call_id"])
                    if audio is None:
                        self.send_error(404, "Audio not available")
                    else:
                        self.send_audio(audio)
                else:
                    self.send_error(404)
            except ValueError as exc:
                self.send_json(400, {"error": str(exc)})

        def send_audio(self, path):
            size = path.stat().st_size
            start, end, status = 0, size - 1, 200
            range_header = self.headers.get("Range")
            if range_header:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header)
                if not match or not any(match.groups()):
                    self.send_error(416)
                    return
                first, last = match.groups()
                if not first:
                    length = int(last)
                    if length <= 0:
                        self.send_error(416)
                        return
                    start = max(0, size - length)
                else:
                    start = int(first)
                    end = min(int(last), end) if last else end
                if start >= size or start > end:
                    self.send_error(416)
                    return
                status = 206
            self.send_response(status)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "audio/mpeg")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as file:
                file.seek(start)
                remaining = end - start + 1
                while remaining:
                    chunk = file.read(min(65536, remaining))
                    if not chunk:
                        raise OSError("Audio file ended before expected")
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_POST(self):
            origin = f"http://127.0.0.1:{self.server.server_port}"
            if not self.allowed_host() or self.headers.get("Origin") != origin:
                self.send_error(403)
                return
            if urlsplit(self.path).path != "/api/save":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 100_000:
                    raise ValueError("Invalid request size")
                body = json.loads(self.rfile.read(length))
                index = body["index"]
                if type(index) is not int or not 0 <= index < len(store.calls):
                    raise ValueError("Invalid call index")
                store.update(index, body["annotation"])
                self.send_json(200, store.state(index))
            except (ValueError, KeyError, TypeError) as exc:
                self.send_json(400, {"error": str(exc)})
            except OSError as exc:
                self.send_json(500, {"error": f"Could not save annotation: {exc}"})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validation", action="store_true", help="Review only the blinded held-out sample")
    modes.add_argument("--remaining", action="store_true", help="Review ambiguous and unresolved calls")
    modes.add_argument("--audit", action="store_true", help="Review the blinded 30-call audio audit")
    args = parser.parse_args()
    port = 8766 if args.validation else 8767 if args.remaining else 8768 if args.audit else 8765
    server = HTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    try:
        if args.validation:
            store = ValidationReviewStore(
                OUTPUT_DIR / "frozen_role_validation_manual.csv",
                OUTPUT_DIR / "speaker_role_validation.csv",
                ALIGNED_DIR, AUDIO_DIR,
            )
        elif args.audit:
            store = AuditReviewStore(
                OUTPUT_DIR / "automatic_role_audit.csv",
                ROOT / "data/03_diarization", AUDIO_DIR,
            )
        elif args.remaining:
            store = RemainingReviewStore(
                OUTPUT_DIR / "consolidated_speaker_roles.csv",
                ALIGNED_DIR, AUDIO_DIR,
            )
        else:
            store = ReviewStore(REVIEW, AUDIO_DIR, ANNOTATIONS, ALIGNED_DIR)
        server.RequestHandlerClass = make_handler(store)
        print(f"Open http://127.0.0.1:{port}/ in your browser. Press Ctrl-C to stop.")
        print(f"Annotations are saved locally to {store.annotations_path}")
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
