import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import csv
import http.client
import json
import tempfile
import threading
from http.server import HTTPServer
from unittest.mock import patch
import contextlib
import io
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aggregate_acoustic_features import DESCRIPTORS, aggregate_call, valid_mask
from annotate_call_takers import ReviewStore, ValidationReviewStore, make_handler
from sample_call_openings import format_review
from annotate_call_takers import AuditReviewStore, make_handler
from annotate_call_takers import RemainingReviewStore
from consolidate_speaker_roles import FIELDS, consolidate
from evaluate_frozen_roles import evaluate, prepare
from extract_acoustic_features import LLDS, extract_call, feature_extractors
from consolidate_speaker_roles import FIELDS
from finalize_speaker_roles import build_audit, finalize, operator_ids, read_csv
from frozen_role_method import assess_opening
import aggregate_acoustic_features as aggregation
import annotate_call_takers as annotation
import finalize_speaker_roles as finalization
import sample_call_openings as openings
from sample_call_openings import format_review, opening_segments, sample_paths, validation_call_ids


class RolePathTests(unittest.TestCase):
    def test_role_files_and_qa_use_separate_directories(self):
        role_dir = openings.ROOT / "data/07_speaker_roles"
        self.assertEqual(openings.OUTPUT_DIR, role_dir)
        self.assertEqual(openings.VALIDATION_CSV, role_dir / "speaker_role_validation.csv")
        self.assertEqual(annotation.REVIEW, role_dir / "call_openings_review.txt")
        self.assertEqual(annotation.ANNOTATIONS, role_dir / "call_taker_annotations.csv")
        self.assertEqual(finalization.FINAL, role_dir / "finalized_speaker_roles.csv")
        self.assertEqual(finalization.QA, openings.ROOT / "data/05_descriptive_stats/qa_data.csv")
        self.assertEqual(aggregation.ROLES, finalization.FINAL)


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.role = {
            "call_id": "1", "operator_id": "op1", "speaker_label": "SPEAKER_00",
            "assignment_status": "automatic", "speaker_assignment_error": "",
            "general_error_flag": "", "validation_error_flag": "",
            "diarization_label_check": "present",
        }
        common = {"call_id": "1", "operator_id": "op1", "speaker_label": "SPEAKER_00",
                  "assignment_source": "automatic", "speaker_assignment_error": ""}
        self.turns = pd.DataFrame([
            {**common, "turn_id": 1, "duration_sec": 1.0, "audio_start_sec": 0.0,
             "audio_end_sec": 1.0, "frame_count": 3, "f0_valid_frames": 2,
             "loudness_valid_frames": 2, "quality_status": "ok",
             "audio_peak": 0.5, "audio_overrange_fraction": 0.0,
             "opensmile_warnings": "", "hsf": 10.0},
            {**common, "turn_id": 2, "duration_sec": 3.0, "audio_start_sec": 1.0,
             "audio_end_sec": 4.0, "frame_count": 2, "f0_valid_frames": 2,
             "loudness_valid_frames": 2, "quality_status": "nonfinite_hsf",
             "audio_peak": 0.5, "audio_overrange_fraction": 0.0,
             "opensmile_warnings": "", "hsf": np.nan},
        ])
        self.frames = pd.DataFrame([
            {**common, "turn_id": tid, "frame_center_sec_within_turn": center,
             "f0_valid": f0 > 0, "loudness_valid": loud > 0,
             DESCRIPTORS["f0"]: f0, DESCRIPTORS["loudness"]: loud,
             DESCRIPTORS["jitter"]: jitter, DESCRIPTORS["shimmer"]: shimmer,
             DESCRIPTORS["hnr"]: hnr}
            for tid, center, f0, loud, jitter, shimmer, hnr in [
                (1, .1, 10., 1., .01, .1, -2.),
                (1, .2, 12., 2., 0., .2, 0.),
                (1, .3, 0., 0., .03, .3, 4.),
                (2, .1, 20., 3., .04, 0., 5.),
                (2, .2, 24., 4., np.nan, .4, -1.),
            ]
        ])
        self.metadata = {"call_id": "1", "turn_count": 2, "frame_count": 5,
                         "quality_counts": {"ok": 1, "nonfinite_hsf": 1}}

    def aggregate(self):
        return aggregate_call(self.role, self.turns, self.frames, self.metadata, ["hsf"], 0.05)

    def test_pooled_and_within_turn_statistics_are_distinct(self):
        out = self.aggregate()
        values = np.array([10., 12., 20., 24.])
        self.assertEqual(out["f0_valid_frames"], 4)
        self.assertAlmostEqual(out["f0_pooled_mean"], values.mean())
        self.assertAlmostEqual(out["f0_pooled_sd"], values.std())
        self.assertAlmostEqual(out["f0_pooled_p90_p10"],
                               np.percentile(values, 90) - np.percentile(values, 10))
        self.assertAlmostEqual(out["f0_within_turn_sd_duration_weighted"], 1.75)
        self.assertNotEqual(out["f0_pooled_sd"], out["f0_within_turn_sd_duration_weighted"])
        self.assertEqual(out["turn_functional_hsf_duration_weighted"], 10.)
        self.assertEqual(out["turn_functional_hsf_valid_turns"], 1)
        self.assertEqual(out["usable_turn_count"], 2)
        self.assertAlmostEqual(out["usable_interior_duration_sec"], 3.8)
        self.assertEqual(out["turns_nonfinite_hsf"], 1)
        self.assertEqual(out["speaker_assignment_error"], "")

    def test_unvoiced_zero_missing_and_negative_hnr(self):
        self.assertEqual(valid_mask("jitter", self.frames).tolist(),
                         [True, False, False, True, False])
        self.assertEqual(valid_mask("shimmer", self.frames).tolist(),
                         [True, True, False, False, True])
        self.assertEqual(valid_mask("hnr", self.frames).tolist(),
                         [True, False, False, True, True])
        out = self.aggregate()
        self.assertEqual(out["jitter_valid_frames"], 2)
        self.assertAlmostEqual(out["hnr_pooled_mean"], 2 / 3)

    def test_missing_values_remain_missing(self):
        self.frames[DESCRIPTORS["hnr"]] = np.nan
        out = self.aggregate()
        self.assertEqual(out["hnr_valid_frames"], 0)
        self.assertTrue(np.isnan(out["hnr_pooled_mean"]))
        self.assertTrue(np.isnan(out["hnr_within_turn_sd_duration_weighted"]))
        self.turns["hsf"] = np.nan
        out = self.aggregate()
        self.assertTrue(np.isnan(out["turn_functional_hsf_duration_weighted"]))

    def test_float32_frame_inputs_preserve_double_precision_summaries(self):
        column = DESCRIPTORS["f0"]
        self.frames[column] = self.frames[column].astype(np.float32)
        self.frames.loc[0, column] = np.float32(10.123)
        first = self.frames.loc[[0, 1], column].to_numpy(dtype=float)
        second = self.frames.loc[[3, 4], column].to_numpy(dtype=float)
        expected = np.average([np.std(first), np.std(second)], weights=[1., 3.])
        self.assertAlmostEqual(self.aggregate()["f0_within_turn_sd_duration_weighted"],
                               expected, places=12)

    def test_corrupt_metadata_and_roles_are_rejected(self):
        self.metadata["frame_count"] = 4
        with self.assertRaisesRegex(ValueError, "row counts"):
            self.aggregate()
        self.metadata["frame_count"] = 5
        self.frames.loc[0, "speaker_label"] = "SPEAKER_01"
        with self.assertRaisesRegex(ValueError, "role mismatch"):
            self.aggregate()


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.review = self.root / "review.txt"
        self.audio = self.root / "audio"
        self.audio.mkdir()
        self.aligned = self.root / "aligned"
        self.aligned.mkdir()
        for call_id in ("1", "2"):
            (self.aligned / f"{call_id}_ALIGNED.json").write_text(json.dumps({
                "call_id": call_id,
                "segments": [{"start": 0, "end": 1, "speaker": "SPEAKER_00", "text": "Test"}],
            }), encoding="utf-8")
        self.csv = self.root / "annotations.csv"
        review = format_review([
            ("1", [{"start": 0, "end": 2, "speaker": "SPEAKER_00", "text": "Opening"},
                   {"start": 2, "end": 3, "speaker": "SPEAKER_01", "text": "Response"}]),
            ("2", [{"start": 0, "end": 31, "speaker": "SPEAKER_01", "text": "Opening"}]),
        ])
        review = review.replace("speaker: ____________________", "speaker: Speaker_00", 1)
        review = review.replace("Reviewer notes: __________________________________________",
                                "Reviewer notes: Check diarization", 1)
        self.review.write_text(review, encoding="utf-8")
        (self.audio / "QA 1 - AUDIO.mp3").write_bytes(b"0123456789")

    def test_import_resume_and_persist_without_changing_review(self):
        original = self.review.read_bytes()
        store = ReviewStore(self.review, self.audio, self.csv, self.aligned)
        self.assertEqual(store.rows[0]["speaker_label"], "SPEAKER_00")
        self.assertEqual(store.rows[0]["reviewer_notes"], "Check diarization")
        self.assertEqual(store.rows[0]["speaker_assignment_error"], "")
        self.assertEqual(store.resume_index(), 0)
        row = dict(store.rows[0], speaker_assignment_error="yes")
        store.update(0, row)
        self.assertEqual(store.resume_index(), 1)
        restarted = ReviewStore(self.review, self.audio, self.csv, self.aligned)
        self.assertEqual(restarted.rows[0], row)
        self.assertEqual(self.review.read_bytes(), original)
        self.assertTrue(restarted.calls[1]["segments"][0]["crosses_cutoff"])

    def test_invalid_update_does_not_replace_saved_data(self):
        store = ReviewStore(self.review, self.audio, self.csv, self.aligned)
        before = self.csv.read_bytes()
        with self.assertRaisesRegex(ValueError, "available choice"):
            store.update(0, dict(store.rows[0], speaker_label="SPEAKER_99"))
        self.assertEqual(self.csv.read_bytes(), before)
        self.assertEqual(store.rows[0]["speaker_label"], "SPEAKER_00")

    def test_malformed_existing_csv_is_not_overwritten(self):
        self.csv.write_text("call_id,speaker_label\n1,SPEAKER_00\n", encoding="utf-8")
        before = self.csv.read_bytes()
        with self.assertRaisesRegex(ValueError, "unexpected columns"):
            ReviewStore(self.review, self.audio, self.csv, self.aligned)
        self.assertEqual(self.csv.read_bytes(), before)

    def test_http_save_origin_range_audio_and_missing_audio(self):
        store = ReviewStore(self.review, self.audio, self.csv, self.aligned)
        server = HTTPServer(("127.0.0.1", 0), make_handler(store))
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        host = f"127.0.0.1:{server.server_port}"
        client = http.client.HTTPConnection("127.0.0.1", server.server_port)
        self.addCleanup(client.close)
        client.request("GET", "/audio?index=0", headers={"Range": "bytes=2-5"})
        response = client.getresponse()
        self.assertEqual(response.status, 206)
        self.assertEqual(response.getheader("Content-Range"), "bytes 2-5/10")
        self.assertEqual(response.read(), b"2345")
        client.request("GET", "/audio?index=1")
        response = client.getresponse()
        self.assertEqual(response.status, 404)
        response.read()
        body = json.dumps({"index": 1, "annotation": dict(
            store.rows[1], speaker_label="UNRESOLVED", speaker_assignment_error="no"
        )})
        client.request("POST", "/api/save", body, {"Origin": "http://example.com"})
        response = client.getresponse()
        self.assertEqual(response.status, 403)
        response.read()
        client.request("POST", "/api/save", body, {
            "Origin": f"http://{host}", "Content-Type": "application/json"
        })
        response = client.getresponse()
        self.assertEqual(response.status, 200)
        response.read()
        with self.csv.open(newline="", encoding="utf-8") as file:
            self.assertEqual(list(csv.DictReader(file))[1]["speaker_label"], "UNRESOLVED")
        client.request("GET", "/api/call", headers={"Host": "example.com"})
        response = client.getresponse()
        self.assertEqual(response.status, 403)
        response.read()

    def test_expansion_preserves_saved_rows_and_adds_blank_openings(self):
        store = ReviewStore(self.review, self.audio, self.csv, self.aligned)
        edited = dict(store.rows[0], speaker_assignment_error="yes", reviewer_notes="Edited")
        store.update(0, edited)
        (self.aligned / "3_ALIGNED.json").write_text(json.dumps({
            "call_id": "3",
            "segments": [
                {"start": 0, "end": 1, "speaker": "speaker_02", "text": "New"},
                {"start": 29, "end": 31, "speaker": None, "text": "Crossing"},
                {"start": 30, "end": 31, "speaker": "SPEAKER_03", "text": "Excluded"},
            ],
        }), encoding="utf-8")
        expanded = ReviewStore(self.review, self.audio, self.csv, self.aligned)
        self.assertEqual(len(expanded.rows), 3)
        self.assertEqual(expanded.rows[0], edited)
        self.assertEqual(expanded.rows[2], {
            "call_id": "3", "speaker_label": "",
            "speaker_assignment_error": "", "reviewer_notes": "",
        })
        self.assertEqual(expanded.calls[2]["speakers"], ["SPEAKER_02"])
        self.assertTrue(expanded.calls[2]["segments"][1]["crosses_cutoff"])
        self.assertEqual(len(expanded.calls[2]["segments"]), 2)
        self.assertEqual(ReviewStore(self.review, self.audio, self.csv, self.aligned).rows,
                         expanded.rows)

    def test_partial_expanded_csv_is_not_replaced(self):
        ReviewStore(self.review, self.audio, self.csv, self.aligned)
        for call_id in ("3", "4"):
            (self.aligned / f"{call_id}_ALIGNED.json").write_text(json.dumps({
                "call_id": call_id, "segments": [],
            }), encoding="utf-8")
        with self.csv.open("a", encoding="utf-8") as file:
            file.write("3,SPEAKER_00,no,important\n")
        before = self.csv.read_bytes()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            ReviewStore(self.review, self.audio, self.csv, self.aligned)
        self.assertEqual(self.csv.read_bytes(), before)


class ValidationAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.manual, self.holdout = root / "manual.csv", root / "holdout.csv"
        self.aligned, self.audio = root / "aligned", root / "audio"
        self.aligned.mkdir()
        self.audio.mkdir()
        with self.holdout.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["call_id", "candidate_speaker"])
            writer.writeheader()
            writer.writerows({"call_id": str(i), "candidate_speaker": "SECRET"}
                             for i in range(1, 51))
        with self.manual.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=[
                "call_id", "manual_speaker", "speaker_assignment_error", "reviewer_notes",
            ])
            writer.writeheader()
            writer.writerows({
                "call_id": str(i), "manual_speaker": "SPEAKER_00" if i <= 6 else "",
                "speaker_assignment_error": "", "reviewer_notes": "Existing note" if i == 1 else "",
            } for i in range(1, 51))
        for i in range(1, 51):
            (self.aligned / f"{i}_ALIGNED.json").write_text(json.dumps({
                "call_id": str(i), "segments": [{
                    "start": 0, "end": 1, "speaker": "SPEAKER_00", "text": "Test",
                }],
            }), encoding="utf-8")
        (self.audio / "QA 1 - AUDIO.mp3").write_bytes(b"0123456789")

    def test_blind_save_to_validation_csv_and_resume(self):
        store = ValidationReviewStore(self.manual, self.holdout, self.aligned, self.audio)
        self.assertEqual(len(store.calls), 50)
        self.assertEqual(sum(bool(row["speaker_label"]) for row in store.rows), 6)
        self.assertEqual(store.resume_index(), 0)
        self.assertNotIn("SECRET", json.dumps(store.state(0)))
        store.update(0, dict(store.rows[0], speaker_assignment_error="no"))
        store.update(6, dict(store.rows[6], speaker_label="UNRESOLVED",
                             speaker_assignment_error="yes", reviewer_notes="Reviewed"))
        with self.manual.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(rows[0]["manual_speaker"], "SPEAKER_00")
        self.assertEqual(rows[0]["reviewer_notes"], "Existing note")
        self.assertEqual(rows[0]["speaker_assignment_error"], "no")
        self.assertEqual(rows[6]["manual_speaker"], "UNRESOLVED")
        self.assertEqual(rows[6]["speaker_assignment_error"], "yes")
        self.assertEqual(ValidationReviewStore(self.manual, self.holdout, self.aligned, self.audio).rows,
                         store.rows)

    def test_wrong_holdout_ids_fail_without_writing(self):
        with self.manual.open("a", encoding="utf-8") as file:
            file.write("51,,,\\n")
        before = self.manual.read_bytes()
        with self.assertRaisesRegex(ValueError, "exactly the 50"):
            ValidationReviewStore(self.manual, self.holdout, self.aligned, self.audio)
        self.assertEqual(self.manual.read_bytes(), before)


class AuditAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audio = self.root / "audio"
        self.diarization = self.root / "diarization"
        self.audio.mkdir()
        self.diarization.mkdir()
        self.audit = self.root / "audit.csv"
        with self.audit.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=[
                "call_id", "operator_id", "audio_file", "manual_confirmed_speaker",
                "speaker_assignment_error", "reviewer_notes",
            ])
            writer.writeheader()
            writer.writerows({
                "call_id": str(i), "operator_id": "Operator 001",
                "audio_file": f"audio/QA {i} - AUDIO.mp3",
                "manual_confirmed_speaker": "SPEAKER_01" if i == 1 else "",
                "speaker_assignment_error": "", "reviewer_notes": "Existing note" if i == 1 else "",
            } for i in range(1, 31))
        for i in range(1, 31):
            (self.audio / f"QA {i} - AUDIO.mp3").write_bytes(b"0123456789")
            (self.diarization / f"{i}_DIARIZATION.json").write_text(json.dumps({
                "call_id": str(i), "segments": [
                    {"start": 0, "end": 1, "speaker": "SPEAKER_00"},
                    {"start": 40, "end": 41, "speaker": "SPEAKER_01"},
                    {"start": 90, "end": 91, "speaker": "SPEAKER_02"},
                ],
            }), encoding="utf-8")
        self.patch = patch("annotate_call_takers.ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def store(self):
        return AuditReviewStore(self.audit, self.diarization, self.audio)

    def test_blind_full_timeline_and_save_resume(self):
        store = self.store()
        state = store.state(0)
        self.assertEqual(len(state["call"]["segments"]), 3)
        self.assertEqual(state["call"]["speakers"], ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"])
        self.assertNotIn("candidate", json.dumps(state).lower())
        self.assertEqual(state["completed"], 0)
        self.assertEqual(store.resume_index(), 0)
        store.update(0, dict(store.rows[0], speaker_assignment_error="uncertain"))
        store.update(1, dict(store.rows[1], speaker_label="UNRESOLVED",
                             speaker_assignment_error="yes", reviewer_notes="Audio reviewed"))
        self.assertEqual(store.state(0)["completed"], 2)
        self.assertEqual(store.resume_index(), 2)
        with self.audit.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(rows[0]["manual_confirmed_speaker"], "SPEAKER_01")
        self.assertEqual(rows[0]["reviewer_notes"], "Existing note")
        self.assertEqual(rows[0]["speaker_assignment_error"], "uncertain")
        self.assertEqual(rows[1]["manual_confirmed_speaker"], "UNRESOLVED")
        self.assertEqual(self.store().rows, store.rows)

    def test_partial_decisions_not_complete_and_invalid_flag_not_saved(self):
        store = self.store()
        store.update(0, dict(store.rows[0], reviewer_notes="Partial"))
        self.assertEqual(store.state(0)["completed"], 0)
        before = self.audit.read_bytes()
        with self.assertRaisesRegex(ValueError, "Invalid speaker"):
            store.update(0, dict(store.rows[0], speaker_assignment_error="maybe"))
        self.assertEqual(self.audit.read_bytes(), before)

    def test_audio_and_save_via_http(self):
        store = self.store()
        server = HTTPServer(("127.0.0.1", 0), make_handler(store))
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        host = f"127.0.0.1:{server.server_port}"
        client = http.client.HTTPConnection("127.0.0.1", server.server_port)
        self.addCleanup(client.close)
        client.request("GET", "/audio?index=0", headers={"Range": "bytes=2-5"})
        response = client.getresponse()
        self.assertEqual(response.status, 206)
        self.assertEqual(response.read(), b"2345")
        body = json.dumps({"index": 0, "annotation": dict(
            store.rows[0], speaker_assignment_error="no",
        )})
        client.request("POST", "/api/save", body, {
            "Origin": f"http://{host}", "Content-Type": "application/json",
        })
        response = client.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.read())["completed"], 1)
        self.assertEqual(self.store().rows[0]["speaker_assignment_error"], "no")


class ConsolidatedRolesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.aligned, self.audio = root / "aligned", root / "audio"
        self.aligned.mkdir()
        self.audio.mkdir()
        self.output = root / "consolidated.csv"
        texts = ["911 what is your address", "911 what is your address", "hello",
                 "911 what is your address", "hello"]
        for i, text in enumerate(texts, 1):
            segments = [{"start": 0, "end": 1, "speaker": "SPEAKER_00", "text": text}]
            if i == 4:
                segments.append({"start": 2, "end": 3, "speaker": "SPEAKER_01",
                                 "text": "911 what is your address"})
            (self.aligned / f"{i}_ALIGNED.json").write_text(json.dumps({
                "call_id": str(i), "segments": segments,
            }), encoding="utf-8")
        self.general = [{
            "call_id": str(i), "speaker_label": "SPEAKER_00" if i == 1 else "",
            "speaker_assignment_error": "yes" if i == 1 else "",
            "reviewer_notes": "Concern" if i == 1 else "",
        } for i in range(1, 6)]
        self.validation = [{
            "call_id": "3", "manual_speaker": "UNRESOLVED",
            "speaker_assignment_error": "", "reviewer_notes": "Unclear",
        }]

    def build(self):
        return consolidate(self.general, self.validation, self.aligned)

    def test_merge_and_frozen_outcomes(self):
        rows = self.build()
        self.assertEqual([r["assignment_status"] for r in rows],
                         ["manual", "automatic", "unresolved", "ambiguous", "unresolved"])
        self.assertEqual(rows[0]["speaker_assignment_error"], "yes")
        self.assertEqual(rows[2]["manual_decision"], "UNRESOLVED")
        self.assertEqual(rows[2]["validation_reviewer_notes"], "Unclear")
        self.assertEqual(rows[1]["speaker_label"], "SPEAKER_00")

    def test_conflicts_fail(self):
        self.validation.append({"call_id": "1", "manual_speaker": "UNRESOLVED",
                                "speaker_assignment_error": "", "reviewer_notes": ""})
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.build()

    def test_queue_saves_in_consolidated_dataset_and_preserves_sources(self):
        rows = self.build()
        with self.output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        store = RemainingReviewStore(self.output, self.aligned, self.audio)
        self.assertEqual([r["call_id"] for r in store.rows], ["3", "4", "5"])
        self.assertEqual(store.resume_index(), 1)
        store.update(1, dict(store.rows[1], speaker_label="SPEAKER_01",
                             speaker_assignment_error="no", reviewer_notes="Confirmed"))
        with self.output.open(newline="", encoding="utf-8") as file:
            updated = list(csv.DictReader(file))
        self.assertEqual(updated[3]["assignment_status"], "manual")
        self.assertEqual(updated[3]["speaker_label"], "SPEAKER_01")
        self.assertEqual(updated[2]["manual_decision"], "UNRESOLVED")
        self.assertEqual(updated[2]["validation_reviewer_notes"], "Unclear")
        self.assertEqual([r["call_id"] for r in RemainingReviewStore(
            self.output, self.aligned, self.audio).rows], ["3", "5"])
        with self.assertRaisesRegex(ValueError, "cannot be cleared"):
            store.update(0, dict(store.rows[0], speaker_label=""))


class FrozenValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.aligned = self.root / "aligned"
        self.aligned.mkdir()
        self.holdout = self.root / "holdout.csv"
        self.annotations = self.root / "annotations.csv"
        self.manual = self.root / "manual.csv"
        self.openings = self.root / "openings.txt"
        with self.holdout.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=[
                "call_id", "manual_confirmed_speaker", "reviewer_notes", "candidate_speaker",
            ])
            writer.writeheader()
            writer.writerows({"call_id": str(i), "candidate_speaker": "SECRET"}
                             for i in range(1, 51))
        with self.annotations.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=[
                "call_id", "speaker_label", "speaker_assignment_error", "reviewer_notes",
            ])
            writer.writeheader()
            writer.writerows({
                "call_id": str(i), "speaker_label": "SPEAKER_00" if i == 1 else "",
                "speaker_assignment_error": "", "reviewer_notes": "Saved note" if i == 1 else "",
            } for i in range(1, 51))
        for i in range(1, 51):
            (self.aligned / f"{i}_ALIGNED.json").write_text(json.dumps({
                "call_id": str(i), "segments": [{
                    "start": 0, "end": 1, "speaker": "SPEAKER_00",
                    "text": "911 what is your address",
                }],
            }), encoding="utf-8")

    def test_blind_preparation_preserves_inputs_and_imports_labels(self):
        originals = (self.holdout.read_bytes(), self.annotations.read_bytes())
        prepare(self.holdout, self.annotations, self.manual, self.openings, self.aligned)
        self.assertEqual(originals, (self.holdout.read_bytes(), self.annotations.read_bytes()))
        with self.manual.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(rows[0]["manual_speaker"], "SPEAKER_00")
        self.assertEqual(rows[0]["reviewer_notes"], "Saved note")
        self.assertEqual(rows[0]["speaker_assignment_error"], "")
        self.assertNotIn("SECRET", self.manual.read_text())
        self.assertNotIn("SECRET", self.openings.read_text())
        with self.assertRaises(FileExistsError):
            prepare(self.holdout, self.annotations, self.manual, self.openings, self.aligned)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            evaluate(self.manual, self.holdout, self.aligned)
        self.assertIn("correct=1, incorrect=0", output.getvalue())
        self.assertIn("not estimable", output.getvalue())

    def test_conflicting_manual_labels_are_not_overwritten(self):
        with self.holdout.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        rows[0]["manual_confirmed_speaker"] = "SPEAKER_01"
        with self.holdout.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            prepare(self.holdout, self.annotations, self.manual, self.openings, self.aligned)
        self.assertFalse(self.manual.exists())


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.audio = root / "1_AUDIO.wav"
        self.diar = root / "1_DIARIZATION.json"
        rate = 8000
        x = (0.1 * np.sin(2 * np.pi * 180 * np.arange(rate * 4) / rate)).astype("float32")
        sf.write(self.audio, np.column_stack([x, x]), rate)
        self.diar.write_text(json.dumps({
            "call_id": "1", "audio_file": self.audio.name, "exclusive_segments": [
                {"speaker": "SPEAKER_00", "start": 0.1, "end": 1.1},
                {"speaker": "SPEAKER_01", "start": 1.1, "end": 2.0},
                {"speaker": "SPEAKER_00", "start": 2.0, "end": 2.02},
                {"speaker": "SPEAKER_00", "start": 3.8, "end": 4.2},
                {"speaker": "SPEAKER_00", "start": 4.1, "end": 4.2},
            ],
        }), encoding="utf-8")
        self.role = {"call_id": "1", "operator_id": "Operator 001",
                     "speaker_label": "SPEAKER_00", "assignment_status": "automatic",
                     "speaker_assignment_error": ""}

    def test_feature_shapes_timestamps_and_quality(self):
        functionals, lld, names = feature_extractors()
        turns, frames = extract_call(self.role, self.audio, self.diar, functionals, lld, names)
        self.assertEqual(len(names), 26)
        self.assertEqual(len(LLDS), 5)
        self.assertEqual(turns["turn_id"].tolist(), [1, 3, 4, 5])
        self.assertEqual(turns["assignment_source"].tolist(), ["automatic"] * 4)
        self.assertTrue(set(LLDS) <= set(frames.columns))
        self.assertEqual(int(turns.iloc[1]["frame_count"]), 0)
        self.assertIn("no_interior_frames", turns.iloc[1]["quality_status"])
        self.assertTrue(turns.iloc[2]["turn_clipped_to_audio"])
        self.assertEqual(turns.iloc[3]["audio_start_sec"], 4.0)
        self.assertEqual(turns.iloc[3]["audio_end_sec"], 4.0)
        self.assertEqual(turns.iloc[3]["quality_status"], "no_audio_samples;clipped_to_audio")
        self.assertTrue((frames["frame_center_sec_within_turn"] >= 0.05).all())
        self.assertTrue((frames["frame_center_sec"] ==
                         frames["audio_start_sec"] + frames["frame_center_sec_within_turn"]).all())
        self.assertEqual(set(frames["turn_id"]), {1, 4})

    def test_invalid_identity_is_rejected(self):
        role = dict(self.role, call_id="2")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            extract_call(role, self.audio, self.diar, *feature_extractors())


class FinalizeSpeakerRolesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.diarization = self.root / "diarization"
        self.diarization.mkdir()
        self.rows = []
        for i in range(1, 5):
            row = {field: "" for field in FIELDS}
            row.update(call_id=str(i), assignment_status="manual" if i == 1 else "automatic",
                       speaker_label="SPEAKER_00", manual_decision="SPEAKER_00" if i == 1 else "")
            self.rows.append(row)
            (self.diarization / f"{i}_DIARIZATION.json").write_text(json.dumps({
                "call_id": str(i), "speakers": ["SPEAKER_00"],
            }), encoding="utf-8")

    def test_provisional_eligibility_and_diarization(self):
        self.rows[1]["speaker_assignment_error"] = "yes"
        self.rows[2]["speaker_label"] = "SPEAKER_01"
        self.rows[3]["speaker_label"] = ""
        output, issues = finalize(self.rows, {str(i): "Operator 001" for i in range(1, 5)},
                                  self.diarization)
        self.assertEqual([r["provisional_eligible"] for r in output], ["yes", "no", "no", "no"])
        self.assertEqual(output[0]["speaker_assignment_error"], "")
        self.assertEqual(output[2]["diarization_label_check"], "label_absent")
        self.assertEqual(issues["assigned_missing_label"], 1)

    def test_operator_mapping_must_match_existing_pseudonyms(self):
        qa = [{"call_id": "1", "call_taker": "B"}, {"call_id": "2", "call_taker": "A"}]
        mapping = [{"call_id": "1", "operator_id": "Operator 002"},
                   {"call_id": "2", "operator_id": "Operator 001"}]
        self.assertEqual(operator_ids(qa, mapping)["1"], "Operator 002")
        mapping[0]["operator_id"] = "Operator 001"
        with self.assertRaisesRegex(ValueError, "disagree"):
            operator_ids(qa, mapping)
        mapping[0]["operator_id"] = "Operator 002"
        with self.assertRaisesRegex(ValueError, "disagree"):
            operator_ids(qa, mapping[:1])
        with self.assertRaisesRegex(ValueError, "disagree"):
            operator_ids(qa, mapping + [mapping[0]])

    def test_duplicate_ids_rejected(self):
        path = self.root / "duplicate.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["call_id"])
            writer.writeheader()
            writer.writerows([{"call_id": "1"}, {"call_id": "1"}])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read_csv(path, ("call_id",))

    def test_blind_audit_is_random_reproducible_and_has_no_candidate(self):
        audio = self.root / "audio"
        audio.mkdir()
        rows = [{"call_id": str(i), "assignment_status": "automatic", "operator_id": "Operator 001",
                 "speaker_label": "SECRET"} for i in range(1, 36)]
        for i in range(1, 36):
            (audio / f"QA {i} - AUDIO.mp3").touch()
        with patch("finalize_speaker_roles.ROOT", self.root):
            sample = build_audit(rows, audio)
            self.assertEqual(sample, build_audit(rows, audio))
        self.assertEqual(len({r["call_id"] for r in sample}), 30)
        self.assertNotIn("SECRET", repr(sample))
        self.assertTrue(all(not r["manual_confirmed_speaker"] for r in sample))


def segment(speaker, text, start=0, end=1):
    return {"speaker": speaker, "text": text, "start": start, "end": end}


class FrozenRoleMethodTests(unittest.TestCase):
    def test_two_categories_one_speaker_and_duplicate_cues(self):
        result = assess_opening([
            segment("speaker_01", "911"),
            segment("SPEAKER_01", "911, police fire and medical"),
            segment("SPEAKER_01", "What is the address of your emergency?"),
        ])
        self.assertEqual(result["status"], "assigned")
        self.assertEqual(result["candidate"], "SPEAKER_01")
        self.assertEqual(result["cue_counts"]["SPEAKER_01"], 2)
        self.assertFalse(result["validated"])

    def test_ambiguity_unresolved_and_unassigned(self):
        result = assess_opening([
            segment("A", "911 what is your address"),
            segment("B", "911 what is the phone number"),
            segment(None, "911 what is your address"),
        ])
        self.assertEqual(result["status"], "ambiguous")
        self.assertIsNone(result["candidate"])
        self.assertEqual(assess_opening([segment("A", "911")])["status"], "unresolved")

    def test_no_matching_across_segments(self):
        result = assess_opening([
            segment("A", "911 what is the"),
            segment("A", "address"),
        ])
        self.assertEqual(result["status"], "unresolved")

    def test_callback_and_curly_apostrophe(self):
        result = assess_opening([
            segment("A", "police fire medical"),
            segment("A", "number you’re calling from"),
        ])
        self.assertEqual(result["status"], "assigned")
        self.assertEqual(result["cue_counts"]["A"], 2)


class CallOpeningSampleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_seed_and_validation_exclusion(self):
        for number in range(1, 81):
            (self.root / f"{number}_ALIGNED.json").touch()
        excluded = {str(number) for number in range(1, 11)}
        first = sample_paths(self.root, excluded)
        second = sample_paths(self.root, excluded)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 50)
        self.assertEqual(len({call_id for call_id, _ in first}), 50)
        self.assertFalse({call_id for call_id, _ in first} & excluded)
        with self.assertRaisesRegex(ValueError, "Need 80"):
            sample_paths(self.root, excluded, sample_size=80)

    def test_boundary_original_times_and_blinding(self):
        path = self.root / "1_ALIGNED.json"
        path.write_text(json.dumps({
            "call_id": "1",
            "segments": [
                {"start": 29.5, "end": 31.7, "speaker": "SPEAKER_01", "text": "crossing"},
                {"start": 30, "end": 31, "speaker": "SPEAKER_00", "text": "after"},
                {"start": 3, "end": 4, "speaker": None, "text": "early"},
            ],
        }), encoding="utf-8")
        segments = opening_segments(path, "1")
        self.assertEqual([row["text"] for row in segments], ["early", "crossing"])
        review = format_review([("1", segments)])
        self.assertIn("[29.5 - 31.7 s] SPEAKER_01 [CROSSES 30 SECONDS]: crossing", review)
        self.assertIn("[3 - 4 s] UNASSIGNED: early", review)
        self.assertNotIn(": after", review)
        self.assertIn("Manually identified call-taker speaker: ____________________", review)
        self.assertNotIn("candidate_speaker", review)

    def test_validation_file_requires_unique_ids(self):
        path = self.root / "validation.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerows([["call_id"], ["1"], ["2"]])
        self.assertEqual(validation_call_ids(path), {"1", "2"})
        with path.open("a", encoding="utf-8") as file:
            file.write("1\n")
        with self.assertRaisesRegex(ValueError, "unique"):
            validation_call_ids(path)


if __name__ == "__main__":
    unittest.main()
