import copy
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from acoustic_pilot import (acoustic_frames, assign_words, complete_timeline,
                            conversation_events, egemaps_category, native_diagnostics, pitch_dynamics,
                            summarize_egemaps, summarize_frames, supported_words,
                            timing_summary)


def segment(start, end, speaker):
    return {"start": start, "end": end, "speaker": speaker}


class TimelineTests(unittest.TestCase):
    def test_duplicate_intervals_do_not_double_count_activity(self):
        timeline = complete_timeline([segment(1, 4, "a"), segment(2, 3, "a"), segment(3, 5, "b")],
                                     [{"part": 1, "start": 0, "end": 6}], 6)
        call, _ = timing_summary(timeline, conversation_events(timeline))
        self.assertEqual(call["speech_union_seconds"], 4)
        self.assertEqual(call["exclusive_speech_seconds"], 3)
        self.assertEqual(call["overlap_seconds"], 1)
        self.assertEqual(call["boundary_no_speech_seconds"], 2)
        self.assertEqual(call["internal_no_speech_count"], 0)
        self.assertEqual(sum(s["end"] - s["start"] for s in timeline), 6)

    def test_overlap_transfer_has_negative_gap(self):
        timeline = complete_timeline([segment(0, 2, "a"), segment(1, 3, "b"), segment(4, 5, "a")],
                                     [{"part": 1, "start": 0, "end": 5}], 5)
        events = conversation_events(timeline)
        transfers = [e for e in events if e["event"] == "floor_transfer"]
        self.assertEqual([e["signed_gap_seconds"] for e in transfers], [-1, 1])
        self.assertEqual(transfers[0]["to_speaker"], "b")

    def test_brief_overlap_return_is_not_a_floor_transfer(self):
        timeline = complete_timeline([segment(0, 5, "a"), segment(1, 2, "b")],
                                     [{"part": 1, "start": 0, "end": 5}], 5)
        events = conversation_events(timeline)
        self.assertEqual([e["event"] for e in events], ["overlap"])
        self.assertEqual(events[0]["onset_speaker"], "b")

    def test_recording_parts_do_not_make_response_gaps(self):
        timeline = complete_timeline([segment(0, 1, "a"), segment(4, 5, "b")],
                                     [{"part": 1, "start": 0, "end": 2}, {"part": 2, "start": 3, "end": 5}], 5)
        events = conversation_events(timeline)
        self.assertFalse(any(e["event"] == "floor_transfer" for e in events))
        self.assertFalse(any(e.get("internal") for e in events))
        call, _ = timing_summary(timeline, events)
        self.assertEqual(call["analyzable_seconds"], 4)

    def test_out_of_bounds_and_overlapping_parts_are_rejected(self):
        with self.assertRaises(ValueError):
            complete_timeline([segment(-1, 1, "a")], [{"part": 1, "start": 0, "end": 2}], 2)
        with self.assertRaises(ValueError):
            complete_timeline([], [{"part": 1, "start": 0, "end": 2}, {"part": 2, "start": 1, "end": 3}], 3)


class AlignmentTests(unittest.TestCase):
    def test_original_fields_survive_and_overlap_abstains(self):
        original = [{"text": "test", "start": .5, "end": 1.5, "speaker": "old", "unit": "word",
                     "part": 1, "probability": .9, "custom_nested": {"keep": True}}]
        before = copy.deepcopy(original)
        timeline = complete_timeline([segment(0, 2, "a"), segment(1, 2, "b")],
                                     [{"part": 1, "start": 0, "end": 2}], 2)
        new = assign_words(original, timeline)
        self.assertEqual(original, before)
        self.assertTrue(all(new[0][k] == v for k, v in original[0].items()))
        self.assertIsNone(new[0]["nemotron_assignment"]["speaker"])
        self.assertEqual(new[0]["nemotron_assignment"]["status"], "simultaneous_speech")

    def test_low_coverage_and_zero_duration_are_unknown(self):
        words = [{"start": 0, "end": 1}, {"start": 1, "end": 1}]
        timeline = complete_timeline([segment(.5, 2, "a")], [{"part": 1, "start": 0, "end": 2}], 2)
        out = assign_words(words, timeline)
        self.assertEqual(out[0]["nemotron_assignment"]["status"], "low_coverage")
        self.assertEqual(out[1]["nemotron_assignment"]["status"], "invalid_duration")

    def test_word_rate_does_not_count_words_crossing_interval_edge(self):
        words = [{"unit": "word", "start": a, "end": b, "nemotron_assignment": {"speaker": "a"}}
                 for a, b in [(0, .2), (.4, .6), (.9, 1.1)]]
        self.assertEqual(len(supported_words(words, "a", .1, 1)), 1)


class AcousticTests(unittest.TestCase):
    def test_slope_does_not_bridge_voicing_gaps_or_octave_jumps(self):
        _, slope, jumps = pitch_dynamics(np.array([100, 100, 0, 200, 200, 400, 400.0]), .01)
        self.assertTrue(np.isnan(slope[3]))
        self.assertTrue(np.isnan(slope[5]))
        self.assertEqual(jumps, 1)
        self.assertEqual(slope[1], 0)

    def test_known_pitch_level_and_original_time_offsets(self):
        rate = 8000
        t = np.arange(4 * rate) / rate
        audio = .1 * np.sin(2 * np.pi * np.where(t < 2, 200, 300) * t)
        span = {"start": 2, "end": 4, "speakers": ["b"], "part": 1, "interval_id": 8}
        frames, quality = acoustic_frames(audio, rate, span)
        row = summarize_frames(frames)
        self.assertAlmostEqual(row["f0_hz_median"], 300, delta=2)
        self.assertAlmostEqual(row["rms_dbfs_median"], -23.0103, delta=.2)
        self.assertTrue(all(2.04 <= f["time_seconds"] <= 3.96 for f in frames))
        self.assertEqual(quality["status"], "extracted")

    def test_silent_and_short_intervals_do_not_invent_pitch(self):
        span = {"start": 0, "end": 1, "speakers": ["a"], "part": 1, "interval_id": 0}
        frames, _ = acoustic_frames(np.zeros(8000), 8000, span)
        row = summarize_frames(frames)
        self.assertIsNone(row["f0_hz_median"])
        self.assertIsNone(row["hnr_db_median"])
        frames, quality = acoustic_frames(np.zeros(8000), 8000, {**span, "end": .2})
        self.assertEqual(frames, [])
        self.assertEqual(quality["status"], "too_short_after_margin")

    def test_egemaps_aggregation_excludes_invalid_segments_and_preserves_missing(self):
        rows = [{"speaker": "a", "eligible_for_summary": ok, "x": v, "y": None}
                for ok, v in [(True, 1), (True, 5), (False, 100)]]
        output = summarize_egemaps(rows, ["x", "y"], ["a", "b"])
        self.assertEqual(output[0]["segment_median__x"], 3)
        self.assertEqual(output[0]["valid_segments__y"], 0)
        self.assertIsNone(output[0]["segment_median__y"])
        self.assertIsNone(output[1]["segment_median__x"])

    def test_narrowband_features_are_flagged(self):
        self.assertEqual(egemaps_category("hammarbergIndexV_sma3_amean", 8000), "bandwidth_sensitive_exploratory")
        self.assertEqual(egemaps_category("F3frequency_sma3nz_amean", 8000), "bandwidth_sensitive_exploratory")
        self.assertEqual(egemaps_category("jitterLocal_sma3nz_amean", 8000), "voice_quality_exploratory")

    def test_native_warnings_are_retained_and_unknown_diagnostics_fail(self):
        known = "(WRN) destination levels are full but no other component performed any work either: egemapsv02_smoE. Processing will possibly be incomplete."
        diagnostic = native_diagnostics(known)
        self.assertEqual(diagnostic["native_warnings"], [known])
        self.assertTrue(diagnostic["native_diagnostics_allow_exploratory_summary"])
        self.assertFalse(native_diagnostics(known + "\n(ERR) missing input")["native_diagnostics_allow_exploratory_summary"])
        self.assertFalse(native_diagnostics("(WRN) unexpected component failure")["native_diagnostics_allow_exploratory_summary"])

    @unittest.skipUnless(importlib.util.find_spec("opensmile"), "openSMILE is in the isolated feature environment")
    def test_standard_extractor_produces_88_functionals(self):
        import opensmile
        smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                feature_level=opensmile.FeatureLevel.Functionals)
        t = np.arange(32000) / 16000
        result = smile.process_signal((.1 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), 16000)
        self.assertEqual(result.shape, (1, 88))
        self.assertTrue(np.isfinite(result.to_numpy()).all())


if __name__ == "__main__":
    unittest.main()
