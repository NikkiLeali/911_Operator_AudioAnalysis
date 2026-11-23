"""Signal/timestamp checks, not real-call accuracy estimates."""
import importlib.util
from pathlib import Path
import sys
import subprocess
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/qa1_audio_only"))
from signal_methods import mfcc_frames, nonspeech_intervals, spectral_subtraction
from compare import match_timeline


class AudioOnlySignalTests(unittest.TestCase):
    def test_overlapping_speech_does_not_become_noise(self):
        segments = [{"start": 1, "end": 4}, {"start": 2, "end": 3}, {"start": 5, "end": 6}]
        self.assertEqual(nonspeech_intervals(segments, 7),
                         [{"start": 0., "end": 1.}, {"start": 4., "end": 5.}, {"start": 6., "end": 7}])

    def test_reject_bad_bounds(self):
        with self.assertRaises(ValueError):
            nonspeech_intervals([{"start": 0, "end": 8}], 7)

    def test_no_noise_reference_rejects_instead_of_inventing_one(self):
        with self.assertRaises(ValueError):
            spectral_subtraction(np.zeros(8000), 8000, [])

    def test_zero_noise_reference_preserves_signal_and_length(self):
        audio = np.zeros(16000)
        t = np.arange(8000) / 8000
        audio[8000:] = .1 * np.sin(2 * np.pi * 300 * t)
        cleaned, meta = spectral_subtraction(audio, 8000, [{"start": 0, "end": .9}])
        np.testing.assert_allclose(cleaned, audio, atol=1e-12)
        self.assertEqual(meta["original_sample_count"], meta["output_sample_count"])

    def test_short_intervals_abstain_and_complete_frames_keep_time(self):
        signal = np.sin(2 * np.pi * 300 * np.arange(16000) / 16000)
        values, times = mfcc_frames(signal, .2, .22)
        self.assertEqual(values.shape, (0, 12))
        values, times = mfcc_frames(signal, .2, .3)
        self.assertEqual(values.shape, (5, 12))
        self.assertAlmostEqual(times[0, 0], .2)
        self.assertAlmostEqual(times[-1, 1], .29)
        self.assertTrue(np.all(times[:, 1] <= .3))

    def test_mfcc_excluding_c0_is_gain_invariant_and_spectrum_sensitive(self):
        # Broadband deterministic signal avoids log(0) degeneracy.
        signal = np.random.default_rng(42).normal(size=16000) * .1
        a, _ = mfcc_frames(signal, 0, 1)
        b, _ = mfcc_frames(signal * .25, 0, 1)
        np.testing.assert_allclose(a, b, atol=1e-10)
        tone = signal + .1 * np.sin(2 * np.pi * 500 * np.arange(16000) / 16000)
        c, _ = mfcc_frames(tone, 0, 1)
        self.assertGreater(np.mean(np.abs(a - c)), .01)

    def test_permuted_speaker_ids_are_not_counted_as_disagreement(self):
        a = [{"start": 0, "end": 1, "speakers": ["0"]},
             {"start": 1, "end": 2, "speakers": ["0", "1"]},
             {"start": 2, "end": 3, "speakers": ["1"]}]
        b = [{**r, "speakers": ["Y" if s == "0" else "X" for s in r["speakers"]]} for r in a]
        m = match_timeline(a, b)
        self.assertEqual(m["candidate_to_baseline"], {"X": "1", "Y": "0"})
        self.assertEqual(m["activity_disagreement_seconds"], 0)

    def test_known_boundary_change_reports_duration(self):
        a = [{"start": 0, "end": 1, "speakers": ["0"]}, {"start": 1, "end": 2, "speakers": ["1"]}]
        b = [{"start": 0, "end": 1.2, "speakers": ["0"]}, {"start": 1.2, "end": 2, "speakers": ["1"]}]
        m = match_timeline(a, b)
        self.assertAlmostEqual(m["activity_disagreement_seconds"], .2)
        self.assertFalse(m["ground_truth_comparison"])

    def test_extractor_rejects_transcript_data_read(self):
        program = "from run import install_data_guard,PROJECT; install_data_guard([]); (PROJECT/'data/forbidden_transcript.json').read_text()"
        result = subprocess.run([sys.executable, "-c", program], cwd=ROOT / "experiments/qa1_audio_only", capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("undeclared data read", result.stderr)


if __name__ == "__main__":
    unittest.main()
