"""Synthetic and toy data only. The recorded 911 calls are never needed here."""
import base64
import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "notebooks/call_profiles"), str(ROOT / "src")]
import profiles as cp
import synthetic


class ProfileTests(unittest.TestCase):
    def test_matching_requires_every_item_and_a_known_type(self):
        ids = ["a", "b", "c", "d", "e"]
        calls = pd.DataFrame({"operator_id": ["X", "X", "Y", "Z", "Z"]}, index=ids)
        qa = pd.DataFrame("YES", index=ids, columns=cp.ITEMS)
        qa["percent"] = [99, 100, 100, 97.9, 100]
        qa["call_type"] = ["A", "A", "", "A", "A"]
        qa.loc["e", cp.ITEMS[-1]] = "NO"
        z = pd.DataFrame({"pitch": [0, 3, 0, 4, 5], "jitter": [0, 4, 1, 0, 0]}, index=ids)
        pairs = cp.matched_pairs(calls, qa, z)
        self.assertEqual(cp.summary(pairs).Pairs.tolist(), [1, 2, 1, 0])
        self.assertEqual(pairs.loc[pairs.same, "distance"].item(), 5)
        self.assertEqual(cp.type_check(pairs)["Shared types"], 0)

    def test_team_qa_columns_and_exact_scores(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "qa_data.csv"
            row = {f"q4_{i}_answer": "Yes" for i in range(1, 8)}
            row.update(call_id="1", points_earned=98, points_possible=99,
                       total_score_pct=99, call_type=" example ", evaluator="unused")
            pd.DataFrame([row]).to_csv(path, index=False)
            result = cp.read_qa(path, ["1"])
            self.assertAlmostEqual(result.at["1", "percent"], 100 * 98 / 99)
            self.assertEqual(result.at["1", "call_type"], "EXAMPLE")
            self.assertNotIn("evaluator", result)

    def test_screen_preserves_priority_and_families(self):
        frame = pd.DataFrame(np.random.default_rng(3).normal(size=(90, 16)), columns=cp.CANDIDATES)
        first, second, third = cp.FAMILIES["Pitch"][:3]
        loudness = cp.FAMILIES["Loudness"][0]
        frame[second] = -frame[first]
        frame[loudness] = frame[first]
        # Unchanged ranks but a single extreme value breaks the linear relationship.
        frame[third] = frame[first]
        frame.loc[frame[first].idxmax(), third] = 1000
        audit = cp.select_features(frame)
        self.assertEqual(audit.at[second, "represented_by"], first)
        self.assertTrue(audit.loc[[first, third, loudness], "keep"].all())

    def test_synthetic_tracks_and_published_distances(self):
        cases = synthetic.recordings()
        self.assertEqual([c["id"] for c in cases],
                         ["baseline", "unexplained", "explained", "interruptions"])
        for case in cases:
            self.assertEqual(set(case), {"id", "label", "seconds", "jumps", "turns",
                                         "operator", "call"})
            for track in ("call", "operator"):
                audio = sf.info(io.BytesIO(base64.b64decode(case[track], validate=True)))
                self.assertEqual((audio.format, audio.channels, audio.samplerate),
                                 ("FLAC", 1, 8000))
                self.assertEqual(audio.frames, round(case["seconds"] * 8000))
            self.assertTrue(all(0 <= a < b <= case["seconds"] for a, b in case["turns"]))
        distances = synthetic.baseline_distances(synthetic.extract(), synthetic.saved_reference())
        np.testing.assert_allclose(distances, [0., 0.165, 0.402, 0.740], atol=.0005)


if __name__ == "__main__":
    unittest.main()
