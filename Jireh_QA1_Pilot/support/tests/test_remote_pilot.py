import importlib.util
from pathlib import Path
import unittest


path = Path(__file__).resolve().parents[1] / "experiments/remote_qa1/pilot.py"
spec = importlib.util.spec_from_file_location("remote_pilot", path)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class RemotePilotTests(unittest.TestCase):
    def test_joint_model_can_emit_an_unattributed_event_without_inventing_a_speaker(self):
        rows = [{"Start": 0, "End": 1, "Content": "[sound]"},
                {"Start": 1, "End": 3, "Speaker": 0, "Content": "Hello."}]
        result = pilot.canonical_vibevoice(rows)
        self.assertIsNone(result[0]["speaker"])
        self.assertEqual(result[1]["speaker"], "0")
        self.assertEqual(result[0]["text"], "[sound]")

    def test_joint_model_invalid_timing_is_not_silently_used(self):
        with self.assertRaises(ValueError):
            pilot.canonical_vibevoice([{"Start": 10, "End": 500, "Content": "invalid"}])

    def test_generated_rewrite_cannot_change_the_source_words_or_times(self):
        rows = [{"text": "I", "speaker": "a", "start": 0, "end": 1},
                {"text": "need", "speaker": "a", "start": 1, "end": 2},
                {"text": "help.", "speaker": "a", "start": 2, "end": 3}]
        result, _ = pilot.transfer_exact_words(rows, "<speaker:2> I want help. [eod] invented", {"1": "a", "2": "b"})
        self.assertEqual([r["text"] for r in result], [r["text"] for r in rows])
        self.assertEqual([(r["start"], r["end"]) for r in result], [(r["start"], r["end"]) for r in rows])
        self.assertIsNone(result[1]["llm_speaker"])
        self.assertEqual(result[0]["llm_speaker"], "b")
        self.assertEqual(rows[0]["speaker"], "a")

    def test_unknown_generated_speaker_abstains(self):
        rows = [{"text": "Hello.", "speaker": "a"}]
        result, _ = pilot.transfer_exact_words(rows, "<speaker:99> Hello.", {"1": "a", "2": "b"})
        self.assertIsNone(result[0]["llm_speaker"])
        self.assertEqual(result[0]["llm_alignment_status"], "invalid_speaker_label")

    def test_repeated_words_retain_separate_labels_and_eod_is_respected(self):
        rows = [{"text": "Me.", "speaker": "a"} for _ in range(3)]
        result, _ = pilot.transfer_exact_words(rows, "<speaker:1> Me. <speaker:2> Me. Me. [eod] <speaker:1> Me.", {"1": "a", "2": "b"})
        self.assertEqual([r["llm_speaker"] for r in result], ["a", "b", "b"])

    def test_input_imputations_are_audited_and_do_not_mutate_acoustic_labels(self):
        rows = [{"text": "Hello.", "speaker": "a", "start": 0, "end": 1},
                {"text": "Hi.", "speaker": None, "dominant_speaker": "b", "start": 1, "end": 2},
                {"text": "Help.", "speaker": "b", "start": 2, "end": 3}]
        prompt, mapping, imputed = pilot.contextual_input(rows)
        self.assertEqual(prompt, "<speaker:1> Hello. <speaker:2> Hi. Help.")
        self.assertEqual(mapping, {"1": "a", "2": "b"})
        self.assertEqual(imputed[0]["word_index"], 1)
        self.assertIsNone(rows[1]["speaker"])


if __name__ == "__main__":
    unittest.main()
