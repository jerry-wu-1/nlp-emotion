"""離線測試融合規則和評測資料。"""

import unittest

from eval.run_eval import ROOT, load_cases, predict_case
from src.fusion import fuse, fuse_at_threshold


def asr(emotion="HAPPY"):
    return {"speech_emotion": emotion, "text": "測試", "language": "zh", "error": None}


def text(label="positive", score=.9):
    scores = {k: (1 - score) / 2 for k in ("positive", "negative", "neutral")}
    scores[label] = score
    return {"scores": scores, "label": label, "error": None}


class FusionTests(unittest.TestCase):
    def test_r0_missing_or_error(self):
        for bad in (None, asr("UNKNOWN"), asr("other"), dict(asr(), text="  "),
                    dict(asr(), language="nospeech"), dict(asr(), error="ASR")):
            self.assertEqual(fuse(bad, text())["rule_id"], "R0")
        for bad in (None, {}, dict(text(), error="text"), text(score=float("nan")),
                    text(score=1.1), text(score=0)):
            self.assertEqual(fuse(asr(), bad)["verdict"], "UNDETERMINED")

    def test_r1_consistent(self):
        self.assertEqual(fuse(asr(), text())["rule_id"], "R1")
        for emo in ("SAD", "ANGRY", "FEARFUL", "DISGUSTED"):
            self.assertEqual(fuse(asr(emo), text("negative"))["verdict"], "CONSISTENT")

    def test_r2_neutral(self):
        for emo in ("SURPRISED", "NEUTRAL"):
            self.assertEqual(fuse(asr(emo), text("neutral"))["sub_type"], "BOTH_NEUTRAL")
            self.assertEqual(fuse(asr(emo), text())["rule_id"], "R2")
        self.assertEqual(fuse(asr(), text("neutral"))["sub_type"], "ONE_NEUTRAL")

    def test_r3_r4_conflict(self):
        self.assertEqual(fuse(asr("ANGRY"), text())["sub_type"], "SARCASM_SUSPECTED")
        self.assertEqual(fuse(asr(), text("negative"))["sub_type"], "BITTER_LAUGH")

    def test_cutoff_and_unchanged_input(self):
        t = text(score=.6)
        self.assertEqual(fuse(asr("ANGRY"), t)["rule_id"], "R3")
        self.assertEqual(fuse_at_threshold(asr("ANGRY"), t, .7)["rule_id"], "R2")
        self.assertEqual(t["label"], "positive")
        below = fuse(asr("ANGRY"), text(score=.59))
        self.assertEqual(below["text_polarity"], "neutral")
        self.assertAlmostEqual(below["confidence"], .59)

    def test_recording_plan(self):
        rows = load_cases(ROOT / "data/eval_set.csv")
        self.assertEqual(len(rows), 40)
        for speaker in "ABCD":
            items = [r for r in rows if r["speaker"] == speaker]
            self.assertEqual(len(items), 10)
            self.assertEqual(len({r["expected_verdict"] for r in items}), 4)

    def test_evaluation_rejects_mock_and_model_error(self):
        a = asr("SAD")
        b = dict(text(score=.65), model_name="test")
        mode = dict.fromkeys(("asr", "text", "fusion"), "real")
        output = dict(asr=a, text_sentiment=b, fusion=fuse(a, b), mode=mode)
        case = {"filename": "test.wav"}
        row = predict_case(case, output, .7)
        self.assertEqual((row["rule"], row["alt_rule"]), ("R3", "R2"))
        with self.assertRaises(ValueError):
            predict_case(case, dict(output, mode=dict(mode, fusion="mock")), .7)
        with self.assertRaises(ValueError):
            predict_case(case, dict(output, asr=dict(a, error="no model")), .7)


if __name__ == "__main__":
    unittest.main()
