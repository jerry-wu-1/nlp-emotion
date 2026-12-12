"""第二語音情緒模型資料格式與選用開關；不用下載權重。"""
import os
import unittest
from unittest.mock import patch

from src import emotion2vec_plus as ev


class TestEmotion2vecPlus(unittest.TestCase):
    def test_canonical_and_probability_scores(self):
        model_result = [{
            "key": "example",
            "labels": ["生气/angry", "开心/happy", "中立/neutral", "其他/unknown"],
            "scores": [0.74, 0.12, 0.09, 0.05],
        }]
        out = ev.parse_scores(model_result)
        self.assertEqual(out["label"], "ANGRY")
        self.assertAlmostEqual(out["top_score"], .74)
        self.assertEqual(out["scores"][1]["label"], "HAPPY")

    def test_official_unknown_token_is_accepted(self):
        # FunASR can emit the official ninth class as either an empty label or <unk>.
        result = ev.parse_scores([{"labels": ["生气/angry", "<unk>"], "scores": [0.92, 0.08]}])
        self.assertEqual(result["label"], "ANGRY")
        self.assertEqual(result["scores"][1]["label"], "UNKNOWN")

    def test_invalid_scores_are_not_presented_as_confidence(self):
        for payload in [
            [{"labels": ["angry"], "scores": [87.0]}],
            [{"labels": ["angry"], "scores": [0.3]}],
            [{"labels": ["angry"], "scores": [float("nan")]}],
            [{"labels": ["unknown_new_class"], "scores": [1.0]}],
            [],
        ]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                ev.parse_scores(payload)

    @patch.dict(os.environ, EMOTION2VEC_MODEL="base", EMOTION2VEC_DEVICE="cpu")
    def test_default_settings_safe_for_smaller_gpu(self):
        self.assertEqual(ev._settings(), ("iic/emotion2vec_plus_base", "cpu"))

    @patch.dict(os.environ, EMOTION2VEC_MODEL="large", EMOTION2VEC_DEVICE="cpu")
    def test_large_variant_is_explicit(self):
        self.assertEqual(ev._settings(), ("iic/emotion2vec_plus_large", "cpu"))

    @patch.dict(os.environ, EMOTION2VEC_MODEL="unsupported", EMOTION2VEC_DEVICE="cpu")
    def test_invalid_variant_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "EMOTION2VEC_MODEL"):
            ev._settings()


if __name__ == "__main__":
    unittest.main()
