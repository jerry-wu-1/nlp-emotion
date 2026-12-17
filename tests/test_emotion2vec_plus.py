"""第二語音情緒模型資料格式與選用開關；不用下載權重。"""
import importlib.util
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


@unittest.skipUnless(importlib.util.find_spec("numpy"), "需 NumPy")
class TestModelWindow(unittest.TestCase):
    @patch("src.emotion2vec_plus.get_model")
    def test_silent_window_skips_model_without_error(self, model):
        import numpy as np
        limit = ev.MAX_ANALYZE_SECONDS * ev.SAMPLE_RATE
        samples = np.zeros(limit + 1, dtype=np.float32)
        samples[limit] = .75  # 第一個超出 30 秒的點
        for signal in (samples, np.full(16000, 1e-6, dtype=np.float32)):
            with self.subTest(length=len(signal)), \
                 patch("src.asr_sensevoice.convert_audio", return_value=signal), \
                 patch("src.emotion2vec_plus.tempfile.TemporaryDirectory") as temp:
                result = ev.predict("synthetic.wav")
                self.assertEqual(result["skip_reason"], "silent_window")
                self.assertIsNone(result["error"])
                self.assertIsNone(result["top_score"])
                self.assertEqual(result["scores"], [])
                self.assertEqual(result["truncated"], len(signal) > limit)
                self.assertEqual(result["duration_sec"], min(len(signal), limit) / ev.SAMPLE_RATE)
                temp.assert_not_called()
        model.assert_not_called()

    @patch("src.emotion2vec_plus.get_model")
    def test_last_sample_of_window_is_included(self, model):
        import numpy as np
        samples = np.zeros(ev.MAX_ANALYZE_SECONDS * ev.SAMPLE_RATE, dtype=np.float32)
        samples[-1] = .75
        model.return_value.generate.return_value = [{"labels": ["sad"], "scores": [1.0]}]
        with patch("src.asr_sensevoice.convert_audio", return_value=samples):
            result = ev.predict("synthetic.wav")
        self.assertFalse(result["truncated"])
        self.assertEqual(result["label"], "SAD")
        model.return_value.generate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
