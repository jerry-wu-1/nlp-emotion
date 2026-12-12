import os
import unittest
from unittest.mock import patch

from src import contracts as c
from src.pipeline import analyze, analyze_text


class PipelineTest(unittest.TestCase):
    @patch.dict(os.environ, MOCK_ASR="1", MOCK_TEXT="1", MOCK_FUSION="0", EMOTION2VEC_ENABLED="1")
    def test_rules_and_contracts(self):
        for sample, rule in zip(("happy", "sad", "flat", "sarcasm", "bitter", "silence"),
                                ("R1", "R1", "R2", "R3", "R4", "R0")):
            with self.subTest(sample=sample):
                result = analyze(sample + ".wav")
                self.assertEqual(result["fusion"]["rule_id"], rule)
                self.assertEqual(result["mode"], dict(asr="mock", text="mock", fusion="real"))
                self.assertEqual(result.keys(), c.PipelineResult.__required_keys__)
                for key, fmt in [("asr", c.ASRResult), ("text_pre", c.TextPre),
                                 ("text_sentiment", c.TextSentiment), ("fusion", c.FusionResult)]:
                    self.assertEqual(result[key].keys(), fmt.__required_keys__)
                self.assertTrue(all(v >= 0 for v in result["timing_ms"].values()))
                self.assertEqual(result["timing_ms"]["emotion2vec"], 0)

    @patch.dict(os.environ, MOCK_ASR="0", MOCK_TEXT="0", MOCK_FUSION="0")
    def test_missing_audio_skips_model(self):
        with patch("src.text_sentiment.predict") as predict:
            out = analyze("not-a-file-test.wav")
        self.assertTrue(out["asr"]["error"])
        self.assertTrue(out["text_pre"]["is_empty"])
        self.assertEqual(out["fusion"]["rule_id"], "R0")
        predict.assert_not_called()

    @patch.dict(os.environ, MOCK_ASR="1", MOCK_TEXT="0", MOCK_FUSION="0")
    def test_independent_switches(self):
        with patch("src.text_preprocess.normalize", side_effect=c.mock_normalize), \
             patch("src.text_sentiment.predict", side_effect=c.mock_predict) as predict:
            out = analyze("happy.wav")
        predict.assert_called_once_with(c.MOCK_ASR["happy"]["text"])
        self.assertEqual(out["mode"]["text"], "real")
        self.assertEqual(out["fusion"]["rule_id"], "R1")

    @patch.dict(os.environ, EMOTION2VEC_ENABLED="1", EMOTION2VEC_FUSION="consensus",
                MOCK_ASR="0", MOCK_TEXT="1", MOCK_FUSION="0")
    def test_emotion2vec_disagreement_abstains_without_changing_baseline(self):
        from src.emotion2vec_plus import empty_result
        with patch("src.asr_sensevoice.transcribe", return_value=c.MOCK_ASR["happy"]), \
             patch("src.emotion2vec_plus.predict") as predict:
            ev = empty_result()
            ev.update({"label": "SAD", "top_score": 0.8,
                       "scores": [{"label": "SAD", "score": 0.8, "raw_label": "sad"}]})
            predict.return_value = ev
            output = analyze("voice.wav")
        self.assertEqual(output["fusion"]["rule_id"], "R1")
        self.assertEqual(output["emotion2vec"]["agreement"], "disagree")
        self.assertEqual(output["fusion_dual"]["rule_id"], "R0")

    @patch.dict(os.environ, MOCK_ASR="0", MOCK_TEXT="1", MOCK_FUSION="0")
    def test_emotion2vec_time_is_separate_from_rule_evaluation(self):
        from src.fusion import fuse

        # 假時鐘只在受測的步驟前進，不依賴系統速度或讀取時鐘的次數。
        def timed_fuse(asr, sentiment):
            nonlocal elapsed_ms
            elapsed_ms += 2
            return fuse(asr, sentiment)

        def predict(*args, **kwargs):
            nonlocal elapsed_ms
            elapsed_ms += 850
            if failed:
                raise RuntimeError("offline test")
            return {"label": "SAD", "error": None}

        for enabled, mode, failed, fusion_ms in (
            ("0", "compare", False, 2),
            ("1", "compare", False, 2),
            ("1", "consensus", False, 4),
            ("1", "compare", True, 2),
        ):
            elapsed_ms = 0
            with self.subTest(enabled=enabled, mode=mode, failed=failed), \
                 patch.dict(os.environ, EMOTION2VEC_ENABLED=enabled, EMOTION2VEC_FUSION=mode), \
                 patch("src.asr_sensevoice.transcribe", return_value=c.MOCK_ASR["happy"]), \
                 patch("src.emotion2vec_plus.predict", side_effect=predict), \
                 patch("src.fusion.fuse", side_effect=timed_fuse), \
                 patch("src.pipeline.time.perf_counter", side_effect=lambda: elapsed_ms / 1000), \
                 patch("src.pipeline.log"):
                result = analyze("voice.wav")
                timing = result["timing_ms"]
                self.assertEqual(timing["emotion2vec"], 850 if enabled == "1" else 0)
                self.assertEqual(timing["fusion"], fusion_ms)
                self.assertEqual(timing["total"], timing["emotion2vec"] + fusion_ms)
                self.assertEqual(result["fusion"]["rule_id"], "R1")

    def test_empty_and_silence(self):
        pre, scores = analyze_text("   ", mock=True)
        self.assertTrue(pre["is_empty"])
        self.assertEqual(sum(scores["scores"].values()), 0)
        with patch.dict(os.environ, MOCK_ASR="1", MOCK_TEXT="1", MOCK_FUSION="1"):
            self.assertEqual(analyze("flat.wav")["fusion"]["rule_id"], "MOCK")
            self.assertEqual(analyze("silence.wav")["fusion"]["verdict"], "UNDETERMINED")

    def test_invalid_script_setting(self):
        with patch.dict(os.environ, TEXT_SCRIPT="bad"):
            with self.assertLogs("src.text_preprocess", level="ERROR"):
                pre, scores = analyze_text("", mock=False)
        self.assertTrue(pre["is_empty"])
        self.assertIn("TEXT_SCRIPT", scores["error"])
