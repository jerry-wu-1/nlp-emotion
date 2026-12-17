"""加權融合的離線驗證，不載入模型或音檔。"""
from copy import deepcopy
import os
from unittest import TestCase
from unittest.mock import patch

from src import contracts as c
from src.fusion import fuse, weight_sweep, weighted_fusion
from src.pipeline import analyze


def voice(**scores):
    return {"label": max(scores, key=scores.get), "error": None,
            "scores": [{"label": tag, "score": value} for tag, value in scores.items()]}


class WeightedFusionTests(TestCase):
    def setUp(self):
        self.asr = c.mock_transcribe("sarcasm.wav")
        self.text = c.mock_predict(self.asr["text"])

    def test_group_known_classes_before_weighting_without_mutation(self):
        ev = voice(HAPPY=.08, SURPRISED=.04, NEUTRAL=.12, SAD=.24, ANGRY=.32, UNKNOWN=.20)
        original = deepcopy((self.asr, self.text, ev))
        decision, info = weighted_fusion(self.asr, self.text, ev)
        self.assertEqual((self.asr, self.text, ev), original)
        self.assertEqual(info["fallback"], "")
        self.assertEqual(info["sense_weight"], .4)
        self.assertEqual(info["polarity"], "negative")
        for key, expected in {"positive": .06, "neutral": .12, "negative": .82}.items():
            self.assertAlmostEqual(info["scores"][key], expected)
        self.assertEqual(decision["rule_id"], "R3")
        self.assertEqual(decision["confidence"], .8)

    def test_endpoints_tie_and_text_threshold(self):
        ev = voice(HAPPY=1)
        for weight, expected in ((0, "R1"), (.5, "R0"), (1, "R3")):
            decision, info = weighted_fusion(self.asr, self.text, ev, weight)
            self.assertEqual(decision["rule_id"], expected)
            self.assertEqual(info["fallback"], "")
            self.assertEqual(info["scores"]["negative"], weight)
            if weight == .5:
                self.assertEqual(info["polarity"], "unknown")
                self.assertEqual(decision["sub_type"], "WEIGHTED_TIE")
        neg = c.mock_predict("難過")
        self.assertEqual(weighted_fusion(self.asr, neg, ev, 0)[0]["rule_id"], "R4")
        neg["scores"] = {"positive": .25, "negative": .59, "neutral": .16}
        decision, _ = weighted_fusion(self.asr, neg, ev, 0)
        self.assertEqual(decision["rule_id"], "R2")
        self.assertEqual(decision["text_polarity"], "neutral")
        self.assertEqual(decision["confidence"], .59)

    def test_sweep_matches_existing_rule_for_each_slider_value(self):
        for ev in (voice(HAPPY=1), voice(HAPPY=.80, ANGRY=.05, NEUTRAL=.15),
                   voice(UNKNOWN=1), None):
            points = weight_sweep(self.asr, self.text, ev)
            self.assertEqual(len(points), 101)
            for i, result in enumerate(points):
                self.assertEqual(result, weighted_fusion(self.asr, self.text, ev, i / 100))

    def test_silent_leading_window_never_votes(self):
        ev = {**voice(HAPPY=1), "skip_reason": "silent_window", "truncated": True}
        decision, weighted = weighted_fusion(self.asr, self.text, ev, 0)
        self.assertEqual(decision, fuse(self.asr, self.text))
        self.assertEqual(weighted["fallback_code"], "silent_window")
        self.assertIn("前 30 秒", weighted["fallback"])
        self.assertEqual(weighted["scores"], {})

    def test_invalid_weights(self):
        for value in (-.01, 1.01, float("nan"), float("inf"), None, True, "0.5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                weighted_fusion(self.asr, self.text, voice(HAPPY=1), value)

    def test_fallback(self):
        for ev in (None, {}, {"error": "failed"}, voice(UNKNOWN=1), voice(HAPPY=0),
                   voice(HAPPY=float("nan")), voice(HAPPY=-.1), voice(HAPPY=1.1)):
            with self.subTest(ev=ev):
                decision, info = weighted_fusion(self.asr, self.text, ev)
                self.assertEqual(decision, fuse(self.asr, self.text))
                self.assertTrue(info["fallback"])
                self.assertEqual(info["scores"], {})
        for asr in (c.MOCK_ASR["silence"], dict(self.asr, speech_emotion="UNKNOWN"),
                    dict(self.asr, error="failed")):
            decision, info = weighted_fusion(asr, self.text, voice(HAPPY=1))
            self.assertEqual(decision, fuse(asr, self.text))
            self.assertTrue(info["fallback"])


@patch.dict(os.environ, MOCK_ASR="0", MOCK_TEXT="1", MOCK_FUSION="0",
            EMOTION2VEC_ENABLED="1", EMOTION2VEC_FUSION="consensus")
class WeightedPipelineTests(TestCase):
    @patch("src.asr_sensevoice.transcribe", return_value=c.MOCK_ASR["sarcasm"])
    @patch("src.emotion2vec_plus.predict", return_value=voice(HAPPY=1))
    def test_explicit_strategy_overrides_legacy_setting_per_request(self, predict, transcribe):
        weighted = analyze("a.wav", strategy="weighted")
        self.assertEqual(weighted["fusion"]["rule_id"], "R3")
        self.assertEqual(weighted["fusion_dual"]["rule_id"], "R1")
        self.assertNotIn("agreement", predict.return_value)
        self.assertIs(transcribe.call_args.args[0], predict.call_args.args[0])
        self.assertNotIn("fusion_dual", analyze("a.wav", strategy="compare"))
        self.assertEqual(analyze("a.wav")["fusion_dual"]["rule_id"], "R0")

    @patch("src.asr_sensevoice.transcribe", return_value=c.MOCK_ASR["happy"])
    @patch("src.emotion2vec_plus.predict", side_effect=RuntimeError("failed"))
    def test_unavailable_second_model_keeps_original(self, predict, transcribe):
        for enabled in ("0", "1"):
            with patch.dict(os.environ, EMOTION2VEC_ENABLED=enabled), patch("src.pipeline.log"):
                payload = analyze("a.wav", strategy="weighted")
                self.assertEqual(payload["fusion_dual"], payload["fusion"])
                self.assertTrue(payload["weighted"]["fallback"])
                self.assertEqual(predict.call_count, int(enabled))

    @patch.dict(os.environ, MOCK_ASR="1", EMOTION2VEC_ENABLED="0")
    @patch("src.emotion2vec_plus.predict")
    def test_mock_scores_are_opt_in_and_labeled(self, predict):
        for weight, rule in ((0, "R1"), (.4, "R1"), (1, "R3")):
            payload = analyze("sarcasm.wav", strategy="weighted", sense_weight=weight)
            self.assertTrue(payload["emotion2vec"]["simulated"])
            self.assertEqual(payload["fusion_dual"]["rule_id"], rule)
            self.assertEqual(payload["timing_ms"]["emotion2vec"], 0)
        self.assertNotIn("emotion2vec", analyze("sarcasm.wav"))
        self.assertNotIn("emotion2vec", analyze("silence.wav", strategy="weighted"))
        predict.assert_not_called()
