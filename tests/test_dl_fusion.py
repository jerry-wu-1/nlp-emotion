"""只用合成分數與專案附帶的小型權重，無需網路、影音或基礎模型。"""
from copy import deepcopy
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from src import dl_fusion as dl


def sample():
    # 即使最高標籤為未知，保留低分情緒及未分配量。
    asr = {
        "text": "合成測試", "language": "zh", "speech_emotion": "UNKNOWN",
        "emotion_scores": {
            "HAPPY": .05, "NEUTRAL": .04, "SURPRISED": .02, "ANGRY": .01,
            "SAD": .01, "FEARFUL": .01, "DISGUSTED": .01, "OTHER": .05, "EMO_UNKNOWN": .7,
        },
    }
    ev = {
        "model": "iic/emotion2vec_plus_base",
        "scores": [
            {"label": "HAPPY", "score": .08},
            {"label": "NEUTRAL", "score": .18},
            {"label": "SURPRISED", "score": .04},
            {"label": "ANGRY", "score": .45},
            {"label": "UNKNOWN", "score": .1},
            {"label": "UNKNOWN", "score": .15},
        ],
    }
    text = {"scores": {"negative": .3, "positive": .2, "neutral": .5},
            "model_name": "cardiffnlp/twitter-xlm-roberta-base-sentiment"}
    return asr, ev, text


class FusionFeatures(TestCase):
    def test_residual_includes_unknown_and_non_emotion_vocabulary(self):
        values = dl._features(*sample())
        self.assertEqual(len(values), 11)
        expected = [.05, .06, .04, .85, .08, .22, .45, .25, .2, .5, .3]
        for actual, want in zip(values, expected):
            self.assertAlmostEqual(actual, want)

    def test_invalid_inputs_do_not_run_inference(self):
        for i, field, value in (
            (0, "text", "  "), (0, "language", "nospeech"), (0, "emotion_scores", {}),
            (1, "model", "iic/emotion2vec_plus_large"), (1, "model", "mock"),
            (1, "simulated", True), (1, "truncated", True), (1, "scores", []),
            (1, "scores", [{"label": "SAD", "score": .01}]),
            (2, "model_name", "distilbert"), (2, "error", "錯誤"),
            (2, "scores", {"positive": .8, "neutral": .1, "negative": float("nan")}),
        ):
            with self.subTest(i=i, field=field, value=value), patch.object(dl, "_predict") as predict:
                args = sample()
                args[i][field] = value
                result = dl.compare(*args)
                self.assertTrue(result["error"])
                self.assertFalse(result["models"])
                predict.assert_not_called()

    def test_missing_and_invalid_speech_scores(self):
        asr, ev, text = sample()
        self.assertTrue(dl.compare(asr, None, text)["error"])
        for val in (-.1, float("inf"), None, True, 1.1):
            with self.subTest(val=val):
                asr["emotion_scores"]["SAD"] = val
                self.assertTrue(dl.compare(asr, ev, text)["error"])

    def test_local_base_cache(self):
        for variant, accepted in (("base", True), ("large", False)):
            with self.subTest(variant=variant):
                asr, ev, text = sample()
                ev["model"] = rf"C:\cache\iic--emotion2vec_plus_{variant}\snapshots\master"
                with patch.object(dl, "_predict", return_value={}) as predict:
                    dl.compare(asr, ev, text)
                self.assertEqual(predict.called, accepted)


@skipUnless(find_spec("torch"), "推論需要 PyTorch")
class TrainedInference(TestCase):
    def test_replay_original_training_network(self):
        args = sample()
        original = deepcopy(args)
        result = dl.compare(*args)
        self.assertEqual(args, original)
        self.assertIsNone(result["error"])
        # 由第三階段原始 Network 載入完整權重，獨立計算這筆合成輸入。
        expected = {
            "F": (26, [.24729204, .53264219, .22006586]),
            "I": (17, [.23671141, .47784352, .28544506]),
            "L19": (16, [.31607518, .36520016, .31872475]),
        }
        self.assertEqual(list(result["models"]), list(expected))
        for name, (epoch, scores) in expected.items():
            pred = result["models"][name]
            self.assertEqual(pred["epoch"], epoch)
            self.assertEqual(pred["label"], "neutral")
            self.assertEqual(len(pred["scores"]), 3)
            for value, want in zip(pred["scores"], scores):
                self.assertAlmostEqual(value, want, delta=1e-6)

    def test_exact_tie_does_not_pick_first_label(self):
        import torch
        result = dl._result(torch.tensor([[1., -1., 1.]]), 1)
        self.assertEqual(result["label"], "undetermined")

    def test_corrupt_weights_do_not_replace_rule_result(self):
        dl._load.cache_clear()
        self.addCleanup(dl._load.cache_clear)
        with patch.object(dl, "_FILE") as weight, self.assertLogs(dl.__name__, level="ERROR"):
            weight.read_bytes.return_value = b"{}"
            result = dl.compare(*sample())
        self.assertTrue(result["error"])
        self.assertFalse(result["models"])
