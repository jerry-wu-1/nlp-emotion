"""離線測試資料格式與評測流程；不拿模擬分數當成模型效能。"""
import csv
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from eval import eval_text
from src import text_preprocess as pre, text_sentiment as sentiment


class PreprocessTests(unittest.TestCase):
    def test_empty_or_tags_only(self):
        for value in ("", "  \n", "<|zh|><|HAPPY|>\u200b", None):
            self.assertEqual(pre.normalize(value),
                             {"text_tw": "", "text_for_model": "", "is_empty": True})
            self.assertIsNone(pre.last_error())

    @patch.dict(os.environ)
    @patch.object(pre, "_converter")
    def test_both_scripts(self, converter):
        os.environ.pop("TEXT_SCRIPT", None)
        converter.side_effect = lambda cfg: MagicMock(
            convert=lambda s: s.replace("试", "試") if cfg == "s2twp" else s.replace("試", "试"))
        got = pre.normalize("  <|zh|><|Speech|>考試   OK!\n")
        self.assertEqual(got, {"text_tw": "考試 OK!", "text_for_model": "考试 OK!", "is_empty": False})
        os.environ["TEXT_SCRIPT"] = "tw"
        self.assertEqual(pre.normalize("考试")["text_for_model"], "考試")

    def test_conversion_failure_distinct_from_empty(self):
        with patch.object(pre, "_converter", side_effect=ImportError("OpenCC")), \
             self.assertLogs(pre.__name__, level="ERROR"):
            self.assertTrue(pre.normalize("測試")["is_empty"])
        self.assertIn("OpenCC", pre.last_error())
        pre.normalize("")
        self.assertIsNone(pre.last_error())


class SentimentTests(unittest.TestCase):
    def test_reversed_ids_and_sorted_output(self):
        raw = [{"label": "LABEL_2", "score": .1}, {"label": "0", "score": .7},
               {"label": "LABEL_1", "score": .2}]
        self.assertEqual(sentiment.parse_scores([raw], sentiment.MODELS["distilbert"])["positive"], .7)
        self.assertEqual(sentiment.parse_scores(raw, sentiment.MODELS["xlmr"])["negative"], .7)

    def test_invalid_scores(self):
        for raw in ([], [{"label": "positive", "score": .52}],
                    [{"label": "negative", "score": float("nan")}] * 3):
            with self.assertRaises(ValueError):
                sentiment.parse_scores(raw, sentiment.MODELS["distilbert"])

    @patch.dict(os.environ, {"TEXT_MODEL": "xlmr"})
    @patch.object(sentiment, "get_model")
    def test_no_threshold_before_fusion(self, load):
        load.return_value.return_value = [[{"label": "negative", "score": .48},
                                          {"label": "positive", "score": .32},
                                          {"label": "neutral", "score": .2}]]
        output = sentiment.predict("Good " * 900)
        self.assertIsNone(output["error"])
        self.assertEqual(output["label"], "negative")
        self.assertEqual(load.return_value.call_args.kwargs, {"truncation": True, "max_length": 512})
        self.assertEqual(output["model_name"], sentiment.MODELS["xlmr"])
        self.assertIsNone(output["truncated"])

    def test_truncation_includes_special_tokens_for_both_tokenizers(self):
        scores = {"negative": .48, "positive": .32, "neutral": .2}
        for name in ("xlmr", "distilbert"):
            for content_tokens in (509, 510, 511):
                with self.subTest(name=name, content_tokens=content_tokens), \
                     patch.object(sentiment, "get_model") as load:
                    model = load.return_value
                    model.return_value = [dict(label=k, score=v) for k, v in scores.items()]

                    def tokenize(text, *, add_special_tokens, truncation, max_length,
                                 return_overflowing_tokens, **kwargs):
                        # 固定相同短句，模擬分詞後不同長度，另加起迄符號。
                        if not truncation or not return_overflowing_tokens:
                            return {}
                        total = content_tokens + (2 if add_special_tokens else 0)
                        overflow = max(0, total - max_length)
                        if name == "xlmr":
                            return {"overflowing_tokens": [1] * overflow}
                        return {"overflow_to_sample_mapping": [0, 0] if overflow else [0]}

                    model.tokenizer.side_effect = tokenize
                    result = sentiment.classify("  測試  ", name)
                    load.assert_called_once_with(sentiment.MODELS[name])
                    model.assert_called_once_with("測試", truncation=True, max_length=512)
                    model.tokenizer.assert_called_once()
                    self.assertEqual(model.tokenizer.call_args.args, ("測試",))
                    self.assertIs(result["truncated"], content_tokens > 510)
                    self.assertIsNone(result["error"])
                    self.assertEqual(result["scores"], scores)
                    self.assertEqual(result["label"], "negative")

    @patch.object(sentiment, "get_model")
    def test_truncation_probe_failure_preserves_prediction(self, load):
        model = load.return_value
        model.return_value = [dict(label=k, score=v) for k, v in
                              (("positive", .8), ("negative", .1), ("neutral", .1))]
        model.tokenizer.side_effect = RuntimeError("sensitive/path")
        output = sentiment.classify("敏感輸入", "xlmr")
        model.assert_called_once()
        self.assertIsNone(output["truncated"])
        self.assertIsNone(output["error"])
        self.assertEqual(output["label"], "positive")
        self.assertEqual(output["scores"]["positive"], .8)
        self.assertNotIn("sensitive/path", str(output))
        self.assertNotIn("敏感輸入", str(output))

    @patch.dict(os.environ, {"TEXT_MODEL": "distilbert"})
    @patch.object(sentiment, "get_model", side_effect=RuntimeError("network unavailable"))
    def test_safe_error(self, load):
        self.assertTrue(sentiment.predict("   ")["error"])
        load.assert_not_called()
        output = sentiment.predict("今天")
        self.assertIn("network unavailable", output["error"])
        self.assertEqual(sum(output["scores"].values()), 0)

    @patch.object(sentiment, "_model", None)
    @patch.object(sentiment, "_loaded_name", None)
    @patch.dict(os.environ)
    def test_default_uses_sentencepiece(self):
        os.environ.pop("TEXT_MODEL", None)
        fake = MagicMock()
        with patch.dict(sys.modules, {"transformers": fake}):
            sentiment.get_model()
            self.assertEqual(fake.pipeline.call_args.kwargs["model"], sentiment.MODELS["xlmr"])
            self.assertFalse(fake.pipeline.call_args.kwargs["use_fast"])

    @patch.object(sentiment, "_model", None)
    @patch.object(sentiment, "_loaded_name", None)
    def test_load_once_cpu(self):
        fake = MagicMock()
        with patch.dict(sys.modules, {"transformers": fake}):
            one = sentiment.get_model("distilbert")
            self.assertIs(one, sentiment.get_model("distilbert"))
            fake.pipeline.assert_called_once()
            self.assertEqual(fake.pipeline.call_args.kwargs["device"], -1)
            self.assertTrue(fake.pipeline.call_args.kwargs["use_fast"])
            self.assertIsNone(fake.pipeline.call_args.kwargs["top_k"])


class TextEvalTests(unittest.TestCase):
    @patch.object(eval_text, "get_model")
    @patch.object(eval_text, "variants", side_effect=lambda text: {"tw": text, "cn": text})
    @patch.object(eval_text, "classify")
    def test_both_scripts_both_models(self, classify, _variants, _load):
        classify.return_value = {"label": "neutral", "error": None,
                                 "scores": {"positive": .2, "neutral": .6, "negative": .2},
                                 "latency_ms": 1}
        path = eval_text.ROOT / "data" / "text_cases.csv"
        self.assertEqual(len(eval_text.read_cases(path, True)), 3)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            out = Path(directory)
            eval_text.evaluate(eval_text.read_cases(path), out)
            for name, size in (("summary", 4), ("predictions", 240), ("errors", 160)):
                with (out / f"{name}.csv").open(encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), size)
                if name == "summary":
                    self.assertEqual({int(r["correct"]) for r in rows}, {20})
                    self.assertAlmostEqual(float(rows[0]["macro_f1"]), 1 / 6, places=5)
            self.assertEqual(classify.call_count, 240)
