"""小型合成 CSV 驗證。全程不呼叫真實模型，也不讀專案評測輸出。"""
import csv
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from eval.metrics import dashboard_data
from eval.run_eval import main, predict_case
from src.contracts import VERDICTS
from src.evaluation_ui import render_evaluation
from src.fusion import fuse
from src.text_sentiment import MODELS


class DashboardTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, directory, rows):
        path = self.root / directory / "predictions.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def test_audio_thresholds_conflict_and_weighted_counts(self):
        actual = [*VERDICTS, "CONFLICT", "NEUTRAL_FLAT"]
        predicted = [*VERDICTS, "NEUTRAL_FLAT", "CONFLICT"]
        rows = [dict(filename=f"private-{i}", transcript="private-text",
                     expected_verdict=a, verdict=p, alt_verdict="UNDETERMINED",
                     threshold=.6, alt_threshold=.8, sense_weight=.35,
                     weighted_verdict=a, weighted_fallback=int(i == 0),
                     emotion2vec_truncated=int(i < 2))
                for i, (a, p) in enumerate(zip(actual, predicted))]
        self.write("eval/results", rows)
        data = dashboard_data(self.root)
        self.assertNotIn("private", str(data))
        base, alt, weighted = data["audio"]["rows"]
        self.assertEqual((base["n"], base["accuracy"], base["macro_f1"]), (6, 4 / 6, .75))
        self.assertEqual((base["tp"], base["fp"], base["fn"]), (1, 1, 1))
        self.assertEqual([base[k] for k in ("precision", "recall", "f1")], [.5] * 3)
        self.assertEqual(base["matrix"][2], [0, 1, 1, 0])
        self.assertEqual((alt["threshold"], alt["undetermined"], alt["precision"]), (.8, 6, 0))
        self.assertEqual((weighted["accuracy"], weighted["sense_weight"]), (1, .35))
        self.assertEqual((weighted["fallback"], weighted["truncated"]), (1, 2))

    def test_render_aggregate_only_and_refresh(self):
        empty = render_evaluation(self.root)
        self.assertIn("尚無錄音評測結果", empty)
        row = dict(filename="private.wav", transcript="private", expected_verdict="CONFLICT",
                   verdict="CONFLICT", alt_verdict="NEUTRAL_FLAT", weighted_verdict="CONFLICT",
                   sense_weight=.125, weighted_fallback=0, emotion2vec_truncated=1)
        self.write("eval/results", [row])
        html = render_evaluation(self.root)
        self.assertNotIn("private", html)
        self.assertIn("12.5% / 87.5%", html)
        self.assertIn("截短 1 筆", html)
        self.assertIn("誤報 FP", html)
        self.assertEqual(html.count('class="matrix"'), 3)
        self.write("eval/results", [dict(row, expected_verdict="private")])
        invalid = render_evaluation(self.root)
        self.assertIn("格式有誤", invalid)
        self.assertNotIn("private", invalid)
        self.assertNotIn('class="matrix"', invalid)

    def test_missing_legacy_and_malformed_data(self):
        self.assertEqual(dashboard_data(self.root)["audio"]["status"], "missing")
        row = dict(filename="private.wav", expected_verdict="CONFLICT",
                   verdict="CONFLICT", alt_verdict="NEUTRAL_FLAT")
        self.write("eval/results", [row])
        data = dashboard_data(self.root)["audio"]
        self.assertEqual([r["threshold"] for r in data["rows"]], [None, None])
        for invalid in ([row, row], [dict(row, verdict="private")], [dict(row, filename="")],
                        [dict(row, weighted_verdict="CONFLICT")], [dict(row, threshold="nan")]):
            self.write("eval/results", invalid)
            result = dashboard_data(self.root)["audio"]
            self.assertEqual(result, {"status": "invalid", "source": "local", "rows": []})

    def test_text_group_alignment_and_source(self):
        rows = [dict(id=label, model=model, script=script, expected=label,
                     predicted="positive", text="private")
                for model in MODELS.values() for script in ("tw", "cn")
                for label in ("positive", "negative", "neutral")]
        self.write("report/benchmarks", rows)
        data = dashboard_data(self.root)["text"]
        self.assertEqual(data["source"], "benchmark")
        report = render_evaluation(self.root)
        self.assertIn("專案基準", report)
        self.assertNotIn("private", report)
        self.assertIn("33.3%", report)
        self.assertEqual(len(data["rows"]), 4)
        self.assertNotIn("private", str(data))
        for row in data["rows"]:
            self.assertEqual((row["n"], row["accuracy"], row["errors"]), (3, 1 / 3, 2))
            self.assertAlmostEqual(row["macro_f1"], 1 / 6)
        for invalid in (rows[1:], rows + rows[:1], [dict(rows[0], model="private"), *rows[1:]]):
            self.write("eval/text_results", invalid)
            result = dashboard_data(self.root)["text"]
            self.assertEqual(result, {"status": "invalid", "source": "local", "rows": []})

    def test_batch_preserves_baseline_and_rejects_fusion_failures(self):
        asr = dict(text="test", language="zh", speech_emotion="ANGRY", error=None)
        text = dict(label="positive", scores=dict(positive=.65, neutral=.2, negative=.15),
                    model_name="test", error=None)
        output = dict(asr=asr, text_sentiment=text, fusion=fuse(asr, text),
                      fusion_dual=fuse(dict(asr, speech_emotion="HAPPY"), text),
                      mode=dict.fromkeys(("asr", "text", "fusion"), "real"),
                      weighted=dict(sense_weight=.4, fallback=""), emotion2vec=dict(truncated=True))
        row = predict_case({}, output, .7)
        self.assertEqual([row[k] for k in ("rule", "alt_rule", "weighted_rule")], ["R3", "R2", "R1"])
        self.assertEqual((row["weighted_fallback"], row["emotion2vec_truncated"]), (0, 1))
        original_only = {k: v for k, v in output.items() if k not in ("weighted", "fusion_dual")}
        fresh = predict_case(row, original_only, .7)
        self.assertNotIn("weighted_verdict", fresh)
        self.assertNotIn("sense_weight", fresh)
        for key in ("fusion", "fusion_dual"):
            with self.assertRaises(ValueError):
                predict_case({}, {**output, key: dict(output[key], sub_type="FUSION_ERROR")}, .7)

    @patch.dict(os.environ, MOCK_ASR="0", MOCK_TEXT="0", MOCK_FUSION="0", EMOTION2VEC_ENABLED="1")
    def test_cli_one_pass_weight_and_mock(self):
        with (patch("eval.run_eval.load_cases", return_value=[dict(filename="test.wav")]),
              patch("pathlib.Path.is_file", return_value=True),
              patch("src.pipeline.analyze", return_value={"weighted": {"sense_weight": .4}}) as analyze,
              patch("eval.run_eval.predict_case"), patch("eval.run_eval.save_results") as save,
              patch("eval.run_eval.smoke_test"), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            with patch("sys.argv", ["run_eval", "--sense-weight", "1.5"]), self.assertRaises(SystemExit):
                main()
            with patch("sys.argv", ["run_eval", "--mock"]):
                main()
            save.assert_not_called()
            with patch("sys.argv", ["run_eval", "--audio-dir", str(self.root)]):
                main()
            analyze.assert_called_once_with(str(self.root / "test.wav"), strategy="weighted", sense_weight=.4)
            save.assert_called_once()
