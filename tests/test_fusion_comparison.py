"""離線驗證四欄比較及舊規則的隔離。"""
import os
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import app
from src.fusion_comparison import render_comparison
from src.pipeline import analyze, modes


def prediction():
    return {"error": None, "features": [.1, .2, .6, .1, .6, .2, .1, .1, .7, .2, .1],
            "models": {
                "F": {"label": "consistent", "scores": [.6, .3, .1], "epoch": 26},
                "I": {"label": "conflict", "scores": [.1, .3, .6], "epoch": 17},
                "L19": {"label": "neutral", "scores": [.1, .6, .3], "epoch": 16},
            }}


class ComparisonTests(TestCase):
    def setUp(self):
        env = patch.dict(os.environ, MOCK_ASR="0", MOCK_TEXT="0", MOCK_FUSION="0",
                         TEXT_SCRIPT="cn", EMOTION2VEC_ENABLED="1", EMOTION2VEC_FUSION="compare")
        env.start()
        self.addCleanup(env.stop)
        asr = {"text": "測試", "language": "zh", "speech_emotion": "SAD", "error": None}
        text = {"label": "positive", "scores": {"positive": .7, "neutral": .2, "negative": .1},
                "error": None}
        ev = {"label": "HAPPY", "scores": [{"label": "HAPPY", "score": 1.0}]}
        self.asr = self.stub("src.asr_sensevoice.transcribe", asr)
        self.text = self.stub("src.pipeline.analyze_text", ({"is_empty": False}, text))
        self.ev = self.stub("src.emotion2vec_plus.predict", ev)
        self.compare = self.stub("src.dl_fusion.compare", prediction())

    def stub(self, target, value):
        mock = patch(target, return_value=value)
        self.addCleanup(mock.stop)
        return mock.start()

    def test_one_pass_and_fixed_reference_with_manual_weight(self):
        result = analyze("test.wav", compare_models=True, strategy="weighted", sense_weight=0)
        source = self.asr.call_args.args[0]
        self.asr.assert_called_once_with(source, collect_scores=True)
        self.ev.assert_called_once_with(source)
        self.text.assert_called_once_with("測試", mock=False)
        self.compare.assert_called_once_with(result["asr"], result["emotion2vec"], result["text_sentiment"])
        self.assertEqual(result["fusion"]["rule_id"], "R3")
        self.assertEqual(result["fusion_dual"]["rule_id"], "R1")
        self.assertIn("learned", result["timing_ms"])
        html = render_comparison(result["fusion"], result["learned"])
        for method in ["rule", "F", "I", "L19"]:
            self.assertEqual(html.count(f'data-model="{method}"'), 1)
        self.assertIn("F、L19 與原版不同", html)
        self.assertEqual(html.count('class="fc-score '), 9)
        self.assertIn("R3", html)
        self.assertIn("未分配", html)

    def test_command_line_evaluation_keeps_original_contract(self):
        result = analyze("test.wav")
        self.assertEqual(self.asr.call_args.kwargs, {})
        self.compare.assert_not_called()
        self.assertNotIn("learned", result)
        self.assertNotIn("learned", result["timing_ms"])

    def test_disabled_or_incompatible_models_keep_rules_only(self):
        for setting in ({"EMOTION2VEC_ENABLED": "0"}, {"MOCK_TEXT": "1"}, {"TEXT_SCRIPT": "tw"}):
            with self.subTest(setting=setting), patch.dict(os.environ, setting):
                result = analyze("test.wav", compare_models=True)
                self.assertEqual(result["fusion"]["rule_id"], "R3")
                self.assertTrue(result["learned"]["error"])
                self.compare.assert_not_called()

    def test_failure_does_not_publish_exception_or_block_rules(self):
        self.compare.side_effect = RuntimeError("private/file")
        with self.assertLogs("src.pipeline", level="ERROR"):
            result = analyze("test.wav", compare_models=True)
        self.assertEqual(result["fusion"]["rule_id"], "R3")
        html = render_comparison(result["fusion"], result["learned"])
        self.assertNotIn("private", html)
        self.assertNotIn('data-model="F"', html)
        self.assertIn("&lt;test&gt;", render_comparison({}, {"error": "<test>"}))

    @patch.dict(os.environ, MOCK_ASR="1", MOCK_TEXT="1")
    def test_demo_never_predicts_from_labels(self):
        result = analyze("sarcasm.wav", compare_models=True)
        self.assertIn("模擬", result["learned"]["error"])
        self.compare.assert_not_called()
        self.asr.assert_not_called()


class LocalStartupTests(TestCase):
    @patch("app.build_app")
    def test_offline_uses_cached_directories_and_no_public_link(self, build):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"MODELSCOPE_CACHE": root}, clear=True):
            for name in ("SenseVoiceSmall", "speech_fsmn_vad_zh-cn-16k-common-pytorch",
                         "emotion2vec_plus_base"):
                cache = Path(root) / "models" / ("iic--" + name) / "snapshots" / "master"
                cache.mkdir(parents=True)
                (cache / "model.pt").touch()
            with patch("sys.argv", ["app.py", "--offline"]):
                app.main()
            self.assertEqual(set(modes().values()), {"real"})
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["EMOTION2VEC_ENABLED"], "1")
            self.assertEqual(Path(os.environ["EMOTION2VEC_MODEL_DIR"]), cache)
            launch = build.return_value.launch.call_args.kwargs
            self.assertFalse(launch["share"])
            self.assertEqual(launch["server_name"], "127.0.0.1")
