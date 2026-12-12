"""不需安裝 Gradio 或模型就可以測試顯示內容。"""
import os
from unittest import TestCase
from unittest.mock import patch

from app import main, render_audio, render_speech_evidence, render_text
from src.pipeline import modes


class StartupTests(TestCase):
    @patch.dict(os.environ, MOCK_ASR="0", MOCK_TEXT="1", MOCK_FUSION="1")
    @patch("app.build_app")
    def test_text_only(self, build):
        with patch("sys.argv", ["app.py", "--text-only"]):
            main()
        self.assertEqual(modes(), {"asr": "mock", "text": "real", "fusion": "real"})
        self.assertFalse(build.return_value.launch.call_args.kwargs["share"])

    @patch.dict(os.environ, MOCK_ASR="0", MOCK_TEXT="0", MOCK_FUSION="0")
    @patch("app.build_app")
    def test_demo_and_default(self, build):
        for args, mode in [([], "real"), (["--demo"], "mock")]:
            with self.subTest(args=args), patch("sys.argv", ["app.py", *args]):
                main()
                self.assertEqual(modes(), {"asr": mode, "text": mode, "fusion": "real"})


@patch.dict(os.environ, MOCK_ASR="1", MOCK_TEXT="1", MOCK_FUSION="0")
class DisplayTests(TestCase):
    def test_escape(self):
        html = render_text("<b>太開心了</b>")
        self.assertIn("&lt;b&gt;", html)
        self.assertNotIn("<b>太開心了</b>", html)

    def test_preview(self):
        html, timing, debug = render_audio("demo/sarcasm.wav")
        self.assertIn("疑似反諷", html)
        self.assertIn("80.0%", html)
        self.assertIn("ms", timing)
        self.assertNotIn("demo/", str(debug))
        self.assertEqual(debug["模式"]["asr"], "mock")


    def test_speech_evidence_matches_actual_tags(self):
        asr = {
            "speech_emotion": "ANGRY",
            "raw_output": "<|zh|><|NEUTRAL|><|Speech|>一。"
                          "<|zh|><|ANGRY|><|Speech|>二。"
                          "<|zh|><|ANGRY|><|Speech|>三。",
            "events": ["Speech"],
            "error": None,
        }
        html = render_speech_evidence(asr, speech_polarity="negative")
        self.assertIn("生氣 · ANGRY", html)
        self.assertIn("ANGRY ×2", html)
        self.assertIn("NEUTRAL ×1", html)
        self.assertIn("非中立標籤", html)
        self.assertIn("語音方向：負面", html)
        self.assertIn("不能當成信心百分比", html)
        self.assertNotIn("100%", html)

    def test_speech_evidence_silence_and_mock(self):
        asr = {
            "speech_emotion": "UNKNOWN",
            "raw_output": "<|nospeech|><|EMO_UNKNOWN|>",
            "events": [],
            "error": None,
        }
        html = render_speech_evidence(asr, simulated=True)
        self.assertIn("無情緒標籤", html)
        self.assertIn("非真實錄音推論", html)
        self.assertNotIn("0.0%", html)

    def test_no_false_silence_score(self):
        html, _, _ = render_audio("silence.wav")
        self.assertIn("無法判讀", html)
        self.assertNotIn("0.0%", html)
