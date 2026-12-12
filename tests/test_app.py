"""不需安裝 Gradio 或模型就可以測試顯示內容。"""
import os
from unittest import TestCase
from unittest.mock import patch

from app import main, render_audio, render_text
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

    def test_no_false_silence_score(self):
        html, _, _ = render_audio("silence.wav")
        self.assertIn("無法判讀", html)
        self.assertNotIn("0.0%", html)
