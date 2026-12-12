"""不需安裝 Gradio 或模型就可以測試顯示內容。"""
import os
from unittest import TestCase
from unittest.mock import patch

from app import render_audio, render_text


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
