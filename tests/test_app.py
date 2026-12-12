"""不需安裝 Gradio 或模型就可以測試顯示內容。"""
import os
from unittest import TestCase
from unittest.mock import patch

from app import main, render_audio, render_speech_evidence, render_extra_evidence, render_emotion2vec_evidence, render_text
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

    def test_additional_evidence_does_not_require_audio_in_demo(self):
        html = render_extra_evidence("demo/sarcasm.wav", {"error": None}, "雖然不開心，但是結果值得！", simulated=True)
        self.assertIn("模擬模式沒有真實音訊", html)
        self.assertIn("開心", html)
        self.assertIn("否定用語", html)
        self.assertIn("但是", html)
        self.assertIn("驚嘆號 ×1", html)
        self.assertIn("不代表 XLM-RoBERTa", html)

    @patch("app.extract_acoustic_features")
    def test_real_audio_calculations_show_after_original_result(self, extract):
        extract.return_value = {
            "rms_dbfs": -18.0, "energy_spread_db": 3.2,
            "pitch_median_hz": 180.0, "pitch_spread_hz": 30.0, "pitch_analyzed_s": 4.0,
            "pause_count": 2, "pause_total_s": 0.45, "chinese_chars_per_s": 3.0,
        }
        html = render_extra_evidence("voice.wav", {"error": None, "language": "zh"}, "你真好！")
        self.assertIn("180.0 Hz", html)
        self.assertIn("2 次", html)
        self.assertIn("中文語速估計", html)
        extract.assert_called_once_with("voice.wav", "你真好！")

    def test_emotion2vec_scores_render_only_when_available(self):
        self.assertEqual(render_emotion2vec_evidence({}), "")
        html = render_emotion2vec_evidence({
            "emotion2vec": {
                "label": "SAD", "top_score": 0.8, "agreement": "disagree",
                "scores": [{"label": "SAD", "score": .8, "raw_label": "sad"},
                           {"label": "HAPPY", "score": .2, "raw_label": "happy"}],
                "error": None, "truncated": False,
            }
        })
        self.assertIn("80.0%", html)
        self.assertIn("20.0%", html)
        self.assertIn("方向不同", html)

    def test_failed_emotion2vec_reason_is_visible_and_escaped(self):
        html = render_emotion2vec_evidence({
            "emotion2vec": {"error": "emotion2vec+ 分析失敗（解析情緒分數：ValueError） <private>"}
        })
        self.assertIn("解析情緒分數：ValueError", html)
        self.assertIn("&lt;private&gt;", html)
        self.assertNotIn("<private>", html)

    def test_compact_grid_wrappers(self):
        html, _, _ = render_audio("demo/sarcasm.wav")
        self.assertIn("analysis-grid analysis-results", html)
        self.assertIn("analysis-grid analysis-observations", html)

    def test_no_false_silence_score(self):
        html, _, _ = render_audio("silence.wav")
        self.assertIn("無法判讀", html)
        self.assertNotIn("0.0%", html)
