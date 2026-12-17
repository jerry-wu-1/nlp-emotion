"""不需安裝 Gradio 或模型就可以測試顯示內容。"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from unittest import TestCase, skipUnless
from unittest.mock import patch
import wave

from app import (analyze_page, main, render_audio, render_dashboard, render_emotion2vec_evidence,
                 render_extra_evidence, render_speech_evidence, render_text)
from src.fusion import fuse
from src.pipeline import analyze, analyze_text, modes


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
    def test_weight_preview_reuses_one_prediction_and_exposes_no_path(self):
        with patch("app.analyze", wraps=analyze) as run:
            view = analyze_page("private/sarcasm.wav", "123")
        self.assertEqual(run.call_count, 1)
        self.assertNotIn("private", json.dumps(view))
        self.assertEqual(view["revision"], "123")
        self.assertTrue(view["valid"])
        self.assertEqual(len(view["values"]), 101)
        self.assertLessEqual(len(view["choices"]), 4)
        self.assertIn("標籤", view["panels"])
        self.assertIn("補充統計", view["timing"])
        for percent, rule in [(0, "R1"), (42, "R1"), (43, "R3"), (100, "R3")]:
            key, scores, label = view["values"][percent]
            self.assertEqual(view["choices"][key]["fusion"]["rule_id"], rule)
            self.assertAlmostEqual(sum(scores.values()), 1)
            self.assertIn("正面", label)
        self.assertEqual(json.dumps(view["choices"]).count("sarcasm.wav"), 0)
        self.assertNotIn("逐字稿", json.dumps(view["values"], ensure_ascii=False))

    def test_no_audio_scores_in_silent_view(self):
        view = analyze_page("silence.wav", "1")
        self.assertNotIn("values", view)
        self.assertEqual(view["unavailable"]["weighted"]["fallback_code"], "no_speech")
        self.assertEqual(view["unavailable"]["fusion"]["rule_id"], "R0")
        self.assertTrue(view["valid"])  # 靜音是可保留的正常判讀，輸入錯誤才排除。

    def test_truncation_notice(self):
        pre, sent = analyze_text("開心")
        with patch("app.analyze_text", return_value=(pre, dict(sent, truncated=True))) as predict:
            html = render_text("大" * 5001)
        predict.assert_called_once_with("大" * 5000)
        self.assertIn("5,000", html)
        self.assertIn("512", html)
        self.assertIn("前處理文字", html)

    @patch.dict(os.environ, MOCK_ASR="0", EMOTION2VEC_ENABLED="1")
    @patch("src.emotion2vec_plus.get_model")
    @patch("src.asr_sensevoice.get_model")
    def test_invalid_input_is_not_saved_or_sent_to_models(self, first, second):
        view = analyze_page(None, "7")
        self.assertFalse(view["valid"])
        self.assertIn("請選擇音檔", view["base"])
        first.assert_not_called()
        second.assert_not_called()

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


    def test_weighted_dashboard_preserves_original_scores(self):
        for value, rule in ((0, "R1"), (40, "R1"), (100, "R3")):
            decision, cards, _, debug = render_dashboard("sarcasm.wav", "weighted", value)
            self.assertIn(f'data-weight="{value}"', decision)
            self.assertIn('data-strategy="加權融合"', decision)
            self.assertIn(f'emotion2vec+ {100-value}%', decision)
            self.assertEqual(debug["融合規則"]["rule_id"], rule)
            self.assertEqual(debug["原本的 SenseVoice 融合結果"]["rule_id"], "R3")
            self.assertIn("模擬分數", cards)
            self.assertIn("語音方向：負面", cards)
            self.assertEqual(debug["語音加權"]["sense_weight"], value / 100)
        original, _, _, raw = render_dashboard("sarcasm.wav", "compare")
        self.assertNotIn("語音加權", raw)
        self.assertIn('data-strategy="原始模式"', original)

    def test_no_speech_does_not_report_applied_weights(self):
        decision, _, _, meta = render_dashboard("silence.wav", "weighted", 30)
        self.assertIn('data-strategy="加權未套用"', decision)
        self.assertIn('data-weight=""', decision)
        self.assertIn("沿用原始判讀", decision)
        self.assertEqual(meta["融合規則"]["rule_id"], "R0")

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

    def test_dashboard_runs_once_and_orders_panels(self):
        with patch("app.analyze", wraps=analyze) as run:
            decision, panels, _, _ = render_dashboard("sarcasm.wav")
        run.assert_called_once_with("sarcasm.wav")
        self.assertIn("疑似反諷", decision)
        self.assertIn("你真的是太厲害了", decision)
        titles = ("SenseVoiceSmall", "emotion2vec+", "XLM-RoBERTa", "聲音特徵統計", "文字線索分析")
        positions = [panels.index(title) for title in titles]
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn("%", panels[positions[1]:positions[2]])

    def test_dashboard_displays_separate_inference_and_fusion_times(self):
        payload = analyze("happy.wav")
        payload["timing_ms"].update(asr=91, text=8, emotion2vec=850, fusion=2, total=951)
        with patch("app.analyze", return_value=payload):
            _, _, timing, meta = render_dashboard("happy.wav")
        self.assertIn("emotion2vec+ 850 ms", timing)
        self.assertIn("規則融合 2 ms", timing)
        self.assertEqual(meta["分段耗時（ms）"], payload["timing_ms"])

    def test_dashboard_dual_verdict_preserves_model_scores(self):
        payload = analyze("sarcasm.wav")
        payload["fusion_dual"] = fuse({**payload["asr"], "speech_emotion": "UNKNOWN"},
                                      payload["text_sentiment"])
        payload["emotion2vec"] = {
            "label": "HAPPY", "top_score": .73, "agreement": "disagree",
            "scores": [{"label": "HAPPY", "score": .73}, {"label": "SAD", "score": .27}],
            "error": None, "truncated": False,
        }
        with patch("app.analyze", return_value=payload):
            decision, panels, _, meta = render_dashboard("sarcasm.wav")
        self.assertIn("無法判讀", decision)
        self.assertIn(payload["fusion_dual"]["explanation"], decision)
        self.assertEqual(meta["原本的 SenseVoice 融合結果"]["rule_id"], "R3")
        self.assertIn("生氣 · ANGRY", panels)
        self.assertIn("73.0%", panels)
        self.assertIn("80.0%", panels)

    def test_dashboard_keeps_low_confidence_label_separate_from_fusion(self):
        payload = analyze("flat.wav")
        sent = payload["text_sentiment"]
        sent.update(label="negative", scores={"positive": .1775, "neutral": .3545, "negative": .468})
        payload["fusion"] = fuse(payload["asr"], sent)
        with patch("app.analyze", return_value=payload):
            decision, panels, _, meta = render_dashboard("flat.wav")
        self.assertIn("文字信心偏低", decision)
        self.assertEqual(meta["融合規則"]["text_polarity"], "neutral")
        self.assertIn('class="prediction">負面', panels)
        self.assertIn("46.8%", panels)

    def test_dashboard_preserves_and_escapes_long_transcript(self):
        payload = analyze("happy.wav")
        payload["text_pre"]["text_tw"] = "長句" * 500 + "<b>末尾</b>"
        with patch("app.analyze", return_value=payload):
            decision, panels, _, _ = render_dashboard("happy.wav")
        self.assertIn("&lt;b&gt;末尾&lt;/b&gt;", decision)
        self.assertNotIn("<b>末尾</b>", decision + panels)


@skipUnless(shutil.which("ffmpeg") and importlib.util.find_spec("numpy"), "需 FFmpeg 和 NumPy")
class DashboardAudioTests(TestCase):
    @patch.dict(os.environ, MOCK_ASR="0", MOCK_TEXT="1", MOCK_FUSION="0", EMOTION2VEC_FUSION="compare")
    @patch("src.emotion2vec_plus.get_model")
    @patch("src.asr_sensevoice.get_model")
    def test_one_decode_per_request(self, sensevoice, emotion2vec):
        def transcribe(**kwargs):
            # 即使語音模型原地修改輸入，其他分析仍須讀到原始波形。
            kwargs["input"].fill(0)
            return [{"text": "<|zh|><|HAPPY|><|Speech|>好開心！"}]

        sensevoice.return_value.generate.side_effect = transcribe
        emotion2vec.return_value.generate.return_value = [{"labels": ["happy"], "scores": [1.0]}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.wav"
            # 重用路徑但改變音量，驗證快取不跨請求。0.4 秒可略過音高模型。
            for enabled, amplitude, level, sr in ((1, 16384, "-6.0", 16000), (1, 8192, "-12.0", 8000),
                                                   (0, 4096, "-18.1", 16000)):
                with self.subTest(enabled=enabled, amplitude=amplitude):
                    os.environ["EMOTION2VEC_ENABLED"] = str(enabled)
                    with wave.open(str(path), "wb") as out:
                        out.setparams((1, 2, sr, 0, "NONE", ""))
                        out.writeframes(amplitude.to_bytes(2, "little") * int(sr * 0.4))
                    with patch("src.asr_sensevoice.subprocess.run", wraps=subprocess.run) as run:
                        decision, panels, _, meta = render_dashboard(str(path))
                    calls = [c for c in run.call_args_list if Path(c.args[0][0]).stem == "ffmpeg"]
                    self.assertEqual(len(calls), int(sr != 16000))
                    self.assertIn("好開心", decision)
                    self.assertNotIn(str(path), str(meta))
                    self.assertIn(f"{level} dBFS", panels)
                    self.assertEqual("第二語音模型" in meta, bool(enabled))
                    if enabled:
                        self.assertEqual(meta["第二語音模型"]["label"], "HAPPY")
