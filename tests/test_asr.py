"""標籤與例外測試不必下載模型。具備 NumPy、FFmpeg 時加測音檔解碼。"""
import importlib.util
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

from src import asr_sensevoice as asr


class TestASR(unittest.TestCase):
    def test_tags(self):
        raw = "<|zh|><|ANGRY|><|Speech|><|withitn|>你太厲害了！"
        self.assertEqual(asr.parse_output(raw), {
            "language": "zh", "speech_emotion": "ANGRY", "events": ["Speech"],
            "text": "你太厲害了！", "raw_output": raw,
        })

    def test_merge_segments(self):
        rows = [
            {"text": "<|zh|><|NEUTRAL|><|Speech|>先聽我說。<|zh|><|HAPPY|>我過了！"},
            {"text": "<|zh|><|SAD|>他沒過。<|zh|><|HAPPY|><|Speech|><|Laughter|>太棒了！"},
        ]
        result = asr.merge_results(rows)
        self.assertEqual(result["speech_emotion"], "HAPPY")
        self.assertEqual(result["events"], ["Speech", "Laughter"])
        self.assertEqual(result["text"], "先聽我說。我過了！ 他沒過。太棒了！")
        self.assertEqual(result["raw_output"], "\n".join(row["text"] for row in rows))

    def test_ties_and_fallbacks(self):
        for tags, expected in [
            ("<|SAD|><|HAPPY|>", "SAD"),
            ("<|NEUTRAL|><|NEUTRAL|><|ANGRY|>", "ANGRY"),
            ("<|NEUTRAL|>", "NEUTRAL"),
            ("<|EMO_UNKNOWN|>", "UNKNOWN"),
            ("<|SURPRISED|>", "SURPRISED"),
        ]:
            with self.subTest(tags=tags):
                self.assertEqual(asr.parse_output(f"<|zh|>{tags}好")["speech_emotion"], expected)
        self.assertEqual(asr.merge_results([])["language"], "nospeech")
        self.assertEqual(asr.parse_output("<|en|>Hello<|en|>world")["text"], "Hello world")
        self.assertEqual(asr.parse_output("<|nospeech|><|BGM|>")["speech_emotion"], "UNKNOWN")

    def test_missing_path(self):
        for name in ("", "missing-recording.wav", None):
            result = asr.transcribe(name)
            self.assertTrue(result["error"])
            self.assertEqual(result["speech_emotion"], "UNKNOWN")

    def test_model_cached_with_cpu_fallback(self):
        torch, funasr = Mock(), Mock()
        torch.cuda.is_available.return_value = False
        with patch.dict("sys.modules", torch=torch, funasr=funasr), \
             patch.dict(os.environ, ASR_DEVICE="auto"), patch.object(asr, "_model", None):
            self.assertIs(asr.get_model(), asr.get_model())
            funasr.AutoModel.assert_called_once()
            args = funasr.AutoModel.call_args.kwargs
            self.assertEqual(args["device"], "cpu")
            self.assertEqual(args["vad_kwargs"]["max_single_segment_time"], 30000)

    def test_offline_model_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, ASR_MODEL_DIR=folder, VAD_MODEL_DIR=""):
                self.assertEqual(asr._model_source("ASR_MODEL_DIR", "default"),
                                 str(Path(folder).resolve()))
                self.assertEqual(asr._model_source("VAD_MODEL_DIR", "fsmn-vad"), "fsmn-vad")
            with patch.dict(os.environ, VAD_MODEL_DIR=__file__), patch.object(asr, "_model", None):
                with self.assertRaisesRegex(ValueError, "VAD_MODEL_DIR"):
                    asr.get_model()

    def test_duration_limit(self):
        fake = Mock()
        fake.__len__ = Mock(return_value=(asr.MAX_SECONDS + 1) * asr.SAMPLE_RATE)
        with patch.object(asr, "convert_audio", return_value=fake), patch.object(asr, "get_model") as get:
            self.assertIn("音檔長度", asr.transcribe(__file__)["error"])
            get.assert_not_called()

    def test_model_failure(self):
        fake = Mock()
        fake.__len__ = Mock(return_value=asr.SAMPLE_RATE)
        with patch.object(asr, "convert_audio", return_value=fake), \
             patch.object(asr, "get_model", side_effect=RuntimeError("private details")), \
             self.assertLogs(asr.__name__, "ERROR"):
            result = asr.transcribe(__file__)
        self.assertTrue(result["error"])
        self.assertNotIn("private details", result["error"])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "需 NumPy")
class TestPCMFastPath(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "合成音訊.WAV"

    def write_pcm(self, data):
        with wave.open(str(self.path), "wb") as out:
            out.setparams((1, 2, asr.SAMPLE_RATE, 0, "NONE", ""))
            out.writeframes(data)

    @patch.object(asr.subprocess, "run")
    def test_pcm_scaling_and_writable_array(self, run):
        import numpy as np
        values = np.array([-32768, -1, 0, 1, 32767], dtype="<i2")
        self.write_pcm(values.tobytes())
        samples = asr.convert_audio(self.path)
        run.assert_not_called()
        self.assertEqual(samples.dtype, np.float32)
        self.assertTrue(samples.flags.writeable)
        np.testing.assert_array_equal(samples, values / 32768)

    @unittest.skipUnless(shutil.which("ffmpeg"), "需 FFmpeg")
    def test_pcm_matches_ffmpeg_for_all_int16_samples(self):
        import numpy as np
        self.write_pcm(np.arange(-32768, 32768, dtype="<i2").tobytes())
        direct = asr.convert_audio(self.path)
        with patch.object(asr, "_read_pcm_wav", return_value=None):
            reference = asr.convert_audio(self.path)
        np.testing.assert_array_equal(direct, reference)

    @patch.object(asr, "get_model")
    @patch.object(asr.subprocess, "run")
    def test_length_edges_and_bounded_read(self, run, model):
        rate = asr.SAMPLE_RATE
        with patch.object(asr, "MAX_SECONDS", 1):
            for size, valid in ((3199, False), (3200, True), (rate, True), (rate + 1, False)):
                with self.subTest(size=size):
                    self.write_pcm(bytes(size * 2))
                    self.assertEqual(asr.transcribe(self.path)["error"] is None, valid)
            self.write_pcm(bytes(3 * rate * 2))
            self.assertEqual(len(asr.convert_audio(self.path)), 2 * rate)
        run.assert_not_called()
        model.assert_not_called()

    def test_truncated_pcm_not_accepted_as_shorter_audio(self):
        self.write_pcm(bytes(16000))
        self.path.write_bytes(self.path.read_bytes()[:-2])
        with self.assertRaises(asr.AudioInputError):
            asr.convert_audio(self.path)

    def test_nonstandard_bit_depth_falls_back_to_ffmpeg(self):
        self.write_pcm(bytes(16000))
        data = bytearray(self.path.read_bytes())
        data[34:36] = (12).to_bytes(2, "little")
        self.path.write_bytes(data)
        with patch.object(asr.subprocess, "run", return_value=Mock(stdout=bytes(4))) as run:
            asr.convert_audio(self.path)
        run.assert_called_once()


@unittest.skipUnless(shutil.which("ffmpeg") and importlib.util.find_spec("numpy"),
                     "解碼測試需要 FFmpeg 與 NumPy")
class TestAudio(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "測試 audio.wav"

    def write_audio(self, sample, frames=44100):
        with wave.open(str(self.path), "wb") as output:
            output.setparams((2, 2, 44100, 0, "NONE", "NONE"))
            output.writeframes(sample.to_bytes(2, "little") * 2 * frames)

    def test_downmix_and_resample(self):
        self.write_audio(1000)
        with patch.object(asr, "get_model") as get:
            get.return_value.generate.return_value = [{"text": "<|en|><|HAPPY|>yes"}]
            result = asr.transcribe(self.path)
            samples = get.return_value.generate.call_args.kwargs["input"]
        self.assertIsNone(result["error"])
        self.assertEqual(samples.shape, (16000,))
        self.assertEqual(result["duration_sec"], 1)
        self.assertEqual(result["text"], "yes")

    def test_silence_short_and_corrupt(self):
        with patch.object(asr, "get_model") as get:
            self.write_audio(0)
            silence = asr.transcribe(self.path)
            self.assertIsNone(silence["error"])
            self.assertEqual(silence["language"], "nospeech")
            self.assertEqual(silence["text"], "")
            self.write_audio(0, 4410)
            self.assertIn("音檔長度", asr.transcribe(self.path)["error"])
            self.path.write_bytes(b"bad")
            self.assertIn("解碼", asr.transcribe(self.path)["error"])
            get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
