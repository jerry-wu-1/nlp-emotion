"""以合成波形檢查能量統計及音高取樣範圍。"""
import importlib.util
import sys
import unittest
from unittest.mock import Mock, patch

from src.explain_features import SAMPLE_RATE, acoustic_features


@unittest.skipUnless(importlib.util.find_spec("numpy"), "需 NumPy")
class AcousticFeatureTests(unittest.TestCase):
    def test_rms_includes_partial_tail_but_pause_and_rate_use_complete_frames(self):
        import numpy as np
        # 兩個活動幀中間停頓 0.16 秒，結尾另有 10 ms。
        wave = np.repeat([.5, 0, .25, 1], [320, 2560, 320, 160]).astype(np.float32)
        expected = round(10 * np.log10((320 * .5**2 + 320 * .25**2 + 160) / len(wave)), 1)
        with patch.object(np, "square", wraps=np.square) as square:
            result = acoustic_features(wave, "測試")
        square.assert_called_once()
        self.assertEqual(result["rms_dbfs"], expected)
        self.assertEqual(result["pause_count"], 1)
        self.assertEqual(result["pause_total_s"], .16)
        self.assertEqual(result["chinese_chars_per_s"], 50.0)

    def test_only_activity_within_twenty_seconds_triggers_pitch(self):
        import numpy as np
        signal = np.zeros(21 * SAMPLE_RATE, dtype=np.float32)
        signal[20 * SAMPLE_RATE:] = .5
        torch, functional = Mock(), Mock()
        detect = functional.detect_pitch_frequency
        detect.return_value = [Mock()]
        detect.return_value[0].cpu.return_value.numpy.return_value = np.full(1000, 200)
        with patch.dict(sys.modules, {"torch": torch, "torchaudio.functional": functional}):
            quiet = acoustic_features(signal, "末尾")
            detect.assert_not_called()
            self.assertIsNone(quiet["pitch_median_hz"])
            self.assertEqual(quiet["chinese_chars_per_s"], 2)
            signal[:SAMPLE_RATE] = .5
            voiced = acoustic_features(signal, "開頭與末尾")
            detect.assert_called_once()
            self.assertEqual(len(torch.as_tensor.call_args.args[0]), 20 * SAMPLE_RATE)
            self.assertEqual(voiced["pitch_median_hz"], 200)
