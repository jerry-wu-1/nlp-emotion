"""只在暫存資料夾建立測試音檔，不碰組員的錄音。"""
import importlib.util
import io
import shutil
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.check_recordings import check_wav, main


class RecordingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def wav(self, name, value=100, frames=4800):
        path = self.folder / name
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(value.to_bytes(2, "little") * frames)
        return path

    @patch("scripts.check_recordings.shutil.which", return_value=None)
    def test_by_speaker_and_all(self, _which):
        for i in range(1, 10):
            self.wav(f"B{i:02d}.wav")
        self.wav("B10.wav", 0, 48000)
        args = ["--audio-dir", str(self.folder)]
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(args + ["--speaker", "B"]), 0)
            self.assertIn("基本檢查", output.getvalue())
            self.assertIn("10/10", output.getvalue())
            self.assertNotIn("A01.wav", output.getvalue())
            self.assertEqual(main(args), 1)
            self.assertIn("10/40", output.getvalue())
            self.assertIn("A01.wav", output.getvalue())

    def test_invalid_inputs(self):
        fake = self.folder / "fake.wav"
        fake.write_bytes(b"not a wav")
        corrupt = self.wav("bad-rate.wav")
        raw = bytearray(corrupt.read_bytes())
        raw[24:28] = bytes(4)
        corrupt.write_bytes(raw)
        for path in (fake, corrupt, self.wav("empty.wav", frames=0), self.wav("short.wav", frames=50),
                     self.wav("silent.wav", value=0)):
            with self.subTest(name=path.name), self.assertRaises(ValueError):
                check_wav(path, speech=True, full=False)
        check_wav(self.wav("ambient.wav", value=1, frames=48000), speech=False, full=False)

    @unittest.skipUnless(shutil.which("ffmpeg") and importlib.util.find_spec("numpy"), "需 FFmpeg 和 NumPy")
    def test_full_decode(self):
        path = self.wav("quiet.wav", 0, 48000)
        check_wav(path, speech=False, full=True)
        with self.assertRaisesRegex(ValueError, "靜音"):
            check_wav(path, speech=True, full=True)
        check_wav(self.wav("voiced.wav"), speech=True, full=True)
