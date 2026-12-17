"""以合成張量核對與訓練相同的 SenseVoice 取分方式，無須模型與音檔。"""
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src import asr_sensevoice as asr


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "需 PyTorch 與 NumPy")
class ScoreTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import torch

        self.torch = torch
        self.vocab = ["<unk>", "<|SAD|>", "<|HAPPY|>", "<|ANGRY|>", "<|OTHER|>",
                      "<|NEUTRAL|>", "<|EMO_UNKNOWN|>", "<|FEARFUL|>",
                      "<|DISGUSTED|>", "<|SURPRISED|>", "你好"]
        sp = SimpleNamespace(piece_to_id=self.vocab.index,
                             id_to_piece=self.vocab.__getitem__,
                             get_piece_size=lambda: len(self.vocab))
        self.layer = torch.nn.Identity()
        self.model = SimpleNamespace(
            kwargs={"tokenizer": SimpleNamespace(sp=sp)},
            model=SimpleNamespace(ctc=SimpleNamespace(ctc_lo=self.layer)),
        )
        self.source = asr.AudioSource(__file__)
        self.source.__dict__["samples"] = np.ones(asr.SAMPLE_RATE, dtype=np.float32)
        self.raw = [{"text": "<|zh|><|SAD|><|Speech|>你好"}]
        patched = patch.object(asr, "get_model", return_value=self.model)
        patched.start()
        self.addCleanup(patched.stop)

    def generate(self, logits):
        def call(**kwargs):
            for tensor in logits:
                self.assertIs(self.layer(tensor), tensor)
            return self.raw
        self.model.generate = call

    def test_full_softmax_mean_over_segments_and_opt_in(self):
        torch = self.torch
        logits = torch.zeros(3, 4, len(self.vocab))
        logits[:, 2, 1] = 200  # 非情緒位置不可影響分數。
        logits[0, 1, 2] = 4
        logits[1, 1, 1] = 1
        logits[2, 1, -1] = 5  # 詞表中的非情緒項目仍要參與 softmax。
        self.generate([logits[:2], logits[2:]])
        with patch.object(self.model, "generate", wraps=self.model.generate) as run:
            actual = asr.transcribe(self.source, collect_scores=True)
            run.assert_called_once()
        self.assertFalse(self.layer._forward_hooks)
        values = actual.pop("emotion_scores")
        expected = logits[:, 1, :].double().softmax(-1).mean(0).tolist()
        self.assertEqual(len(values), 9)
        for tag, score in values.items():
            self.assertAlmostEqual(score, expected[self.vocab.index(f"<|{tag}|>")], places=13)
        self.assertLess(sum(values.values()), 0.8)
        with patch.object(self.layer, "register_forward_hook") as register:
            original = asr.transcribe(self.source)
            register.assert_not_called()
        for item in (original, actual):
            item.pop("latency_ms")
        self.assertEqual(actual, original)
        self.assertEqual(actual["speech_emotion"], "SAD")

    def test_tokens_file_fallback(self):
        self.model.kwargs.clear()
        self.generate([self.torch.zeros(1, 2, len(self.vocab))])
        with TemporaryDirectory() as folder:
            (Path(folder) / "tokens.json").write_text(json.dumps(self.vocab), encoding="utf8")
            self.model.model_path = folder
            scores = asr.transcribe(self.source, collect_scores=True)["emotion_scores"]
            self.assertAlmostEqual(scores["EMO_UNKNOWN"], 1 / len(self.vocab))

    def test_score_failures_preserve_original_result(self):
        logits = self.torch.zeros(1, 2, len(self.vocab))
        for batches in ([], [logits, logits[:, :1]], [logits[:, :, :-1]], [logits + float("nan")]):
            self.generate(batches)
            result = asr.transcribe(self.source, collect_scores=True)
            self.assertNotIn("emotion_scores", result)
            self.assertIsNone(result["error"])
            self.assertEqual(result["text"], "你好")
            self.assertFalse(self.layer._forward_hooks)

    def test_missing_vocab_keeps_asr(self):
        self.model.kwargs["tokenizer"].sp.piece_to_id = lambda _: 0
        self.generate([])
        with self.assertLogs(asr.__name__, "WARNING"):
            result = asr.transcribe(self.source, collect_scores=True)
        self.assertEqual(result["speech_emotion"], "SAD")
        self.assertNotIn("emotion_scores", result)

    def test_cleanup_after_generate_failure(self):
        with patch.object(self.model, "generate", create=True, side_effect=RuntimeError()), \
             self.assertLogs(asr.__name__, "ERROR"):
            self.assertTrue(asr.transcribe(self.source, collect_scores=True)["error"])
        self.assertFalse(self.layer._forward_hooks)

    def test_hook_removal_failure_does_not_break_transcription(self):
        self.generate([self.torch.zeros(1, 2, len(self.vocab))])
        with patch.object(self.layer, "register_forward_hook") as register, \
             self.assertLogs(asr.__name__, "WARNING"):
            register.return_value.remove.side_effect = RuntimeError()
            result = asr.transcribe(self.source, collect_scores=True)
        self.assertEqual(result["text"], "你好")
        self.assertNotIn("emotion_scores", result)

    def test_concurrent_jobs_share_model_only(self):
        def generate(input, **kwargs):
            t = self.torch.zeros(1, 2, len(self.vocab))
            t[0, 1, 1 if input[0] > 0 else 2] = 10
            self.layer(t)
            return self.raw

        self.model.generate = generate
        other = asr.AudioSource(__file__)
        other.__dict__["samples"] = -self.source.samples
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.map(lambda s: asr.transcribe(s, collect_scores=True), (self.source, other))
        self.assertGreater(a["emotion_scores"]["SAD"], .99)
        self.assertGreater(b["emotion_scores"]["HAPPY"], .99)
        self.assertFalse(self.layer._forward_hooks)
