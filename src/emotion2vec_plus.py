"""可選的 emotion2vec+ 第二語音情緒模型；不更改 SenseVoice 原始推論。"""
from __future__ import annotations

import logging
import math
import os
import tempfile
import threading
import time
import wave
from pathlib import Path

from .asr_sensevoice import SAMPLE_RATE, AudioSource, _model_source

_LOG = logging.getLogger(__name__)
_LOCK = threading.RLock()
_MODEL = None
_MODEL_KEY = None
_MODEL_IDS = {
    "base": "iic/emotion2vec_plus_base",
    "large": "iic/emotion2vec_plus_large",
}
_LABELS = {
    "angry": "ANGRY", "disgusted": "DISGUSTED", "disgust": "DISGUSTED",
    "fearful": "FEARFUL", "fear": "FEARFUL", "happy": "HAPPY",
    "neutral": "NEUTRAL", "sad": "SAD", "surprised": "SURPRISED",
    "other": "UNKNOWN", "unknown": "UNKNOWN", "<unk>": "UNKNOWN", "": "UNKNOWN",
}
# emotion2vec+ 的 utterance 分類更適合短句；完整錄音仍交給 SenseVoice。
MAX_ANALYZE_SECONDS = 30


def enabled() -> bool:
    return os.getenv("EMOTION2VEC_ENABLED", "0").strip() == "1"


def _settings():
    variant = os.getenv("EMOTION2VEC_MODEL", "base").strip().lower()
    device = os.getenv("EMOTION2VEC_DEVICE", "cpu").strip().lower()
    if variant not in _MODEL_IDS:
        raise ValueError("EMOTION2VEC_MODEL 僅可為 base 或 large")
    if device not in {"cpu", "auto", "cuda", "cuda:0"}:
        raise ValueError("EMOTION2VEC_DEVICE 僅可為 cpu、auto、cuda 或 cuda:0")
    if device != "cpu":
        import torch
        if not torch.cuda.is_available():
            if device == "auto":
                device = "cpu"
            else:
                raise ValueError("emotion2vec+ 指定 CUDA，但 PyTorch 偵測不到 GPU")
        else:
            device = "cuda:0"
    return _MODEL_IDS[variant], device


def get_model():
    """同一程序中快取模型；預設 CPU 避免佔滿 SenseVoice 的 8GB GPU。"""
    global _MODEL, _MODEL_KEY
    with _LOCK:
        model_id, device = _settings()
        # 本機權重路徑僅供載入，回傳給網頁的仍是模型名稱。
        key = (_model_source("EMOTION2VEC_MODEL_DIR", model_id), device)
        if _MODEL is None or key != _MODEL_KEY:
            from funasr import AutoModel
            model = AutoModel(model=key[0], device=key[1], disable_update=True)
            _MODEL, _MODEL_KEY = model, key
        return _MODEL


def _canonical(label: str) -> str:
    # 官方模型常回傳「生气/angry」等雙語標籤，末欄可能是空字串。
    name = str(label).rsplit("/", 1)[-1].strip().lower()
    if name.startswith("unuse"):
        return "UNKNOWN"
    if name not in _LABELS:
        raise ValueError(f"emotion2vec+ 未知情緒類別：{name[:32]}")
    return _LABELS[name]


def parse_scores(output) -> dict:
    """保留原始每類 score；只接受官方文件的 labels + scores 格式。"""
    if isinstance(output, list):
        if len(output) != 1:
            raise ValueError("emotion2vec+ 預期回傳單句的一筆分數")
        output = output[0]
    if not isinstance(output, dict):
        raise ValueError("emotion2vec+ 輸出格式不是字典")
    labels = output.get("labels")
    scores = output.get("scores")
    if not isinstance(labels, (list, tuple)) or not isinstance(scores, (list, tuple)):
        raise ValueError("emotion2vec+ 缺少 labels 或 scores")
    if not labels or len(labels) != len(scores):
        raise ValueError("emotion2vec+ 情緒名稱與分數數量不符")
    rows = []
    for name, score in zip(labels, scores):
        value = float(score)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("emotion2vec+ 回傳無效情緒分數")
        rows.append({"raw_label": str(name), "label": _canonical(name), "score": value})
    if not 0.90 <= sum(row["score"] for row in rows) <= 1.10:
        raise ValueError("emotion2vec+ 分數未正規化，不能顯示為百分比")
    winner = max(rows, key=lambda row: row["score"])
    return {"label": winner["label"], "top_score": winner["score"], "scores": rows}


def empty_result(*, disabled: bool = False) -> dict:
    variant = os.getenv("EMOTION2VEC_MODEL", "base").strip().lower()
    return {
        "enabled": not disabled,
        "model": _MODEL_IDS.get(variant, variant),
        "label": "UNKNOWN",
        "top_score": None,
        "scores": [],
        "duration_sec": 0.0,
        "truncated": False,
        "latency_ms": 0,
        "agreement": "unavailable",
        "reference_fusion": None,
        "error": None,
    }


def predict(audio_path: str | AudioSource) -> dict:
    """同一份音訊另做情緒分類；出錯只影響附加功能，不影響原本判讀。"""
    result = empty_result()
    started = time.perf_counter()
    stage = "解碼音訊"
    try:
        samples = AudioSource.from_input(audio_path).samples
        seconds = len(samples) / SAMPLE_RATE
        result["duration_sec"] = round(min(seconds, MAX_ANALYZE_SECONDS), 2)
        result["truncated"] = seconds > MAX_ANALYZE_SECONDS
        stage = "準備 16kHz WAV"
        import numpy as np
        samples = samples[:MAX_ANALYZE_SECONDS * SAMPLE_RATE]
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
        # 只檢查模型實際收到的片段，包含量化成零的極小振幅。
        if not pcm.any():
            result["skip_reason"] = "silent_window"
            return result
        # 使用官方支援的 16 kHz WAV 輸入；暫存檔自動銷毀，不上傳 Git。
        with tempfile.TemporaryDirectory(prefix="emotion2vec_") as folder:
            wav_path = Path(folder) / "input.wav"
            with wave.open(str(wav_path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(SAMPLE_RATE)
                wav.writeframes(pcm.tobytes())
            with _LOCK:
                stage = "載入 emotion2vec+ 模型"
                model = get_model()
                stage = "執行 emotion2vec+ 推論"
                output = model.generate(
                    input=str(wav_path), output_dir=folder,
                    granularity="utterance", extract_embedding=False,
                )
        stage = "解析情緒分數"
        result.update(parse_scores(output))
    except Exception as exc:
        _LOG.exception("emotion2vec+ 執行失敗（階段：%s）", stage)
        # UI uses only the exception class and stage, not filesystem paths or private details.
        result["error"] = f"emotion2vec+ 分析失敗（{stage}：{type(exc).__name__}）；請查看終端機錯誤。"
    finally:
        result["latency_ms"] = round((time.perf_counter() - started) * 1000)
    return result
