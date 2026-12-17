"""以 CPU 推論三類文字情緒。僅接受企劃指定的兩個模型。"""
from __future__ import annotations

import math
import os
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.contracts import TextSentiment

MODELS = {
    "distilbert": "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
    "xlmr": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
}
LABELS = ("positive", "neutral", "negative")
DEFAULT_MODEL = "xlmr"
MAX_TOKENS = 512
# 僅在模型回傳 LABEL_n 等編號時使用。兩個 config.json 的 0、2 定義相反。
ID_ORDER = {MODELS["distilbert"]: LABELS, MODELS["xlmr"]: LABELS[::-1]}
_model = None
_loaded_name = None
_lock = threading.Lock()


def model_id(name: str | None = None) -> str:
    key = (name or os.getenv("TEXT_MODEL", DEFAULT_MODEL)).strip()
    full_id = MODELS.get(key, key)
    if full_id not in ID_ORDER:
        raise ValueError("TEXT_MODEL 請設為 distilbert 或 xlmr")
    return full_id


def get_model(name: str | None = None):
    """同一模型只初始化一次。依序評測時釋放前一個模型，避免兩組權重常駐。"""
    global _model, _loaded_name
    full_id = model_id(name)
    with _lock:
        if _model is None or _loaded_name != full_id:
            from transformers import pipeline

            _model = None
            _loaded_name = None
            # XLM-R 直接使用原始 SentencePiece，避免離線轉換時誤觸 Mistral 警告。
            _model = pipeline("text-classification", model=full_id, framework="pt",
                              use_fast=full_id != MODELS["xlmr"],
                              device=-1, top_k=None, trust_remote_code=False)
            _loaded_name = full_id
        return _model


def parse_scores(raw, full_id: str) -> dict[str, float]:
    """pipeline 的單句輸出可能多包一層 list，分數也可能依高低排序。"""
    if len(raw) == 1 and isinstance(raw[0], list):
        raw = raw[0]
    scores = {}
    for row in raw:
        key = str(row["label"]).strip().lower().removeprefix("label_")
        if key in ("0", "1", "2"):
            key = ID_ORDER[full_id][int(key)]
        value = float(row["score"])
        if key not in LABELS or key in scores or not 0 <= value <= 1:
            raise ValueError("模型回傳未知、重複標籤或無效分數")
        scores[key] = value
    if set(scores) != set(LABELS) or not math.isclose(sum(scores.values()), 1.0, abs_tol=1e-4):
        raise ValueError("模型未回傳完整的三分類分數")
    return {key: scores[key] for key in LABELS}


def _was_truncated(model, text: str) -> bool | None:
    """用分類器本身的分詞設定查詢溢位，避免靠字數猜測。"""
    try:
        # pipeline 只回傳分類分數。額外分詞不建張量、不改共用 tokenizer 的長度上限。
        encoded = model.tokenizer(
            text, add_special_tokens=True, truncation=True, max_length=MAX_TOKENS,
            return_overflowing_tokens=True, return_attention_mask=False,
        )
        # XLM-R 的慢版直接提供溢出的 token，快版則將單句拆成多段。
        overflow = encoded.get("overflowing_tokens")
        if isinstance(overflow, list):
            return bool(overflow)
        chunks = encoded.get("overflow_to_sample_mapping")
        if isinstance(chunks, list) and chunks:
            return len(chunks) > 1
    except Exception:
        # 額外資訊不可讓已完成的分類失敗，也不將分詞器的例外內容交給前端。
        return None
    return None


def classify(text: str, name: str | None = None) -> TextSentiment:
    start = time.perf_counter()
    full_id = name or os.getenv("TEXT_MODEL", DEFAULT_MODEL)
    label = "neutral"
    scores = dict.fromkeys(LABELS, 0.0)
    error = None
    truncated = None
    try:
        full_id = model_id(name)
        if not text or not text.strip():
            raise ValueError("沒有可分析的文字")
        text = text.strip()
        model = get_model(full_id)
        raw = model(text, truncation=True, max_length=MAX_TOKENS)
        scores = parse_scores(raw, full_id)
        # 保留原始分類；門檻由 C 統一套用，避免把不確定的預測重複改標。
        label = max(scores, key=scores.get)
        truncated = _was_truncated(model, text)
    except Exception as exc:
        error = f"文字分類失敗（{type(exc).__name__}）：{exc}"
    return {"label": label, "scores": scores, "model_name": full_id, "truncated": truncated,
            "latency_ms": round(1000 * (time.perf_counter() - start)), "error": error}


def predict(text: str) -> TextSentiment:
    return classify(text)
