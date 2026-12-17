"""四個模組的資料格式。此檔及示範資料皆不需下載模型。"""
from pathlib import Path
from typing import TypedDict

SPEECH_EMOTIONS = ["HAPPY", "SAD", "ANGRY", "NEUTRAL", "FEARFUL",
                   "DISGUSTED", "SURPRISED", "UNKNOWN"]
POLARITIES = ["positive", "neutral", "negative", "unknown"]
VERDICTS = ["CONSISTENT", "NEUTRAL_FLAT", "CONFLICT", "UNDETERMINED"]


class _OptionalASRFields(TypedDict, total=False):
    emotion_scores: dict[str, float]


class ASRResult(_OptionalASRFields):
    audio_path: str
    language: str
    speech_emotion: str
    events: list[str]
    text: str
    raw_output: str
    duration_sec: float
    latency_ms: int
    error: str | None


class TextPre(TypedDict):
    text_tw: str
    text_for_model: str
    is_empty: bool


class _OptionalTextFields(TypedDict, total=False):
    truncated: bool | None


class TextSentiment(_OptionalTextFields):
    label: str
    scores: dict[str, float]
    model_name: str
    latency_ms: int
    error: str | None


class FusionResult(TypedDict):
    speech_polarity: str
    text_polarity: str
    verdict: str
    verdict_zh: str
    sub_type: str
    confidence: float
    rule_id: str
    explanation: str


class WeightedResult(TypedDict):
    sense_weight: float
    scores: dict[str, float]
    polarity: str
    fallback: str
    fallback_code: str


class _OptionalResults(TypedDict, total=False):
    emotion2vec: dict
    fusion_dual: FusionResult
    weighted: WeightedResult
    learned: dict


class PipelineResult(_OptionalResults):
    asr: ASRResult
    text_pre: TextPre
    text_sentiment: TextSentiment
    fusion: FusionResult
    timing_ms: dict[str, int]
    mode: dict[str, str]


def _asr(emo, text, events=("Speech",), lang="zh") -> ASRResult:
    tags = "".join(f"<|{event}|>" for event in events)
    return {"audio_path": "", "language": lang, "speech_emotion": emo,
            "events": list(events), "text": text,
            "raw_output": f"<|{lang}|><|{emo}|>{tags}<|withitn|>{text}",
            "duration_sec": 3.0, "latency_ms": 0, "error": None}


MOCK_ASR = {
    "sarcasm": _asr("ANGRY", "你真的是太厉害了，又迟到一个小时。"),
    "happy": _asr("HAPPY", "今天考试过了，好开心！", ("Laughter", "Speech")),
    "flat": _asr("NEUTRAL", "明天早上九点在三楼开会。"),
    "sad": _asr("SAD", "我的猫昨天走了。"),
    "bitter": _asr("HAPPY", "完蛋了，报告又被退回来了，哈哈。"),
    "silence": _asr("UNKNOWN", "", (), "nospeech"),
}
_DEMO_TW = dict(zip([v["text"] for v in MOCK_ASR.values()], [
    "你真的是太厲害了，又遲到一個小時。", "今天考試過了，好開心！",
    "明天早上九點在三樓開會。", "我的貓昨天走了。", "完蛋了，報告又被退回來了，哈哈。", "",
]))


def mock_transcribe(audio_path) -> ASRResult:
    name = Path(str(audio_path)).stem.lower()
    key = next((k for k in MOCK_ASR if k in name), "flat")
    result = MOCK_ASR[key]
    return {**result, "audio_path": str(audio_path), "events": result["events"].copy()}


def mock_normalize(text) -> TextPre:
    text = (text or "").strip()
    return {"text_tw": _DEMO_TW.get(text, text), "text_for_model": text, "is_empty": not text}


def mock_predict(text) -> TextSentiment:
    # 固定範例特意讓稱讚句觸發 R3。這些分數不列入評測。
    pos = any(w in text for w in ("开心", "開心", "厉害", "厲害", "過了", "过了"))
    neg = any(w in text for w in ("走了", "完蛋", "退回", "難過", "难过"))
    label = "positive" if pos and not neg else "negative" if neg else "neutral"
    scores = {"positive": 0.1, "neutral": 0.1, "negative": 0.1}
    scores[label] = 0.8
    return {"label": label, "scores": scores, "model_name": "mock",
            "latency_ms": 0, "error": None}


def mock_fuse(asr, text_sent) -> FusionResult:
    return {"speech_polarity": "neutral", "text_polarity": text_sent["label"],
            "verdict": "NEUTRAL_FLAT", "verdict_zh": "（模擬）單邊中立",
            "sub_type": "MOCK", "confidence": 0.5, "rule_id": "MOCK",
            "explanation": "固定的模擬結果，僅供介面測試。"}
