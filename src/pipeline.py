"""整合語音、文字與判讀模組。每次呼叫各自選取模式，不修改共用模型。"""
import logging
import os
import time

from . import contracts as c

log = logging.getLogger(__name__)


def modes():
    return {part: "mock" if os.getenv("MOCK_" + part.upper()) == "1" else "real"
            for part in ("asr", "text", "fusion")}


def analyze_text(text: str, *, mock: bool | None = None) -> tuple[c.TextPre, c.TextSentiment]:
    """與語音流程共用的文字線，亦可用於 B 單獨展示。"""
    mock = modes()["text"] == "mock" if mock is None else mock
    pre = {"text_tw": "", "text_for_model": "", "is_empty": True}
    skipped = {"label": "neutral", "scores": dict.fromkeys(c.POLARITIES[:3], 0.0),
               "model_name": "", "latency_ms": 0, "error": None}
    try:
        if mock:
            pre = c.mock_normalize(text)
            predict = c.mock_predict
        else:
            from .text_preprocess import normalize, last_error
            from .text_sentiment import predict
            pre = normalize(text)
            if last_error():
                skipped["error"] = last_error()
        if pre["is_empty"]:
            return pre, skipped
        return pre, predict(pre["text_for_model"])
    except Exception as exc:
        log.exception("文字模組執行失敗")
        return pre, {**skipped, "error": f"文字模組執行失敗（{type(exc).__name__}）"}


def analyze(audio_path: str) -> c.PipelineResult:
    start = time.perf_counter()
    mode = modes()
    try:
        if mode["asr"] == "mock":
            transcribe = c.mock_transcribe
        else:
            from .asr_sensevoice import transcribe
        asr = transcribe(audio_path)
    except Exception as exc:
        log.exception("無法啟動語音模組")
        asr = {**c.MOCK_ASR["silence"], "raw_output": "", "duration_sec": 0.0,
               "error": f"語音模組執行失敗（{type(exc).__name__}）"}
    t1 = time.perf_counter()
    text = "" if asr["error"] or asr["language"] == "nospeech" else asr["text"]
    pre, sentiment = analyze_text(text, mock=mode["text"] == "mock")
    t2 = time.perf_counter()
    try:
        if mode["fusion"] == "mock" and not (asr["error"] or sentiment["error"] or pre["is_empty"]):
            fuse = c.mock_fuse
        else:
            from .fusion import fuse
        result = fuse(asr, sentiment)
    except Exception:
        log.exception("融合模組執行失敗")
        result = {"speech_polarity": "unknown", "text_polarity": "unknown",
                  "verdict": "UNDETERMINED", "verdict_zh": "無法判讀",
                  "sub_type": "FUSION_ERROR", "confidence": 0.0,
                  "rule_id": "R0", "explanation": "判讀失敗，請檢查融合模組。"}
    # Optional second speech classifier: never replace the original ASR result.
    # Compare speech polarity only: score scales of SenseVoice and emotion2vec+ differ.
    extra = {}
    if os.getenv("EMOTION2VEC_ENABLED", "0") == "1" and mode["asr"] == "real" and not asr.get("error") and text:
        try:
            from .emotion2vec_plus import predict
            from .fusion import SPEECH_POLARITY, fuse
            ev = predict(audio_path)
            sv_polarity = SPEECH_POLARITY.get(asr.get("speech_emotion", ""), "unknown")
            ev_polarity = SPEECH_POLARITY.get(ev["label"], "unknown")
            if ev["error"]:
                ev["agreement"] = "unavailable"
            elif ev_polarity == "unknown" or sv_polarity == "unknown":
                ev["agreement"] = "unavailable"
            elif sv_polarity == ev_polarity:
                ev["agreement"] = "agree"
            else:
                ev["agreement"] = "disagree"
            # Conservative consensus mode: model disagreement => speech unknown => R0.
            # Off by default so the published experimental baseline stays unchanged.
            consensus = os.getenv("EMOTION2VEC_FUSION", "compare").lower() == "consensus"
            if consensus and ev["agreement"] == "disagree":
                alternate = fuse({**asr, "speech_emotion": "UNKNOWN"}, sentiment)
                extra["fusion_dual"] = alternate
            elif consensus and ev["agreement"] == "agree":
                extra["fusion_dual"] = result
            extra["emotion2vec"] = ev
        except Exception:
            log.exception("第二語音模型分析失敗，沿用 SenseVoice 結果")
    end = time.perf_counter()
    timing = {"asr": round((t1-start)*1000), "text": round((t2-t1)*1000),
              "fusion": round((end-t2)*1000), "total": round((end-start)*1000)}
    return {"asr": asr, "text_pre": pre, "text_sentiment": sentiment,
            "fusion": result, "timing_ms": timing, "mode": mode, **extra}
