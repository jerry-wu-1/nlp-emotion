"""整合語音、文字與判讀模組。每次呼叫各自選取模式，不修改共用模型。"""
import logging
import os
import time

from . import contracts as c
from .asr_sensevoice import AudioSource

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


def _demo_emotion2vec(asr):
    """加權示範專用。稱讚與遲到刻意使兩個語音方向相反，以便觀察權重變化。"""
    top = "HAPPY" if asr["speech_emotion"] == "ANGRY" else asr["speech_emotion"]
    labels = [top] + [tag for tag in ("NEUTRAL", "HAPPY", "ANGRY") if tag != top][:2]
    rows = [{"label": tag, "raw_label": tag, "score": score}
            for tag, score in zip(labels, (0.80, 0.15, 0.05))]
    return {"model": "mock", "simulated": True, "label": top, "top_score": rows[0]["score"],
            "scores": rows, "truncated": False, "duration_sec": asr["duration_sec"],
            "latency_ms": 0, "error": None}


def _learned_comparison(mode, asr, ev, sentiment):
    """使用同一份推論的分數，不以模擬標籤或舊的規則補足缺值。"""
    if "mock" in mode.values():
        return {"error": "模擬模式只展示規則。請用實際模型分析錄音，才能比較 F、I、L19。"}
    if asr.get("error") or not (asr.get("text") or "").strip() or asr.get("language") == "nospeech":
        return {"error": "尚未取得有效語音，請換一段清楚的短句。"}
    if ev is None:
        return {"error": "啟用 emotion2vec+ base 後即可比較三個模型。"}
    if os.getenv("TEXT_SCRIPT", "cn").strip().lower() != "cn":
        return {"error": "融合模型使用簡體輸入訓練，請設 TEXT_SCRIPT=cn 後重啟。"}
    try:
        from .dl_fusion import compare
        return compare(asr, ev, sentiment)
    except Exception:
        log.exception("無法執行已訓練的融合模型")
        return {"error": "融合模型無法載入或計算，請檢查推論權重與終端機訊息。"}


def analyze(audio_path: str | AudioSource, *, strategy: str | None = None,
            sense_weight: float = 0.4, compare_models: bool = False) -> c.PipelineResult:
    """未指定策略時沿用命令列環境。網頁選擇僅影響當次請求。"""
    if strategy is None:
        legacy = os.getenv("EMOTION2VEC_FUSION", "compare").lower()
        strategy = "consensus" if legacy == "consensus" else "compare"
    if strategy == "weighted":
        from .fusion import validate_weight, weighted_fusion
        validate_weight(sense_weight)
    elif strategy not in ("compare", "consensus"):
        raise ValueError("不支援的語音融合策略。")
    start = time.perf_counter()
    mode = modes()
    source = AudioSource.from_input(audio_path)
    try:
        if mode["asr"] == "mock":
            asr = c.mock_transcribe(source.path)
        else:
            from .asr_sensevoice import transcribe
            collect = (compare_models and "mock" not in mode.values()
                       and os.getenv("EMOTION2VEC_ENABLED") == "1")
            asr = transcribe(source, collect_scores=True) if collect else transcribe(source)
    except Exception as exc:
        log.exception("無法啟動語音模組")
        asr = {**c.MOCK_ASR["silence"], "raw_output": "", "duration_sec": 0.0,
               "error": f"語音模組執行失敗（{type(exc).__name__}）"}
    t1 = time.perf_counter()
    text = "" if asr["error"] or asr["language"] == "nospeech" else asr["text"]
    pre, sentiment = analyze_text(text, mock=mode["text"] == "mock")
    t2 = time.perf_counter()
    # 僅累計實際呼叫時間。第二模型失敗及共識模式再次融合也分別歸帳。
    elapsed = {"fusion": 0.0, "emotion2vec": 0.0}

    def timed(stage, function, *args):
        before = time.perf_counter()
        try:
            return function(*args)
        finally:
            elapsed[stage] += time.perf_counter() - before

    try:
        if mode["fusion"] == "mock" and not (asr["error"] or sentiment["error"] or pre["is_empty"]):
            fuse = c.mock_fuse
        else:
            from .fusion import fuse
        result = timed("fusion", fuse, asr, sentiment)
    except Exception:
        log.exception("融合模組執行失敗")
        result = {"speech_polarity": "unknown", "text_polarity": "unknown",
                  "verdict": "UNDETERMINED", "verdict_zh": "無法判讀",
                  "sub_type": "FUSION_ERROR", "confidence": 0.0,
                  "rule_id": "R0", "explanation": "判讀失敗，請檢查融合模組。"}
    # 第二語音模型只提供補充資料，原始 fusion 保留供比較。
    extra = {}
    simulate = mode["asr"] == "mock" and strategy == "weighted"
    enabled = mode["asr"] == "real" and os.getenv("EMOTION2VEC_ENABLED", "0") == "1"
    if text and (enabled or simulate):
        try:
            from .fusion import SPEECH_POLARITY, fuse
            if simulate:
                ev = _demo_emotion2vec(asr)
            else:
                from .emotion2vec_plus import predict
                ev = dict(timed("emotion2vec", predict, source))
            sv_polarity = SPEECH_POLARITY.get(asr.get("speech_emotion", ""), "unknown")
            ev_polarity = SPEECH_POLARITY.get(ev.get("label"), "unknown")
            if ev.get("error") or ev_polarity == "unknown" or sv_polarity == "unknown":
                ev["agreement"] = "unavailable"
            elif sv_polarity == ev_polarity:
                ev["agreement"] = "agree"
            else:
                ev["agreement"] = "disagree"
            if strategy == "consensus" and ev["agreement"] == "disagree":
                alternate = timed("fusion", fuse, {**asr, "speech_emotion": "UNKNOWN"}, sentiment)
                extra["fusion_dual"] = alternate
            elif strategy == "consensus" and ev["agreement"] == "agree":
                extra["fusion_dual"] = result
            extra["emotion2vec"] = ev
        except Exception:
            log.exception("第二語音模型分析失敗，沿用 SenseVoice 結果")
            if strategy == "weighted":
                extra["emotion2vec"] = {"error": "emotion2vec+ 分析失敗。", "agreement": "unavailable"}
    if strategy == "weighted":
        decision, info = timed("fusion", weighted_fusion, asr, sentiment,
                               extra.get("emotion2vec"), sense_weight)
        if text and mode["asr"] == "real" and not enabled:
            info.update(fallback="emotion2vec+ 未啟用。", fallback_code="disabled")
        extra["weighted"] = info
        extra["fusion_dual"] = result if info["fallback"] else decision
    if compare_models:
        elapsed["learned"] = 0.0
        extra["learned"] = timed("learned", _learned_comparison, mode, asr,
                                 extra.get("emotion2vec"), sentiment)
    end = time.perf_counter()
    timing = {"asr": round((t1-start)*1000), "text": round((t2-t1)*1000),
              "emotion2vec": round(elapsed["emotion2vec"] * 1000),
              "fusion": round(elapsed["fusion"] * 1000), "total": round((end-start)*1000)}
    if compare_models:
        timing["learned"] = round(elapsed["learned"] * 1000)
    return {"asr": asr, "text_pre": pre, "text_sentiment": sentiment,
            "fusion": result, "timing_ms": timing, "mode": mode, **extra}
