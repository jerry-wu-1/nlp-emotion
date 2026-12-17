"""文字與語氣的規則式融合。confidence 僅表示文字分類器的最高分。"""

from math import isclose

from .contracts import ASRResult, FusionResult, TextSentiment, WeightedResult

TEXT_CONF_MIN = 0.60
SPEECH_POLARITY = {
    "HAPPY": "positive",
    "SAD": "negative",
    "ANGRY": "negative",
    "FEARFUL": "negative",
    "DISGUSTED": "negative",
    "NEUTRAL": "neutral",
    "SURPRISED": "neutral",  # 驚訝可正可負，先歸中立
}
ZH = {"positive": "正面", "neutral": "中立", "negative": "負面"}


def fuse(asr: ASRResult, text_sent: TextSentiment) -> FusionResult:
    """正式介面。門檻實驗另傳參數，避免修改共用狀態。"""
    return fuse_at_threshold(asr, text_sent, TEXT_CONF_MIN)


def fuse_at_threshold(asr: ASRResult, text_sent: TextSentiment, threshold: float) -> FusionResult:
    return _apply_rules(asr, text_sent, threshold, _speech_polarity(asr))


def _speech_polarity(asr):
    tag = asr.get("speech_emotion", "") if isinstance(asr, dict) else ""
    return SPEECH_POLARITY.get(str(tag).upper(), "unknown")


def validate_weight(sense_weight):
    if (isinstance(sense_weight, bool) or not isinstance(sense_weight, (int, float))
            or not 0 <= sense_weight <= 1):
        raise ValueError("SenseVoice 權重須為 0 至 1 的有限數值。")


def weighted_fusion(asr: ASRResult, text_sent: TextSentiment, ev: dict | None,
                    sense_weight: float = 0.4) -> tuple[FusionResult, WeightedResult]:
    """只合併語音方向。文字的分數、信心門檻與判讀規則沿用原始流程。"""
    validate_weight(sense_weight)
    info: WeightedResult = {"sense_weight": sense_weight, "scores": {}, "polarity": "unknown",
                            "fallback": "", "fallback_code": ""}

    def fallback(code, reason):
        info.update(fallback=reason, fallback_code=code)
        return fuse(asr, text_sent), info

    sense = _speech_polarity(asr)
    if not asr or asr.get("error"):
        return fallback("asr_error", "語音辨識未完成。")
    if asr.get("language") == "nospeech" or not str(asr.get("text") or "").strip():
        return fallback("no_speech", "沒有可用的語音。")
    if sense == "unknown":
        return fallback("missing_sense", "缺少有效的 SenseVoice 語音標籤。")
    if not isinstance(ev, dict):
        return fallback("unavailable", "未取得 emotion2vec+ 結果。")
    if ev.get("enabled") is False:
        return fallback("disabled", "emotion2vec+ 未啟用。")
    if ev.get("skip_reason") == "silent_window":
        window = "前 30 秒" if ev.get("truncated") else "分析片段"
        return fallback("silent_window", f"{window}無有效訊號。")
    if ev.get("error"):
        return fallback("model_error", "emotion2vec+ 分析失敗。")

    # UNKNOWN 不計入分母，避免其占比改變兩個模型的實際權重。
    known = dict.fromkeys(ZH, 0.0)
    try:
        for row in ev["scores"]:
            direction = SPEECH_POLARITY.get(str(row["label"]).upper())
            if direction:
                value = float(row["score"])
                if not 0 <= value <= 1:
                    raise ValueError
                known[direction] += value
    except (KeyError, TypeError, ValueError, OverflowError):
        return fallback("invalid_scores", "emotion2vec+ 分數無效。")
    total = sum(known.values())
    if not total:
        return fallback("invalid_scores", "emotion2vec+ 沒有可用的已知情緒分數。")

    scores = {key: sense_weight * (key == sense) + (1 - sense_weight) * (value / total)
              for key, value in known.items()}
    highest = max(scores.values())
    winners = [key for key, value in scores.items() if isclose(value, highest, rel_tol=0, abs_tol=1e-12)]
    info["scores"] = scores
    if len(winners) == 1:
        info["polarity"] = winners[0]
    decision = _apply_rules(asr, text_sent, TEXT_CONF_MIN, info["polarity"])
    if decision["sub_type"] == "UNKNOWN_EMOTION":
        decision.update(sub_type="WEIGHTED_TIE", explanation="加權語音方向並列最高，無法判讀。")
    return decision, info


def weight_sweep(asr: ASRResult, text_sent: TextSentiment,
                 ev: dict | None) -> list[tuple[FusionResult, WeightedResult]]:
    """網頁和評測共用同一批推論結果。索引即 SenseVoice 的整數百分比。"""
    return [weighted_fusion(asr, text_sent, ev, i / 100) for i in range(101)]


def _apply_rules(asr, text_sent, threshold, speech_polarity) -> FusionResult:
    speech, text, score = "unknown", "unknown", 0.0

    def result(rule, verdict, caption, subtype, why):
        return {
            "speech_polarity": speech, "text_polarity": text,
            "verdict": verdict, "verdict_zh": caption, "sub_type": subtype,
            "confidence": score, "rule_id": rule, "explanation": why,
        }

    def unavailable(subtype, why):
        return result("R0", "UNDETERMINED", "無法判讀", subtype, why)

    if not isinstance(asr, dict) or asr.get("error"):
        return unavailable("ASR_ERROR", "語音辨識未完成，請檢查音檔與模型。")
    if asr.get("language") == "nospeech" or not str(asr.get("text") or "").strip():
        return unavailable("NO_SPEECH", "沒有可分析的逐字稿，請重新錄音。")
    speech = speech_polarity
    if not isinstance(text_sent, dict) or text_sent.get("error"):
        return unavailable("TEXT_ERROR", "文字模型未完成分類，無法比較兩種情緒。")
    label = str(text_sent.get("label", "")).lower()
    try:
        scores = {key: float(text_sent["scores"][key]) for key in ZH}
        if (label not in scores or not all(0 <= n <= 1 for n in scores.values())
                or scores[label] <= 0 or scores[label] != max(scores.values())):
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError):
        return unavailable("INVALID_SCORES", "無有效的文字三分類分數。")

    score = scores[label]
    text = "neutral" if score < threshold else label
    if speech == "unknown":
        return unavailable("UNKNOWN_EMOTION", "語氣標籤不明，僅能參考文字分析。")

    if speech == text and text != "neutral":
        return result("R1", "CONSISTENT", "情緒一致", "BOTH_" + text.upper(),
                      f"文字（{score:.2f}）和語氣都偏{ZH[text]}。")
    if "neutral" in (speech, text):
        both = speech == text
        caption = "文字與語氣皆中立" if both else "單邊中立"
        why = f"文字為{ZH[text]}，語氣為{ZH[speech]}。"
        if score < threshold:
            caption = "文字信心偏低"
            why = f"文字最高分 {score:.3f} 低於門檻 {threshold:.2f}，融合時先當作中立。語氣為{ZH[speech]}。"
        return result("R2", "NEUTRAL_FLAT", caption, "BOTH_NEUTRAL" if both else "ONE_NEUTRAL", why)
    if text == "positive":
        return result("R3", "CONFLICT", "語氣與文字衝突（疑似反諷）", "SARCASM_SUSPECTED",
                      f"文字偏正面（{score:.2f}），語氣偏負面。是否為反話仍要看上下文。")
    return result("R4", "CONFLICT", "語氣與文字衝突（可能是苦笑或自嘲）", "BITTER_LAUGH",
                  f"文字偏負面（{score:.2f}），語氣偏正面。也可能是在開玩笑。")
