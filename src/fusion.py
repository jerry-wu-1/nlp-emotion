"""文字與語氣的規則式融合。confidence 僅表示文字分類器的最高分。"""

from .contracts import ASRResult, FusionResult, TextSentiment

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
    speech = SPEECH_POLARITY.get(str(asr.get("speech_emotion", "")).upper(), "unknown")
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
