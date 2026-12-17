"""第三階段 F、I、L19。三者共用一筆輸入，分別輸出聲文關係。"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import logging
from pathlib import Path

# 事先固定第一輪、種子 11、完整反比加權、以三類 Macro-F1 選回合。
_FILE = Path(__file__).with_name("phase3_weights.json")
_SHA256 = "e4c95743e76ff88de04d9bbb8e929b75c75e70d7a4ec7ffb67761ee5a2715cc0"
_CLASSES = ("consistent", "neutral", "conflict")
_TEXT = ("positive", "neutral", "negative")
# 沿用訓練時的對照表。未知類別及非情緒詞的質量都留在第 4 維。
_POLARITY = {"HAPPY": 0, "NEUTRAL": 1, "SURPRISED": 1,
             "SAD": 2, "ANGRY": 2, "FEARFUL": 2, "DISGUSTED": 2}
_SENSE_TAGS = set(_POLARITY) | {"OTHER", "EMO_UNKNOWN"}


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("invalid score")
    return float(value)


def _voice(pairs):
    pairs = [(label, _number(value)) for label, value in pairs]
    total = sum(v for _, v in pairs)
    if not 0 < total <= 1.00001:
        raise ValueError("invalid score mass")
    # 與離線擷取一致，只修正浮點捨入造成的微量超出。
    scale = total + 1e-15 if total > 1 else 1.0
    parts = [0., 0., 0.]
    for label, score in pairs:
        if label in _POLARITY:
            parts[_POLARITY[label]] += score / scale
    return parts + [max(0., 1 - sum(parts))]


def _features(asr, ev, sentiment):
    sv = asr["emotion_scores"]
    if set(sv) != _SENSE_TAGS:
        raise ValueError("missing SenseVoice scores")
    ev_rows = [(r["label"], r["score"]) for r in ev["scores"]]
    if any(tag not in _POLARITY and tag != "UNKNOWN" for tag, _ in ev_rows):
        raise ValueError("invalid emotion2vec+ labels")
    voice = _voice(sv.items()) + _voice(ev_rows)
    if sum(value for _, value in ev_rows) < 0.90:
        raise ValueError("incomplete emotion2vec+ distribution")
    scores = sentiment["scores"]
    text = [_number(scores[key]) for key in _TEXT]
    if set(scores) != set(_TEXT) or abs(sum(text) - 1) >= 1e-5:
        raise ValueError("invalid text scores")
    return voice + text


def _is_base(model):
    # 本機離線版會用 ModelScope 的快取目錄取代正式 ID。
    path = str(model).replace("\\", "/").rstrip("/")
    return path == "iic/emotion2vec_plus_base" or (
        path.split("/")[-3:-1] == ["iic--emotion2vec_plus_base", "snapshots"]
    )


@lru_cache(maxsize=1)
def _load():
    import torch

    # JSON 不執行外部程式碼。允許 Windows checkout 轉換換行符號。
    raw = _FILE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != _SHA256:
        raise ValueError("invalid fusion weights")
    data = json.loads(raw)
    for item in data["models"].values():
        item["state"] = {key: torch.tensor(value, dtype=torch.float32, device="cpu")
                         for key, value in item["state"].items()}
    return data


def _result(logits, epoch):
    row = logits[0].double()
    top = row.max()
    tied = (top - row <= 1e-12).sum().item() != 1
    label = "undetermined" if tied else _CLASSES[row.argmax().item()]
    return {"label": label, "scores": logits[0].softmax(-1).tolist(), "epoch": epoch}


def _predict(features):
    import torch
    from torch.nn.functional import linear, relu

    data = _load()
    with torch.inference_mode():
        x = torch.tensor([features], dtype=torch.float32, device="cpu")
        products = torch.stack([x[:, i] * x[:, j] for i, j in data["products_zero_based"]], dim=1)
        results = {}
        for code, item in data["models"].items():
            state = item["state"]

            def layer(name, values):
                return linear(values, state[name + ".weight"], state[name + ".bias"])

            if code == "L19":
                logits = layer("main", torch.cat((x, products), dim=1))
            else:
                values = x
                if code == "I":
                    # 兩個輔助分類頭只在訓練時使用。
                    audio = relu(layer("a", x[:, :8]))
                    text = relu(layer("t", x[:, 8:]))
                    values = torch.cat((audio, text, products), dim=1)
                logits = layer("main.2", relu(layer("main.0", values)))
            results[code] = _result(logits, item["epoch"])
        return results


def _unavailable(message):
    return {"features": [], "models": {}, "error": message}


def compare(asr, ev, sentiment):
    """傳回 11 維輸入和各模型的 [一致、中立、衝突] 分數，不更動原版判讀。"""
    if not all(isinstance(x, dict) for x in (asr, ev, sentiment)):
        return _unavailable("需要完整的兩個語音模型和文字模型分數。")
    if any(x.get("simulated") for x in (asr, ev, sentiment)) or (
        ev.get("model") == "mock" or sentiment.get("model_name") == "mock"
    ):
        return _unavailable("模擬資料不進行深度學習判讀。")
    if any(x.get("error") for x in (asr, ev, sentiment)):
        return _unavailable("基礎模型分析失敗，無法比較。")
    text = asr.get("text")
    if asr.get("language") == "nospeech" or not isinstance(text, str) or not text.strip():
        return _unavailable("沒有可分析的逐字稿。")
    if ev.get("truncated"):
        return _unavailable("兩個語音模型分析的長度不同，請使用 30 秒內的錄音。")
    if ev.get("skip_reason") or not ev.get("scores"):
        return _unavailable("沒有可用的 emotion2vec+ 分數。")
    if not _is_base(ev.get("model")):
        return _unavailable("這組權重需要 emotion2vec+ base。")
    if sentiment.get("model_name") != "cardiffnlp/twitter-xlm-roberta-base-sentiment":
        return _unavailable("這組權重需要 XLM-RoBERTa 文字模型。")
    if not asr.get("emotion_scores"):
        return _unavailable("無法取得 SenseVoiceSmall 選標籤前的分數。")
    try:
        features = _features(asr, ev, sentiment)
    except (KeyError, ValueError, AttributeError, TypeError):
        return _unavailable("模型分數缺漏或無效，無法比較。")
    try:
        models = _predict(features)
    except (ImportError, OSError, ValueError, RuntimeError):
        logging.getLogger(__name__).exception("聲文分類模型載入或推論失敗")
        return _unavailable("無法執行融合模型，請檢查 PyTorch 與權重檔。")
    return {"features": features, "models": models, "error": None}
