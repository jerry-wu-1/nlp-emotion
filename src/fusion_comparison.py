"""呈現同一筆錄音的固定規則與三種聲文分類結果。"""
from html import escape

_LABELS = {"consistent": "一致", "neutral": "中立", "conflict": "衝突"}
_RULES = {"CONSISTENT": "consistent", "NEUTRAL_FLAT": "neutral", "CONFLICT": "conflict"}
_NAMES = {"F": "基礎 MLP", "I": "雙分支 MLP", "L19": "線性分類"}
_POLARITY = {"positive": "正面", "neutral": "中立", "negative": "負面"}


def _heading(name, label):
    key = label if label in _LABELS else "undetermined"
    return (f'<div class="fc-head"><strong>{name}</strong>'
            f'<span class="relation fc-{key}">{_LABELS.get(key, "無法判讀")}</span></div>')


def _rule_card(rule, label):
    speech = _POLARITY.get(rule.get("speech_polarity"), "未知")
    text = _POLARITY.get(rule.get("text_polarity"), "未知")
    code = escape(str(rule.get("rule_id", "")))
    return ('<div class="fc-method" data-model="rule">' + _heading("原版規則", label)
            + f'<div class="fc-pair">SenseVoice 語氣<b>{speech}</b></div>'
              f'<div class="fc-pair">文字判讀<b>{text}</b></div>'
              f'<div class="fc-pair">固定規則<b>{code}</b></div></div>')


def _model_card(code, model):
    rows = []
    for (key, name), score in zip(_LABELS.items(), model["scores"]):
        percent = f"{score:.1%}"
        rows.append(f'<div class="fc-score fc-{key}"><span>{name}</span>'
                    f'<i aria-hidden="true"><i style="width:{percent}"></i></i><b>{percent}</b></div>')
    return (f'<div class="fc-method" data-model="{code}">'
            + _heading(f"{code} · {_NAMES[code]}", model["label"]) + "".join(rows) + "</div>")


def _details(models, features):
    rows = []
    for name, values in (("SenseVoiceSmall", features[:4]), ("emotion2vec+", features[4:8]),
                         ("XLM-RoBERTa", features[8:])):
        cells = "".join(f"<td>{value:.2%}</td>" for value in values)
        if len(values) == 3:
            cells += "<td>—</td>"
        rows.append(f'<tr><th scope="row">{name}</th>{cells}</tr>')
    epochs = "、".join(f'{code} 第 {int(models[code]["epoch"])} 回合' for code in _NAMES)
    return f"""<details class="fc-info"><summary>輸入分數與模型設定</summary>
      <div class="fc-scroll"><table><thead><tr><th>基礎模型</th><th>正面</th><th>中立</th>
      <th>負面</th><th>未分配</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
      <div>原版看 SenseVoice 語氣標籤，文字最高分低於 60% 時視為中立。上表把驚訝歸為中立，保留未分配給三類的分數。</div>
      <div>F 使用上表 11 個分數。I 和 L19 再加入 8 個語音與文字的乘積。I 分開處理語音和文字，訓練時另學習兩者的情緒方向。</div>
      <div>第三階段第 1 輪，種子 11，反比加權，以 Macro-F1 選回合（{epochs}）。
      各模型取最高分判讀，百分比是這段錄音的分類分數，不能當作準確率。</div></details>"""


def render_comparison(rule, learned):
    if not learned:
        return ""
    title = '<strong class="fc-title">聲文關係比較</strong>'
    if learned.get("error"):
        return (f'<section class="fusion-compare fc-unavailable">{title}'
                f'<span>F、I、L19 暫無結果。{escape(learned["error"])}</span></section>')
    models = learned["models"]
    label = _RULES.get(rule["verdict"])
    changed = [key for key in _NAMES if models[key]["label"] != label]
    if not label or any(model["label"] not in _LABELS for model in models.values()):
        note = "部分方法無法判讀"
    elif changed:
        note = "、".join(changed) + " 與原版不同"
    else:
        note = "四種方法都判為" + _LABELS[label]
    cards = _rule_card(rule, label) + "".join(_model_card(k, models[k]) for k in _NAMES)
    return (f'<section class="fusion-compare"><div class="fc-heading">{title}'
            f'<span>{note}</span><span class="fc-note">手動加權只改變上方判讀</span></div>'
            f'<div class="fc-grid">{cards}</div>'
            + _details(models, learned["features"]) + '</section>')
