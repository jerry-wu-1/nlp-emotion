"""聲情對照。預設完整模型，--text-only 只模擬語音，--demo 免下載模型。"""
from __future__ import annotations

import argparse
from collections import Counter
import os
import json
import time
from html import escape
from pathlib import Path

from src.asr_sensevoice import TAG, AudioSource
from src.contracts import SPEECH_EMOTIONS
from src.explain_features import text_clues, extract_acoustic_features
from src.evaluation_ui import render_evaluation
from src.fusion import weight_sweep, weighted_fusion
from src.fusion_comparison import render_comparison
from src.pipeline import analyze, analyze_text, modes

ROOT = Path(__file__).resolve().parent
NAMES = {"positive": "正面", "neutral": "中立", "negative": "負面"}
TONE = {"HAPPY": "開心", "SAD": "難過", "ANGRY": "生氣", "NEUTRAL": "平淡",
        "FEARFUL": "害怕", "DISGUSTED": "厭惡", "SURPRISED": "驚訝", "UNKNOWN": "無法辨識"}
EXAMPLES = {"稱讚與遲到": "sarcasm", "通過考試": "happy", "會議通知": "flat",
            "失去寵物": "sad", "苦笑自嘲": "bitter", "沒有說話": "silence"}
SENTENCES = ["今天考試過了，好開心！", "明天早上九點在三樓開會。", "我的貓昨天走了。",
             "太棒了，今天又要重做整份報告。"]


def esc(value):
    return escape(str(value), quote=True)


# 內嵌圖示，避免額外載入字型。
ICONS = {
    "speech": "M2 10v4m4-9v14m4-17v20m4-15v10m4-12v14m4-9v4",
    "voice": "M3 12h4l3-9 4 18 3-9h4",
    "text": "M4 6V4h16v2M12 4v16m-4 0h8",
    "sound": "M4 19v-5m5 5V8m6 11V4m5 15V10",
    "clues": "M16 10a6 6 0 1 1-12 0 6 6 0 1 1 12 0Zm-2 5 6 6",
}


def icon(name):
    return (f'<svg class="symbol {name}" viewBox="0 0 24 24" aria-hidden="true" fill="none" '
            f'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            f'<path d="{ICONS[name]}"/></svg>')


def heading(kind, title, caption=""):
    hint = f'<span class="caption">{esc(caption)}</span>' if caption else ""
    return f'<h2 class="card-heading">{icon(kind)}{esc(title)}{hint}</h2>'


def score_bar(label, score, color):
    pct = float(score) * 100
    return (f'<div class="bar"><span>{esc(label)}</span><div class="track">'
            f'<div class="{color}" style="width:{pct:.3f}%"></div></div><b>{pct:.1f}%</b></div>')


def text_model_name(model_id=""):
    # 沿用文字分類實驗選擇的模型。
    model = model_id or os.getenv("TEXT_MODEL", "")
    return "DistilBERT" if "distilbert" in model.lower() else "XLM-RoBERTa"


def render_text_evidence(pre, sent, *, standalone=False, clipped=False):
    title = text_model_name(sent["model_name"])
    html = '<section class="result">' + heading("text", title, "文字分類")
    if sent["error"]:
        return html + '<div class="notice">文字分類未完成，請檢查 OpenCC 與模型設定。</div></section>'
    if pre["is_empty"]:
        return html + '<div class="muted">沒有可供分類的文字。</div></section>'
    if standalone:
        html += f'<div class="quote">{esc(pre["text_tw"])}</div>'
    limits = []
    if clipped:
        limits.append("輸入僅取前 5,000 字")
    if sent.get("truncated"):
        limits.append("分類僅取前 512 個 token（含特殊符號）")
    html += f'<div class="prediction">{NAMES[sent["label"]]}</div>'
    if limits:
        html += f'<div class="limit-note">{" · ".join(limits)}</div>'
    html += "".join(score_bar(name, sent["scores"][key], key) for key, name in NAMES.items())
    html += ('<details><summary>前處理文字與耗時</summary>'
             f'<div class="model-input">{esc(pre["text_for_model"])}</div>'
             f'<div>{esc(sent["model_name"])} · {int(sent["latency_ms"])} ms</div></details>')
    return html + '</section>'


def render_speech_evidence(asr, *, simulated=False, speech_polarity=None):
    """顯示 SenseVoice 的原始情緒標籤和彙整依據，不捏造語音信心分數。"""
    emotions = [tag for tag in TAG.findall(asr.get("raw_output") or "")
                if tag in SPEECH_EMOTIONS and tag != "UNKNOWN"]
    selected = str(asr.get("speech_emotion") or "UNKNOWN").upper()
    chips = "".join(
        f'<span class="speech-chip">{esc(TONE.get(tag, tag))} · {esc(tag)} ×{n}</span>'
        for tag, n in Counter(emotions).items()
    ) or '<span class="muted">無情緒標籤</span>'
    if asr.get("error"):
        explanation = "語音分析未完成。"
    elif not emotions:
        explanation = "模型沒有回傳可用的情緒標籤。"
    elif all(tag == "NEUTRAL" for tag in emotions):
        explanation = "所有標籤都是中立。"
    elif len(emotions) == 1:
        explanation = "直接採用唯一的有效標籤。"
    else:
        explanation = "取出現最多次的非中立標籤，同票取最早出現者。"
    events = "、".join(esc(event) for event in asr.get("events", [])) or "無"
    mock_notice = "此為模擬標籤，非真實錄音推論。" if simulated else ""
    return (
        '<section class="result">'
        + heading("speech", "SenseVoiceSmall", "語音標籤")
        + f'<div class="prediction">{esc(TONE.get(selected, "無法辨識"))} · {esc(selected)}</div>'
        f'<div>語音方向：{esc(NAMES.get(speech_polarity, "無法判讀"))}</div>'
        f'<div class="speech-chips">{chips}</div>'
        '<details><summary>標籤與聲音事件</summary>'
        f'<div>{explanation}標籤次數不能當成信心百分比。{mock_notice}</div>'
        f'<div>聲音事件（不計票）：{events}</div></details></section>'
    )


def evidence_row(label, value):
    return f'<div class="evidence-row"><span>{esc(label)}</span><b>{esc(value)}</b></div>'


def acoustic_summary(feats):
    def fmt(key, unit, decimals=1):
        value = feats.get(key)
        return "無法估計" if value is None else f"{value:.{decimals}f} {unit}"

    measurements = (
        ("音高中位數", fmt("pitch_median_hz", "Hz")),
        ("平均音訊能量", fmt("rms_dbfs", "dBFS")),
        ("推估停頓", f'{feats["pause_count"]} 次，約 {feats["pause_total_s"]:.2f} 秒'),
        ("中文語速估計", fmt("chinese_chars_per_s", "字／秒", 2)),
    )
    return (
        "".join(evidence_row(*pair) for pair in measurements)
        + '<details><summary>音高與能量起伏</summary>'
        + evidence_row("音高起伏（P90 − P10）", fmt("pitch_spread_hz", "Hz"))
        + evidence_row("音高取樣範圍", f'前 {feats["pitch_analyzed_s"]:.1f} 秒')
        + evidence_row("能量起伏（P90／P10）", fmt("energy_spread_db", "dB"))
        + '<div>停頓以低能量持續至少 0.16 秒估算。語速依逐字稿中文字數估算。'
          '錄音設備與距離會影響能量。這些統計不參與融合。</div></details>'
    )


def render_extra_evidence(audio_path, asr, text, *, simulated=False):
    """僅呈現額外統計，不影響分類或融合。"""
    rows = "".join(evidence_row(title, "、".join(terms) or "未檢出")
                   for title, terms in text_clues(text).items())
    text_card = (
        '<section class="result">' + heading("clues", "文字線索分析")
        + f'<div class="clue-list">{rows}</div>'
        '<details><summary>比對方式</summary>'
        '<div>僅比對字詞表與標點，不代表 XLM-RoBERTa 等模型的判斷依據或詞語權重。</div>'
        '</details></section>'
    )
    if simulated:
        audio_summary = '<div class="muted">模擬模式沒有真實音訊。</div>'
    elif asr.get("error") or asr.get("language") == "nospeech":
        audio_summary = '<div class="muted">沒有可分析的語音。</div>'
    else:
        try:
            audio_summary = acoustic_summary(extract_acoustic_features(audio_path, text))
        except (OSError, RuntimeError, ValueError, ImportError):
            audio_summary = '<div class="muted">聲學指標暫時無法計算，不影響融合結果。</div>'
    audio_card = '<section class="result">' + heading("sound", "聲音特徵統計") + audio_summary + '</section>'
    return audio_card + text_card


def voice_card(message):
    return ('<section class="result">' + heading("voice", "emotion2vec+", "語音分類")
            + f'<div class="muted">{esc(message)}</div></section>')


def render_emotion2vec_evidence(payload):
    """先呈現前三種已知情緒，其餘分數可展開查看。"""
    ev = payload.get("emotion2vec")
    if ev is None:
        return ""
    if ev.get("skip_reason") == "silent_window":
        part = "前 30 秒" if ev.get("truncated") else "分析片段"
        return voice_card(f"{part}無有效訊號，已略過第二模型。")
    if ev.get("error"):
        return voice_card(ev["error"])
    tone = ev.get("label", "UNKNOWN")
    top = ev.get("top_score")
    label = f'{TONE.get(tone, "無法辨識")} · {tone}'
    if top is not None and (tone == "UNKNOWN" or not ev.get("scores")):
        label += f" · {top*100:.1f}%"
    rows = sorted(ev.get("scores", []), key=lambda x: -x["score"])
    bars = [score_bar(TONE.get(row["label"], "其他"), row["score"], "voice-score")
            for row in rows if row["label"] != "UNKNOWN"]
    status = {"agree": "與 SenseVoice 方向一致", "disagree": "與 SenseVoice 方向不同"}.get(
        ev.get("agreement"), "無法比較語音方向")
    if ev.get("simulated"):
        status = "模擬分數 · " + status
    suffix = '<span class="caption">僅前 30 秒</span>' if ev.get("truncated") else ''
    more = ('<details><summary>其餘情緒分數</summary>' + "".join(bars[3:]) + '</details>'
            if len(bars) > 3 else "")
    return (
        '<section class="result">' + heading("voice", "emotion2vec+", status)
        + f'<div class="prediction">{esc(label)}{suffix}</div>'
        + "".join(bars[:3]) + more + '</section>'
    )


def fusion_summary(payload, *, template=False):
    """記下已套用的設定，避免更動滑桿時重新標示舊的結果。"""
    weighted = payload.get("weighted")
    if not weighted:
        return ("啟動設定" if "fusion_dual" in payload else "原始模式"), "", "", ""
    weight = round(100 * weighted["sense_weight"])
    if weighted["fallback"]:
        reason = weighted["fallback"]
        return "加權未套用", "", "", f'<div class="mix-scores">{esc(reason)}沿用原始判讀。</div>'
    values = " · ".join(f'{label} {weighted["scores"][key]:.1%}' for key, label in NAMES.items())
    detail = (
        '<details class="mix-scores">'
        f'<summary>語音加權分數 <span>{values}</span></summary>'
        '<div>SenseVoice 的標籤只投給一個方向。emotion2vec+ 的已知分數按方向加總並正規化。'
        '兩者依權重相加後取最高分，再套用文字判讀規則。加權分數不代表判讀正確率。</div>'
        '</details>'
    )
    if template:
        detail = detail.replace(values, "@SCORES@")
        return "加權融合", "@SV@", "@SCORES@", detail
    return "加權融合", str(weight), values, detail


def _decision_head(payload, *, template=False):
    a, b, pre = (payload[k] for k in ("asr", "text_sentiment", "text_pre"))
    f = payload.get("fusion_dual", payload["fusion"])
    note = a["error"] or f["explanation"]
    if a["language"] not in ("zh", "yue", "nospeech", "unknown"):
        note += " 本次語言不在中文測試範圍，分數僅供參考。"
    marker = "warn" if f["verdict"] in ("CONFLICT", "UNDETERMINED") else ""
    mode, weight, summary, detail = fusion_summary(payload, template=template)
    badge = mode
    if weight:
        other = "@EV@" if template else 100 - int(weight)
        badge += f" · SenseVoice {weight}% ／ emotion2vec+ {other}%"
    return (
        f'<section class="decision {marker}" aria-live="polite" '
        f'data-analyzed="{int(not a["error"])}" data-strategy="{mode}" data-weight="{weight}" data-weighted="{esc(summary)}" '
        f'data-speech="{NAMES.get(f["speech_polarity"], "—")}" '
        f'data-text="{NAMES.get(b["label"], "—") if not (pre["is_empty"] or b["error"]) else "—"}">'
        f'<h2>規則判讀 <span class="rule">{esc(f["rule_id"])}</span>'
        f'<span class="caption">{badge}</span></h2>'
        f'<div class="verdict">{esc(f["verdict_zh"])}</div><div>{esc(note)}</div>{detail}'
    )


def _weight_previews(payload):
    """只傳各種判讀一次。逐字稿在範本外，滑桿只代入預先算好的數字。"""
    a, b = payload["asr"], payload["text_sentiment"]
    ev = payload.get("emotion2vec")
    if ev is None and os.getenv("EMOTION2VEC_ENABLED") != "1" and payload["mode"]["asr"] != "mock":
        ev = {"enabled": False}
    _, first = weighted_fusion(a, b, ev, 0)
    if first["fallback"]:
        view = {**payload, "fusion_dual": payload["fusion"], "weighted": first}
        return {"unavailable": {"html": _decision_head(view), "weighted": first, "fusion": payload["fusion"]}}
    choices, values = {}, []
    for decision, info in weight_sweep(a, b, ev):
        key = info["polarity"]
        if key not in choices:
            view = {**payload, "fusion_dual": decision, "weighted": info}
            choices[key] = {"html": _decision_head(view, template=True), "fusion": decision}
        scores = info["scores"]
        label = " · ".join(f"{name} {scores[k]:.1%}" for k, name in NAMES.items())
        values.append([key, scores, label])
    return {"choices": choices, "values": values}


def render_dashboard(path, strategy=None, sense_percent=40, *, previews=None):
    """一次推論產生圖表。網頁另取分頁內重用的融合結果，命令列介面不需掃描。"""
    started = time.perf_counter()
    source = path if modes()["asr"] == "mock" else AudioSource(path)
    if previews is not None and modes()["asr"] == "mock":
        # 示範也準備一組清楚標示的模擬分數，方便比較，絕不啟動真模型。
        payload = analyze(source, strategy="weighted")
        payload.pop("weighted")
        payload.pop("fusion_dual")
    else:
        options = {"compare_models": True} if modes()["asr"] == "real" else {}
        if strategy is not None:
            options.update(strategy=strategy, sense_weight=sense_percent / 100)
        payload = analyze(source, **options)
    a, b, pre, t = (payload[k] for k in ("asr", "text_sentiment", "text_pre", "timing_ms"))
    f = payload.get("fusion_dual", payload["fusion"])
    transcript = pre["text_tw"]
    quote = ""
    if transcript:
        if len(transcript) > 80:
            quote = (f'<details class="transcript"><summary>完整逐字稿</summary>'
                     f'<div class="quote">{esc(transcript)}</div></details>')
        else:
            quote = f'<div class="transcript"><span>逐字稿</span><div class="quote">{esc(transcript)}</div></div>'
    decision = _decision_head(payload) + quote + "</section>"
    if previews is not None:
        previews.update(_weight_previews(payload), tail=quote + "</section>", valid=not a["error"])
    simulated = payload["mode"]["asr"] == "mock"
    voice = render_emotion2vec_evidence(payload)
    if not voice:
        if simulated:
            reason = "示範情境不執行第二語音模型。"
        elif os.getenv("EMOTION2VEC_ENABLED") != "1":
            reason = "第二語音模型未啟用。"
        else:
            reason = "本次沒有可用的語音分類結果。"
        voice = voice_card(reason)
    before_features = time.perf_counter()
    features = render_extra_evidence(source, a, transcript, simulated=simulated)
    features_ms = round((time.perf_counter() - before_features) * 1000)
    comparison = render_comparison(payload["fusion"], payload.get("learned")) if not simulated else ""
    panels = (
        comparison + '<div class="analysis-grid analysis-results">'
        + render_speech_evidence(a, simulated=simulated, speech_polarity=payload["fusion"]["speech_polarity"])
        + voice + render_text_evidence(pre, b)
        + '</div><div class="analysis-grid analysis-observations">'
        + features
        + '</div>'
    )
    backend_ms = round((time.perf_counter() - started) * 1000)
    timing = (f'本次後端處理 {backend_ms:,} ms　·　補充統計 {features_ms:,} ms　·　'
              f'推論流程 {t["total"]:,} ms　·　語音辨識（含解碼） {t["asr"]:,} ms　'
              f'文字 {t["text"]:,} ms　emotion2vec+ {t["emotion2vec"]:,} ms　'
              f'規則融合 {t["fusion"]:,} ms')
    if "learned" in t:
        timing += f'　融合模型 {t["learned"]:,} ms'
    # 避免傳回伺服器路徑、例外細節或下載資訊。
    meta = {"模式": payload["mode"], "語言": a["language"], "事件": a["events"],
            "音訊長度（秒）": a["duration_sec"], "原始輸出": a["raw_output"],
            "前處理文字": pre["text_for_model"], "文字模型": b["model_name"],
            "文字超過 512 token": b.get("truncated"), "補充統計（ms）": features_ms,
            "後端處理（ms）": backend_ms,
            "融合規則": f, "分段耗時（ms）": t}
    if "emotion2vec" in payload:
        meta["第二語音模型"] = payload["emotion2vec"]
        meta["原本的 SenseVoice 融合結果"] = payload["fusion"]
    if "weighted" in payload:
        meta["語音加權"] = payload["weighted"]
    if "learned" in payload:
        meta["融合模型比較"] = payload["learned"]
        meta["原版規則"] = payload["fusion"]
    return decision, panels, timing, meta


def render_audio(path):
    """保留既有單一 HTML 輸出介面。"""
    decision, panels, timing, meta = render_dashboard(path)
    return decision + panels, timing, meta


def render_text(text):
    pre, sent = analyze_text((text or "")[:5000])
    return render_text_evidence(pre, sent, standalone=True, clipped=len(text or "") > 5000)


def empty_dashboard():
    decision = ('<section class="decision idle"><h2>規則判讀</h2>'
                '<div class="verdict">等待分析</div>'
                '<div>使用 30 秒內的短句，即可比較原版規則與 F、I、L19。</div></section>')
    panels = (
        '<div class="analysis-grid analysis-results">'
        '<section class="result">' + heading("speech", "SenseVoiceSmall", "語音標籤") + '</section>'
        '<section class="result">' + heading("voice", "emotion2vec+", "語音分類") + '</section>'
        '<section class="result">' + heading("text", text_model_name(), "文字分類") + '</section>'
        '</div>'
    )
    return decision, panels, "", {}


def analyze_page(path, revision):
    """回傳當次結果，不保存路徑、音檔或伺服器端 session。"""
    page = {"revision": revision}
    decision, panels, timing, meta = render_dashboard(path, previews=page)
    page.update(base=decision, panels=panels, timing=timing, meta=meta)
    return page


def build_app():
    import gradio as gr

    settings = modes()
    simulated = [label for key, label in zip(("asr", "text", "fusion"), ("語音", "文字", "融合"))
                 if settings[key] == "mock"]
    badge = "模擬資料 · " + "、".join(simulated) if simulated else "實際模型"
    sample_dir = ROOT / "data" / "demo_samples"
    samples = [str(p) for p in sorted(sample_dir.glob("*")) if p.suffix.lower() in {".wav", ".mp3", ".webm"}]
    theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate",
                           font=["Arial", "PingFang TC", "Microsoft JhengHei", "sans-serif"],
                           font_mono=["Consolas", "monospace"])
    css = [str(ROOT / "src" / filename) for filename in
           ("style.css", "comparison.css", "experiments.css", "sweep.css", "fusion_comparison.css")]
    with gr.Blocks(title="聲情對照｜雙模態情緒分析", analytics_enabled=False, theme=theme, fill_width=True,
                   css_paths=css, delete_cache=(1800, 3600)) as demo:
        gr.HTML(f"""<header class="mast">{icon("speech")}<h1>聲情對照</h1>
        <span class="subtitle">語音與文字情緒分析</span><span class="mode">{badge}</span></header>""",
                padding=False)
        with gr.Tab("語音與文字", elem_id="audio-tab"):
            with gr.Row(elem_classes="workspace"):
                with gr.Column(scale=5, min_width=0, elem_classes="input-card"):
                    mock_audio = settings["asr"] == "mock"
                    legacy = not mock_audio and os.getenv("EMOTION2VEC_FUSION", "").lower() == "consensus"
                    with gr.Row(elem_id="input-heading"):
                        title = "示範情境" if mock_audio else '錄音或上傳音檔<span class="caption">最長 5 分鐘</span>'
                        gr.HTML(f'<h2 class="card-heading">{title}</h2>', padding=False)
                        strategy = gr.Radio([("啟動設定" if legacy else "原始模式", "default"), ("加權融合", "weighted")],
                                            value="default", show_label=False, container=False,
                                            min_width=188, elem_id="fusion-mode")
                    if mock_audio:
                        source = gr.Radio(list(EXAMPLES), value=next(iter(EXAMPLES)), show_label=False,
                                          container=False, elem_id="scenario")
                    else:
                        source = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                          show_label=False, editable=False, elem_id="recording",
                                          waveform_options=gr.WaveformOptions(waveform_color="#528f93"))
                    with gr.Row(elem_id="weight-controls"):
                        weights = gr.HTML("SenseVoice 40% ／ emotion2vec+ 60%", padding=False,
                                          elem_id="weight-label")
                        weight = gr.Slider(0, 100, value=40, step=1, label="SenseVoice 權重（%）",
                                           show_label=False, container=False, min_width=110, elem_id="sense-weight")
                        weight.input(None, weight, weights, queue=False, api_name=False, show_progress="hidden",
                                     js="(n) => 'SenseVoice ' + Number(n) + '% ／ emotion2vec+ ' + (100-n) + '%'")
                        if not mock_audio and os.getenv("EMOTION2VEC_ENABLED") != "1":
                            gr.HTML("加權需啟用 emotion2vec+，請設 EMOTION2VEC_ENABLED=1 後重啟。",
                                    padding=False, elem_id="weight-disabled")
                    with gr.Row(elem_id="analysis-controls"):
                        start = gr.Button("查看判讀" if mock_audio else "開始分析",
                                          variant="primary", elem_id="analyze-new", min_width=0)
                        save = gr.Button("記下判讀", variant="primary", elem_id="save-view", min_width=0)
                        rerun = gr.Button("重新分析", elem_id="rerun", min_width=0)

                    def on_click(value, revision):
                        path = EXAMPLES[value] + ".wav" if mock_audio else value
                        return analyze_page(path, revision)

                    if not mock_audio and samples:
                        with gr.Accordion("示範音檔", open=False):
                            gr.Examples(examples=samples[:6], inputs=source, label="")
                with gr.Column(scale=7, min_width=0, elem_id="decision-panel"):
                    demo_page = (on_click(next(iter(EXAMPLES)), "0")
                                 if settings["asr"] == settings["text"] == "mock" else None)
                    initial = ((demo_page["base"], demo_page["panels"], demo_page["timing"], demo_page["meta"])
                               if demo_page else empty_dashboard())
                    decision = gr.HTML(initial[0], padding=False)
            panels = gr.HTML(initial[1], padding=False, elem_id="analysis-panels")
            gr.HTML("""
                <details class="history-log">
                  <summary>歷史紀錄（<span class="history-count">0</span>）</summary>
                  <div class="history-tools">
                    <span>本頁最近 20 筆，重新整理或關閉即清空。</span>
                    <button type="button" class="history-clear">清除紀錄</button>
                  </div>
                  <div class="history-list"></div>
                </details>""", elem_id="analysis-history", padding=False)
            with gr.Accordion("原始標籤與執行細節", open=False, elem_id="run-details"):
                timing = gr.Markdown(initial[2])
                debug = gr.JSON(value=initial[3], show_label=False)
            # packet 僅作為本頁 JavaScript 的輸入。後端只收音訊和請求序號。
            packet = gr.JSON(value=demo_page, visible=False)
            revision = gr.Textbox(value="0", visible=False)
            preview = (ROOT / "src" / "preview.js").read_text(encoding="utf-8")
            remember = (ROOT / "src" / "history.js").read_text(encoding="utf-8")
            local = dict(fn=None, queue=False, show_progress="hidden", api_name=False)
            triggers = [start.click, rerun.click]
            if mock_audio:
                triggers.append(source.input)
            else:
                # 換檔立即作廢舊結果。晚到的請求不可回填或寫進歷史。
                empty = json.dumps([None, *empty_dashboard()], ensure_ascii=False)
                source.change(inputs=[], outputs=[packet, decision, panels, timing, debug],
                              js="""() => {
                                const tab = document.getElementById("audio-tab");
                                tab.dataset.revision = String(Number(tab.dataset.revision || 0) + 1);
                                return """ + empty + ";}", **local)
            event = gr.on(triggers=triggers, fn=on_click, inputs=[source, revision],
                          outputs=packet, api_name=False, show_progress="minimal", show_progress_on=[decision],
                          js="""(file) => {
                            const tab = document.getElementById("audio-tab");
                            tab.dataset.revision = String(Number(tab.dataset.revision || 0) + 1);
                            return [file, tab.dataset.revision];
                          }""")
            view_inputs = [packet, strategy, weight]
            event.success(inputs=view_inputs, outputs=[decision, debug, panels, timing],
                          js="(p, mode, n) => (" + preview + ")(p, mode, n, " + remember + ")", **local)
            gr.on(triggers=[weight.input, strategy.input], inputs=view_inputs, outputs=[decision, debug],
                  js="(p, mode, n) => (" + preview + ")(p, mode, n, false)", **local)
            save.click(inputs=[timing, debug, packet, decision], outputs=[], js=remember, **local)
        with gr.Tab("文字分類實驗", elem_id="text-tab"):
            with gr.Row(elem_classes="workspace"):
                with gr.Column(scale=5, min_width=0, elem_classes="input-card"):
                    sentence = gr.Textbox(value=SENTENCES[0], label="輸入一句話", lines=3, max_lines=6)
                    run_text = gr.Button("分析文字", variant="primary")
                    gr.Examples([[s] for s in SENTENCES], inputs=sentence, label="範例")
                with gr.Column(scale=7, min_width=0):
                    text_out = gr.HTML('<div class="result muted">按「分析文字」查看分類分數。</div>',
                                       padding=False)
                sentence.change(inputs=[], outputs=text_out, js="() => ''", **local)
                run_text.click(render_text, inputs=sentence, outputs=text_out, api_name=False)
                sentence.submit(render_text, inputs=sentence, outputs=text_out, api_name=False)
        with gr.Tab("自動評測", elem_id="eval-tab") as evaluations:
            with gr.Row(elem_id="eval-heading"):
                gr.HTML('<h2 class="card-heading">評測結果<span class="caption">切換至本頁時自動更新</span></h2>',
                        padding=False)
                refresh = gr.Button("重新讀取", scale=0, min_width=100)
            report = gr.HTML(padding=False, elem_id="eval-report")
            gr.on(triggers=[evaluations.select, refresh.click], fn=lambda: render_evaluation(ROOT),
                  outputs=report, api_name=False, show_progress="minimal")
        gr.HTML('<div class="foot">僅供課堂研究，請使用已取得同意的錄音。</div>', padding=False)
    return demo.queue(default_concurrency_limit=1, max_size=12)


def configure_offline_models():
    """從 ModelScope 本機快取啟動。與一般啟動共用同一份模型程式。"""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MODELSCOPE_OFFLINE="1",
                      GRADIO_ANALYTICS_ENABLED="False", HF_HUB_DISABLE_TELEMETRY="1")
    home = Path(os.getenv("MODELSCOPE_CACHE") or Path.home() / ".cache" / "modelscope").expanduser()
    required = {"ASR_MODEL_DIR": "SenseVoiceSmall",
                "VAD_MODEL_DIR": "speech_fsmn_vad_zh-cn-16k-common-pytorch"}
    if os.getenv("EMOTION2VEC_ENABLED") == "1":
        variant = os.getenv("EMOTION2VEC_MODEL", "base").strip().lower()
        if variant not in ("base", "large"):
            raise ValueError("EMOTION2VEC_MODEL 僅可為 base 或 large")
        required["EMOTION2VEC_MODEL_DIR"] = "emotion2vec_plus_" + variant
    for variable, name in required.items():
        configured = os.getenv(variable, "").strip()
        roots = (home, home / "models", home / "hub", home / "hub" / "models")
        paths = ([Path(configured).expanduser()] if configured else
                 [base / sub for base in roots for sub in
                  (f"iic--{name}/snapshots/master", f"iic/{name}")])
        local = next((p for p in paths if (p / "model.pt").is_file()), None)
        if local is None:
            raise ValueError(f"未找到 {name} 本機模型，請設定 {variable}。")
        os.environ[variable] = str(local.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes_group = parser.add_mutually_exclusive_group()
    modes_group.add_argument("--demo", action="store_true", help="模擬 A、B，保留正式融合規則")
    modes_group.add_argument("--text-only", action="store_true", help="使用真實文字模型和融合規則，語音採用固定情境")
    modes_group.add_argument("--offline", action="store_true", help="只用本機快取進行真實語音分析")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.demo:
        os.environ.update(MOCK_ASR="1", MOCK_TEXT="1", MOCK_FUSION="0")
    elif args.text_only:
        os.environ.update(MOCK_ASR="1", MOCK_TEXT="0", MOCK_FUSION="0")
    else:
        os.environ.setdefault("EMOTION2VEC_ENABLED", "1")
        if args.offline:
            os.environ.update(MOCK_ASR="0", MOCK_TEXT="0", MOCK_FUSION="0")
            try:
                configure_offline_models()
            except ValueError as exc:
                parser.error(str(exc))
    build_app().launch(server_name="127.0.0.1", server_port=args.port, share=False,
                       show_api=False, max_file_size="30mb", enable_monitoring=False)


if __name__ == "__main__":
    main()
