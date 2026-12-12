"""聲情對照。預設完整模型，--text-only 只模擬語音，--demo 免下載模型。"""
from __future__ import annotations

import argparse
from collections import Counter
import os
from html import escape
from pathlib import Path

from src.asr_sensevoice import TAG
from src.contracts import SPEECH_EMOTIONS
from src.explain_features import text_clues, extract_acoustic_features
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


def details(pre, sent, asr=None):
    if sent["error"]:
        return '<div class="result warn">文字分類未完成，請在主機確認 OpenCC、模型與網路設定。</div>'
    if pre["is_empty"]:
        return '<div class="result">沒有可供分類的文字。</div>'
    label = NAMES[sent["label"]]
    title = "文字情緒" if asr is None else "逐字稿"
    html = f'<div class="result"><div class="eyebrow">{title}</div><div class="quote">{esc(pre["text_tw"])}</div>'
    if asr is not None:
        tone = esc(asr["speech_emotion"])
        html += (f'<div class="pair"><div>語氣<b>{TONE.get(tone, "未知")} · {tone}</b></div>'
                 f'<div>文字分類<b>{label}</b></div></div>')
    else:
        html += f'<div class="textlabel">模型判斷為{label}</div>'
    for key, name in NAMES.items():
        pct = float(sent["scores"][key]) * 100
        html += (f'<div class="bar"><span>{name}</span><div class="track">'
                 f'<div class="{key}" style="width:{pct:.3f}%"></div></div><b>{pct:.1f}%</b></div>')
    return html + '<div class="small">百分比為文字分類分數，無法代表反諷機率。</div></div>'


def render_speech_evidence(asr, *, simulated=False, speech_polarity=None):
    """顯示 SenseVoice 的原始情緒標籤和彙整依據，不捏造語音信心分數。"""
    raw = asr.get("raw_output") or ""
    emotions = [tag for tag in TAG.findall(raw)
                if tag in SPEECH_EMOTIONS and tag != "UNKNOWN"]
    counts = Counter(emotions)
    selected = str(asr.get("speech_emotion") or "UNKNOWN").upper()
    chips = "".join(
        f'<span class="speech-chip">{esc(TONE.get(tag, tag))} · {esc(tag)} ×{n}</span>'
        for tag, n in counts.items()
    ) or '<span class="small">無情緒標籤</span>'
    if asr.get("error"):
        explanation = "語音分析未完成，無法提供情緒判斷依據。"
    elif not emotions:
        explanation = "模型沒有回傳可用的情緒標籤，因此無法判讀。"
    elif all(tag == "NEUTRAL" for tag in emotions):
        explanation = "所有情緒標籤都是中立，結果為 NEUTRAL。"
    elif len(emotions) == 1:
        explanation = "只有一個有效情緒標籤，直接採用該類別。"
    else:
        explanation = "本組彙整規則：優先比較非中立標籤的出現次數；同票取最早出現的標籤。"
    events = "、".join(esc(event) for event in asr.get("events", [])) or "無"
    polarity_note = (f'<div class="small">融合時使用的語音方向：{esc(NAMES.get(speech_polarity, "無法判讀"))}</div>'
                     if speech_polarity else "")
    mock_notice = ('<div class="small">目前是固定模擬標籤，非真實錄音推論。</div>'
                   if simulated else "")
    return (
        '<div class="result speech-evidence">'
        '<div class="eyebrow">語音模型 · SenseVoiceSmall</div>'
        f'<div class="speech-title">語音判斷：{esc(TONE.get(selected, "無法辨識"))} · {esc(selected)}</div>'
        '<div class="small">模型輸出的情緒標籤（出現次數，不是機率）：</div>'
        f'<div class="speech-chips">{chips}</div>'
        f'<div class="small">{esc(explanation)}</div>'
        f'{polarity_note}'
        f'<div class="small">其他聲音事件（不參與情緒投票）：{events}</div>'
        '<div class="small">目前的 FunASR 輸出沒有情緒機率分數；'
        '標籤次數不能當成信心百分比。下方的百分比只屬於文字模型。</div>'
        f'{mock_notice}</div>'
    )



def render_extra_evidence(audio_path, asr, text, *, simulated=False):
    """僅在原有結果下方呈現額外統計，不影響任何分類或融合。"""
    clues = text_clues(text)
    rows = []
    for title, terms in clues.items():
        summary = "、".join(esc(term) for term in terms) if terms else "未檢出"
        rows.append(f'<div class="evidence-row"><b>{esc(title)}</b><span>{summary}</span></div>')
    text_card = ('<div class="result extra-evidence"><div class="eyebrow">文字表面線索（補充觀察）</div>'
                 + "".join(rows)
                 + '<div class="small">依有限字詞表與標點比對，不代表 XLM-RoBERTa 的注意力、因果依據或詞語權重。</div></div>')

    if simulated:
        audio_summary = '<div class="small">模擬模式沒有真實音訊，無法計算聲學特徵。</div>'
    elif asr.get("error") or asr.get("language") == "nospeech":
        audio_summary = '<div class="small">無有效語音結果，因此不顯示聲學特徵。</div>'
    else:
        try:
            feats = extract_acoustic_features(audio_path, text)
            def fmt(key, unit, decimals=1):
                value = feats.get(key)
                return "無法估計" if value is None else f"{value:.{decimals}f} {unit}"

            measurements = (
                ("音高中位數", fmt("pitch_median_hz", "Hz")),
                ("音高起伏（90－10 百分位）", fmt("pitch_spread_hz", "Hz")),
                ("音高取樣範圍", f'前 {feats["pitch_analyzed_s"]:.1f} 秒'),
                ("平均音訊能量", fmt("rms_dbfs", "dBFS")),
                ("能量起伏（90／10 百分位）", fmt("energy_spread_db", "dB")),
                ("推估停頓（≥ 0.16 秒）", f'{feats["pause_count"]} 次，約 {feats["pause_total_s"]:.2f} 秒'),
                ("中文語速估計", fmt("chinese_chars_per_s", "字／秒", 2)),
            )
            audio_summary = "".join(
                f'<div class="evidence-row"><b>{esc(label)}</b><span>{esc(value)}</span></div>'
                for label, value in measurements
            )
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            audio_summary = '<div class="small">聲學指標暫時無法計算；不影響情緒與融合結果。</div>'

    audio_card = ('<div class="result extra-evidence"><div class="eyebrow">聲音特徵統計（補充觀察）</div>'
                  + audio_summary
                  + '<div class="small">音高、能量、停頓與語速為從錄音額外估計的描述性指標，'
                    '不是 SenseVoiceSmall 的內部判斷權重。能量受錄音設備與距離影響，'
                    '停頓由簡易能量門檻推估，語速以逐字稿中文字數估計。'
                    '本版未計算音色及聲音緊繃程度。</div></div>')
    return audio_card + text_card


def render_emotion2vec_evidence(payload):
    """Display real per-class classifier scores and agreement with SenseVoice."""
    ev = payload.get("emotion2vec")
    if ev is None:
        return ""
    if ev.get("error"):
        return ('<div class="result extra-evidence"><div class="eyebrow">emotion2vec+ 補充情緒模型</div>'
                f'<div class="small">{esc(ev["error"])}</div>'
                '<div class="small">原本 SenseVoice 與文字融合結果仍保留，'
                '可從啟動程式的 PowerShell 查看詳細錯誤。</div></div>')
    tone = ev.get("label", "UNKNOWN")
    top = ev.get("top_score")
    label = f'{TONE.get(tone, "無法辨識")} · {tone}'
    rows = sorted(ev.get("scores", []), key=lambda x: -x["score"])
    bars = "".join(
        f'<div class="bar"><span>{esc(TONE.get(row["label"], "其他"))}</span>'
        f'<div class="track"><div class="positive" style="width:{row["score"]*100:.2f}%"></div></div>'
        f'<b>{row["score"]*100:.1f}%</b></div>'
        for row in rows if row["label"] != "UNKNOWN"
    )
    status = {"agree": "與 SenseVoice 的正／中／負方向一致",
              "disagree": "與 SenseVoice 的正／中／負方向不同",
              "unavailable": "無法比較語音方向"}.get(ev.get("agreement"), "無法比較")
    suffix = '（僅分析音檔前 30 秒）' if ev.get("truncated") else ""
    return (
        '<div class="result extra-evidence">'
        '<div class="eyebrow">第二語音模型 · emotion2vec+</div>'
        f'<div class="speech-title">語音情緒：{esc(label)}'
        f'{f" · {top*100:.1f}%" if top is not None else ""}</div>'
        f'{bars}'
        f'<div class="small">{esc(status)}{suffix}</div>'
        '<div class="small">百分比是 emotion2vec+ 自身分類分數，不是正確率，'
        '也不能直接與 SenseVoice 標籤換算或相加。</div></div>'
    )


def render_audio(path):
    payload = analyze(path)
    a, b, pre, f, t = (payload[k] for k in ("asr", "text_sentiment", "text_pre", "fusion", "timing_ms"))
    chosen_fusion = payload.get("fusion_dual", f)
    note = a["error"] or chosen_fusion["explanation"]
    f = chosen_fusion
    if a["language"] not in ("zh", "yue", "nospeech", "unknown"):
        note += " 本次語言不在中文測試範圍，分數僅供參考。"
    marker = "warn" if f["verdict"] in ("CONFLICT", "UNDETERMINED") else ""
    # Keep the final decision prominent; display model details in compact two-column cards.
    html = (f'<div class="result decision {marker}"><div class="eyebrow">判讀結果　{esc(f["rule_id"])}</div>'
            f'<div class="verdict">{esc(f["verdict_zh"])}</div><div>{esc(note)}</div></div>')
    html += '<div class="analysis-grid analysis-results">'
    html += details(pre, b, a)
    html += render_speech_evidence(a, simulated=payload["mode"]["asr"] == "mock",
                                   speech_polarity=payload["fusion"]["speech_polarity"])
    html += render_emotion2vec_evidence(payload)
    html += '</div>'
    html += '<div class="analysis-grid analysis-observations">'
    html += render_extra_evidence(path, a, pre["text_tw"], simulated=payload["mode"]["asr"] == "mock")
    html += '</div>'
    timing = (f'共 {t["total"]:,} ms　·　語音 {t["asr"]:,}　文字 {t["text"]:,}　'
              f'融合與附加模型 {t["fusion"]:,} ms')
    # 避免傳回伺服器路徑、例外細節或下載資訊。
    meta = {"模式": payload["mode"], "語言": a["language"], "事件": a["events"],
            "音訊長度（秒）": a["duration_sec"], "原始輸出": a["raw_output"],
            "模型輸入": pre["text_for_model"], "文字模型": b["model_name"],
            "融合規則": f, "分段耗時（ms）": t}
    if "emotion2vec" in payload:
        meta["第二語音模型"] = payload["emotion2vec"]
        meta["原本的 SenseVoice 融合結果"] = payload["fusion"]
    return html, timing, meta


def render_text(text):
    pre, sent = analyze_text((text or "")[:5000])
    html = details(pre, sent)
    if not sent["error"] and not pre["is_empty"]:
        html += (f'<div class="small">輸入模型的文字　{esc(pre["text_for_model"])}<br>'
                 f'{esc(sent["model_name"])}　·　{int(sent["latency_ms"])} ms</div>')
    return html


def build_app():
    import gradio as gr

    settings = modes()
    simulated = [label for key, label in zip(("asr", "text", "fusion"), ("語音", "文字", "融合"))
                 if settings[key] == "mock"]
    badge = "模擬資料 · " + "、".join(simulated) if simulated else "實際模型"
    sample_dir = ROOT / "data" / "demo_samples"
    samples = [str(p) for p in sorted(sample_dir.glob("*")) if p.suffix.lower() in {".wav", ".mp3", ".webm"}]
    theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate",
                           font=["Arial", "PingFang TC", "Microsoft JhengHei", "sans-serif"])
    with gr.Blocks(title="聲情對照｜雙模態情緒分析", analytics_enabled=False, theme=theme,
                   css_paths=[str(ROOT / "src" / "style.css")], delete_cache=(1800, 3600)) as demo:
        gr.HTML(f"""<header class="mast"><div><div class="eyebrow">NLP　/　雙模態情緒分析</div>
        <h1>聲情對照</h1><div>說了什麼，和聽起來的感覺一致嗎？</div></div>
        <div class="mode">{badge}</div></header>""")
        with gr.Tab("語音與文字"):
            with gr.Row():
                with gr.Column(scale=9, min_width=275):
                    if settings["asr"] == "mock":
                        gr.Markdown("### 選一個示範情境\n使用預設逐字稿與語氣，方便檢查判讀規則。")
                        choice = gr.Radio(list(EXAMPLES), value=next(iter(EXAMPLES)), show_label=False)
                        start = gr.Button("查看判讀", variant="primary")
                        source = choice
                        def on_click(name):
                            return render_audio(EXAMPLES[name] + ".wav")
                    else:
                        gr.Markdown("### 錄音或上傳音檔\n建議錄製一句完整的話，最長 5 分鐘。")
                        source = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                          show_label=False, editable=False)
                        start = gr.Button("開始分析", variant="primary")
                        on_click = render_audio
                        if samples:
                            gr.Examples(examples=samples[:6], inputs=source, label="示範音檔")
                    gr.Markdown("#### 觀察重點\n試著用開心和不耐煩的語氣，各說一次「謝謝你喔」。比較兩次的文字分數與語氣標籤。")
                with gr.Column(scale=11, min_width=275):
                    initial = on_click(next(iter(EXAMPLES))) if settings["asr"] == settings["text"] == "mock" else (
                        '<div class="result blank">開始分析後，這裡會顯示逐字稿、語氣與文字分數。</div>', "", {})
                    result = gr.HTML(value=initial[0])
                    timing = gr.Markdown(initial[1])
                    with gr.Accordion("查看原始標籤與執行細節", open=False):
                        debug = gr.JSON(value=initial[2], show_label=False)
                targets = [result, timing, debug]
                start.click(on_click, inputs=source, outputs=targets, api_name=False)
                if settings["asr"] == "mock":
                    choice.change(on_click, inputs=choice, outputs=targets, api_name=False)
                else:
                    source.change(lambda: ("", "", {}), outputs=targets, api_name=False)
        with gr.Tab("文字分類實驗"):
            with gr.Row():
                with gr.Column(scale=9, min_width=275):
                    gr.Markdown("### 只看文字，會怎麼判斷？")
                    if settings["text"] == "mock":
                        gr.Markdown("目前以關鍵字模擬分數，無法用來評估模型。")
                    sentence = gr.Textbox(value=SENTENCES[0], label="輸入一句話", lines=3, max_lines=6)
                    run_text = gr.Button("分析文字", variant="primary")
                    gr.Examples([[s] for s in SENTENCES], inputs=sentence, label="換一句試試")
                with gr.Column(scale=11, min_width=275):
                    text_out = gr.HTML('<div class="result blank">按下分析文字，查看正面、中立和負面的分數。</div>')
                sentence.input(lambda: "", outputs=text_out, api_name=False)
                run_text.click(render_text, inputs=sentence, outputs=text_out, api_name=False)
                sentence.submit(render_text, inputs=sentence, outputs=text_out, api_name=False)
        gr.HTML('<div class="foot">僅供課堂研究。語氣和文字有落差時，請回聽原音並參考上下文。請使用已取得同意的錄音。</div>')
    return demo.queue(default_concurrency_limit=1, max_size=12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes_group = parser.add_mutually_exclusive_group()
    modes_group.add_argument("--demo", action="store_true", help="模擬 A、B，保留正式融合規則")
    modes_group.add_argument("--text-only", action="store_true", help="使用真實文字模型和融合規則，語音採用固定情境")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.demo:
        os.environ.update(MOCK_ASR="1", MOCK_TEXT="1", MOCK_FUSION="0")
    elif args.text_only:
        os.environ.update(MOCK_ASR="1", MOCK_TEXT="0", MOCK_FUSION="0")
    build_app().launch(server_name="127.0.0.1", server_port=args.port, share=False,
                       show_api=False, max_file_size="30mb", enable_monitoring=False)


if __name__ == "__main__":
    main()
