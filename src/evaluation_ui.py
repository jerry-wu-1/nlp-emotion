"""將本機彙總數據呈現在評測分頁。只允許固定的標籤和數值進入 HTML。"""
from pathlib import Path

from eval.metrics import dashboard_data
from src.contracts import VERDICTS

LABELS = {"CONSISTENT": "一致", "NEUTRAL_FLAT": "中立", "CONFLICT": "衝突", "UNDETERMINED": "未判定"}
TITLES = {"verdict": "原始模式", "alt_verdict": "替代門檻", "weighted_verdict": "加權融合"}


def _heading(title, detail=""):
    return f'<h2 class="card-heading">{title}<span class="caption">{detail}</span></h2>'


def _empty(report, audio):
    title = "語音與文字融合" if audio else "文字情緒分類"
    if report["status"] == "invalid":
        return _heading(title) + '<div class="notice">評測檔案不完整或格式有誤，請重新產生結果。</div>'
    if audio:
        return (_heading(title)
                + '<div class="eval-empty">尚無錄音評測結果。準備好標註錄音後，在專案目錄執行 '
                '<code>python -m eval.run_eval</code>，再重新讀取。</div>'
                '<details><summary>如何比較加權融合</summary>'
                '<div>執行前設定 <code>EMOTION2VEC_ENABLED=1</code>，加上 '
                '<code>--sense-weight 0.4</code> 可指定 SenseVoice 權重為 40%。'
                '評測指令會在本機寫入逐筆結果，網頁只顯示統計。</div></details>')
    return _heading(title) + '<div class="eval-empty">尚無文字評測結果。</div>'


def _matrix(row):
    labels = [LABELS[k] for k in VERDICTS]
    head = "".join(f'<th scope="col">{s}</th>' for s in labels)
    body = ""
    for i, (label, counts) in enumerate(zip(labels, row["matrix"])):
        cells = "".join(f'<td class="{"hit" if i == j else ""}">{count}</td>'
                        for j, count in enumerate(counts))
        body += f'<tr><th scope="row">{label}</th>{cells}</tr>'
    return (f'<table class="matrix"><caption>{TITLES[row["key"]]}</caption>'
            f'<thead><tr><th>實際＼預測</th>{head}</tr></thead><tbody>{body}</tbody></table>')


def _audio_card(row):
    key = row["key"]
    threshold = row["threshold"]
    limit = f"文字門檻 {threshold:g}" if threshold is not None else "門檻未記錄"
    weight = row["sense_weight"]
    label = TITLES[key]
    note = ""
    if weight is not None:
        label += f' · {100*weight:g}% / {100*(1-weight):g}%'
        note = (f'<div class="eval-note">SenseVoice ／ emotion2vec+ · '
                f'回退 {row["fallback"]} 筆 · 截短 {row["truncated"]} 筆</div>')
    stats = (
        ("準確率", f'{row["accuracy"]:.1%}'), ("Macro-F1", f'{row["macro_f1"]:.1%}'),
        ("衝突 F1", f'{row["f1"]:.1%}'), ("未判定", row["undetermined"]),
        ("誤報 FP", row["fp"]), ("漏報 FN", row["fn"]),
    )
    pairs = "".join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k, v in stats)
    return (f'<article class="metric-card">{_heading(label, limit)}<dl>{pairs}</dl>'
            f'<div class="eval-note">衝突精確率 {row["precision"]:.1%} · 召回率 {row["recall"]:.1%}</div>'
            f'{note}</article>')


def _audio(report):
    if not report["rows"]:
        return _empty(report, True)
    rows = report["rows"]
    top = _heading("語音與文字融合", f'同批 {rows[0]["n"]} 筆錄音')
    cards = "".join(map(_audio_card, rows))
    matrices = "".join(map(_matrix, rows))
    return (f'{top}<div class="metric-grid">{cards}</div>'
            '<details><summary>混淆矩陣與計算方式</summary>'
            f'<div class="metric-grid">{matrices}</div>'
            '<div>橫列是實際標註，直欄是模型預測。誤報指把非衝突判成衝突，漏報指未檢出實際衝突。'
            '語音 Macro-F1 平均四類，分母為零時計為零。加權未套用時以原始結果計入同一批。</div></details>')


def _text(report):
    if not report["rows"]:
        return _empty(report, False)
    rows = sorted(report["rows"], key=lambda r: -r["accuracy"])
    source = "本機評測" if report["source"] == "local" else "專案基準"
    top = _heading("文字情緒分類", f'{source} · 每組 {rows[0]["n"]} 句')
    body = ""
    for row in rows:
        acc = row["accuracy"]
        body += (f'<tr><th scope="row">{row["model"]} <span>{row["script"]}</span></th>'
                 f'<td><div class="accuracy"><div class="track"><div style="width:{acc:.3%}"></div></div>'
                 f'<b>{acc:.1%}</b></div></td><td>{row["macro_f1"]:.1%}</td><td>{row["errors"]}</td></tr>')
    return (f'{top}<table class="text-metrics"><thead><tr><th>模型與輸入</th><th>準確率</th>'
            f'<th>Macro-F1</th><th>錯誤數</th></tr></thead><tbody>{body}</tbody></table>'
            '<details><summary>指標說明</summary><div>準確率是分類正確的比例。'
            'Macro-F1 取正面、中立、負面三類 F1 的平均，分母為零時計為零。</div></details>')


def render_evaluation(root: Path) -> str:
    data = dashboard_data(root)
    return (f'<section class="result eval-audio">{_audio(data["audio"])}</section>'
            f'<section class="result eval-text">{_text(data["text"])}</section>')
