"""將本機彙總數據呈現在評測分頁。只允許固定的標籤和數值進入 HTML。"""
from pathlib import Path

from eval.metrics import dashboard_data
from src.contracts import VERDICTS

LABELS = {"CONSISTENT": "一致", "NEUTRAL_FLAT": "中立", "CONFLICT": "衝突", "UNDETERMINED": "未判定"}
TITLES = {"verdict": "原始模式", "alt_verdict": "替代門檻", "weighted_verdict": "加權融合"}


def _heading(title, detail=""):
    return f'<h2 class="card-heading">{title}<span class="caption">{detail}</span></h2>'


def _sweep_help():
    return ('<details><summary>如何產生權重比較圖</summary>'
            '<div>準備好標註錄音後，設定 <code>EMOTION2VEC_ENABLED=1</code>，在專案目錄執行 '
            '<code>python -m eval.run_eval</code>，再重新讀取。每段錄音只推論一次，'
            '以同一組輸出比較 101 組權重。<code>--sense-weight 0.4</code> 可指定對照卡的權重。'
            '評測明細留在本機，網頁只顯示統計。</div></details>')


def _empty(report, audio):
    title = "語音與文字融合" if audio else "文字情緒分類"
    if report["status"] == "invalid":
        return _heading(title) + '<div class="notice">評測檔案不完整或格式有誤，請重新產生結果。</div>'
    if audio:
        return (_heading(title)
                + '<div class="eval-empty">尚無錄音評測結果。準備好標註錄音後，在專案目錄執行 '
                '<code>python -m eval.run_eval</code>，再重新讀取。</div>' + _sweep_help())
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


def _coverage(row):
    counts = (f'套用 {row["applied"]}/{row["n"]} 筆 · 回退 {row["fallback"]} 筆 · '
              f'emotion2vec+ 截短 {row["truncated"]} 筆')
    reasons = "、".join(f"{reason} {count} 筆" for reason, count in row["reasons"].items())
    return counts + (f'<div>回退原因　{reasons}</div>' if reasons else "")


def _audio_card(row):
    key = row["key"]
    threshold = row["threshold"]
    limit = f"文字門檻 {threshold:g}" if threshold is not None else "門檻未記錄"
    weight = row["sense_weight"]
    label = TITLES[key]
    note = ""
    if weight is not None:
        label += f' · {100*weight:g}% / {100*(1-weight):g}%'
        note = f'<div class="eval-note">SenseVoice ／ emotion2vec+ · {_coverage(row)}</div>'
    stats = (
        ("準確率", f'{row["accuracy"]:.1%}'), ("Macro-F1", f'{row["macro_f1"]:.1%}'),
        ("衝突 F1", f'{row["f1"]:.1%}'), ("未判定", row["undetermined"]),
        ("誤報 FP", row["fp"]), ("漏報 FN", row["fn"]),
    )
    pairs = "".join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k, v in stats)
    return (f'<article class="metric-card">{_heading(label, limit)}<dl>{pairs}</dl>'
            f'<div class="eval-note">衝突精確率 {row["precision"]:.1%} · 召回率 {row["recall"]:.1%}</div>'
            f'{note}</article>')


def _spans(winners):
    """壓縮連續並列區間，不把中間失分的權重也列為最佳。"""
    start = end = winners[0]
    for value in winners[1:]:
        if value != end + 1:
            yield start, end
            start = value
        end = value
    yield start, end


def _sweep_chart(rows, spans):
    curves = (("macro_f1", "Macro-F1"), ("accuracy", "準確率"), ("f1", "衝突 F1"))
    legend = "".join(f'<span class="line-{key}">{label}</span>' for key, label in curves)
    plot = ""
    for lo, hi in spans:
        plot += f'<rect x="{lo-.5}" width="{hi-lo+1}" height="100" class="peak-zone"/>'
    for key, _ in curves:
        points = " ".join(f'{r["sense_percent"]},{100-100*r[key]:.5f}' for r in rows)
        plot += (f'<polyline points="{points}" class="line-{key}" fill="none" '
                 'vector-effect="non-scaling-stroke"/>')
    for r in rows:
        x = r["sense_percent"]
        values = " · ".join(f"{label} {r[key]:.2%}" for key, label in curves)
        plot += (f'<rect x="{x-.5}" width="1" height="100" class="point-hit">'
                 f'<title>SenseVoice {x}% · {values} · FP {r["fp"]} · FN {r["fn"]}</title></rect>')
    y = "".join(f"<span>{v}%</span>" for v in (100, 75, 50, 25, 0))
    x = "".join(f"<span>{v}%</span>" for v in (0, 25, 50, 75, 100))
    return (f'<div class="sweep-legend">{legend}</div>'
            f'<div class="weight-chart"><div class="sweep-y">{y}</div>'
            '<svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" '
            'aria-label="各權重的 Macro-F1、準確率及衝突 F1，淺色區間為最佳 Macro-F1，完整數據見下表">'
            f'{plot}</svg><div class="sweep-x">{x}</div></div>'
            '<div class="sweep-axis">SenseVoice 權重（其餘為 emotion2vec+）</div>')


def _sweep(report):
    rows = report["rows"]
    if not rows:
        warning = ('<div class="notice">權重搜尋資料不完整或批次不符，請重新評測。</div>'
                   if report["status"] == "invalid" else "")
        return warning + _sweep_help()
    winners = report["best"]
    spans = list(_spans(winners))
    choices = "、".join(f"{lo}%" if lo == hi else f"{lo}–{hi}%" for lo, hi in spans)
    peak = rows[winners[0]]["macro_f1"]
    summary = _heading("語音權重比較", "0–100% · 每次 1%")
    summary += (f'<div class="sweep-best"><strong>最高 Macro-F1 {peak:.2%}</strong>'
                f'<span>SenseVoice {choices}</span>'
                + (f'<span>{len(winners)} 組並列</span>' if len(winners) > 1 else "") + '</div>')
    summary += _sweep_chart(rows, spans)
    body = ""
    for r in rows:
        pct = r["sense_percent"]
        marker = "最佳" if pct in winners else ""
        body += (f'<tr class="{"peak" if marker else ""}"><th scope="row">{pct}% {marker}</th>'
                 f'<td>{100-pct}%</td><td>{r["macro_f1"]:.2%}</td><td>{r["accuracy"]:.2%}</td>'
                 f'<td>{r["f1"]:.2%}</td><td>{r["fp"]}</td><td>{r["fn"]}</td>'
                 f'<td>{r["undetermined"]}</td></tr>')
    headings = ("SenseVoice", "emotion2vec+", "Macro-F1", "準確率", "衝突 F1", "FP", "FN", "未判定")
    header = "".join(f'<th scope="col">{name}</th>' for name in headings)
    return (f'<div class="weight-sweep">{summary}'
            '<div class="eval-note">同批探索，非獨立驗證。依未四捨五入的 Macro-F1 選出最佳權重，'
            '不會更改模型預設值。</div>'
            '<details><summary>查看全部 101 組權重與誤判數</summary>'
            '<div class="sweep-data" tabindex="0" role="region" aria-label="完整權重比較表">'
            f'<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div></details></div>')


def _audio(report, sweep):
    if not report["rows"]:
        return _empty(report, True)
    rows = report["rows"]
    detail = f'同批 {rows[0]["n"]} 筆錄音'
    if "text_truncated" in rows[0]:
        detail += f' · 文字截短 {rows[0]["text_truncated"]} 筆'
    top = _heading("語音與文字融合", detail)
    if sweep["status"] == "unavailable":
        chart = ('<div class="notice">本批全部沿用原判讀，無法評估加權效果。'
                 f'<div>{_coverage(rows[-1])}</div></div>')
        rows = rows[:-1]
    else:
        chart = _sweep(sweep)
    cards = "".join(map(_audio_card, rows))
    matrices = "".join(map(_matrix, rows))
    return (f'{top}<div class="metric-grid">{cards}</div>'
            '<details><summary>混淆矩陣與計算方式</summary>'
            f'<div class="metric-grid">{matrices}</div>'
            '<div>橫列是實際標註，直欄是模型預測。誤報指把非衝突判成衝突，漏報指未檢出實際衝突。'
            '語音 Macro-F1 平均四類，分母為零時計為零。加權未套用時以原始結果計入同一批。</div></details>'
            + chart)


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
    return (f'<section class="result eval-audio">{_audio(data["audio"], data["sweep"])}</section>'
            f'<section class="result eval-text">{_text(data["text"])}</section>')
