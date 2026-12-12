"""本機評測摘要。只輸出固定標籤與統計，不回傳逐筆內容。"""
import csv
from pathlib import Path

from src.contracts import VERDICTS
from src.text_sentiment import LABELS, MODELS


def _ratio(numerator, denominator):
    # 未出現的類別 F1 取 0，Macro-F1 始終使用固定類別數。
    return numerator / denominator if denominator else 0.0


def _scores(pairs, labels):
    matrix = [[0] * len(labels) for _ in labels]
    for actual, predicted in pairs:
        matrix[labels.index(actual)][labels.index(predicted)] += 1
    n = sum(map(sum, matrix))
    hits = sum(row[i] for i, row in enumerate(matrix))
    counts = [sum(col) for col in zip(*matrix)]
    f1 = [_ratio(2 * row[i], sum(row) + counts[i]) for i, row in enumerate(matrix)]
    stats = dict(n=n, accuracy=hits / n, macro_f1=sum(f1) / len(labels), errors=n - hits)
    if labels == VERDICTS:
        idx = labels.index("CONFLICT")
        tp = matrix[idx][idx]
        actual = sum(matrix[idx])
        stats.update(matrix=matrix, tp=tp, fp=counts[idx] - tp, fn=actual - tp,
                     precision=_ratio(tp, counts[idx]), recall=_ratio(tp, actual),
                     f1=f1[idx], undetermined=counts[labels.index("UNDETERMINED")])
    return stats


def _setting(rows, key):
    value, = {float(row[key]) for row in rows}
    if not 0 <= value <= 1:
        raise ValueError
    return value


def _count_flags(rows, key):
    flags = {"0": 0, "1": 1}
    return sum(flags[r[key]] for r in rows)


def _audio(rows):
    names = {row["filename"].strip().casefold() for row in rows}
    if "" in names or len(names) != len(rows):
        raise ValueError
    # 舊版 CSV 沒有記下執行時門檻，無法從現在的設定推知。
    threshold = _setting(rows, "threshold") if "threshold" in rows[0] else None
    alt = _setting(rows, "alt_threshold") if "alt_threshold" in rows[0] else None

    def score(key, cutoff, sense_weight=None, fallback=None, truncated=None):
        pairs = ((row["expected_verdict"], row[key]) for row in rows)
        return dict(key=key, threshold=cutoff, sense_weight=sense_weight,
                    fallback=fallback, truncated=truncated, **_scores(pairs, VERDICTS))

    results = [score("verdict", threshold), score("alt_verdict", alt)]
    weighted_fields = {"weighted_verdict", "sense_weight", "weighted_fallback", "emotion2vec_truncated"}
    if weighted_fields.intersection(rows[0]):
        # 加權版與原版須評測同一批音檔，不能只挑成功的樣本計算。
        results.append(score("weighted_verdict", threshold, _setting(rows, "sense_weight"),
                             _count_flags(rows, "weighted_fallback"),
                             _count_flags(rows, "emotion2vec_truncated")))
    return results


def _text(rows):
    models = {MODELS["distilbert"]: "DistilBERT", MODELS["xlmr"]: "XLM-RoBERTa"}
    scripts = {"tw": "繁體", "cn": "簡體"}
    groups = {(model, script): {} for model in models for script in scripts}
    expected = {}
    for row in rows:
        group = groups[row["model"], row["script"]]
        key = row["id"].strip()
        if not key or key in group or expected.setdefault(key, row["expected"]) != row["expected"]:
            raise ValueError
        group[key] = row["expected"], row["predicted"]
    results = []
    for (model, script), group in groups.items():
        if group.keys() != expected.keys():
            raise ValueError
        results.append(dict(model=models[model], script=scripts[script],
                            **_scores(group.values(), LABELS)))
    return results


def _read(path, summarize, source="local"):
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            fields = reader.fieldnames
            if not fields or len(fields) != len(set(fields)) or not all(fields):
                raise ValueError
            rows = list(reader)
            if not rows or any(None in r or None in r.values() for r in rows):
                raise ValueError
        return dict(status="ok", source=source, rows=summarize(rows))
    except FileNotFoundError:
        return dict(status="missing", source=source, rows=[])
    except (OSError, csv.Error, KeyError, ValueError):
        return dict(status="invalid", source=source, rows=[])


def dashboard_data(root: Path) -> dict:
    """重新讀取固定來源。本機資料有誤時警示，僅在缺檔時使用文字基準。"""
    audio = _read(root / "eval/results/predictions.csv", _audio)
    text = _read(root / "eval/text_results/predictions.csv", _text)
    if text["status"] == "missing":
        text = _read(root / "report/benchmarks/predictions.csv", _text, "benchmark")
    return {"audio": audio, "text": text}
