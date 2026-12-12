"""在專案根目錄執行 python -m eval.eval_text [--smoke]。全程使用真實模型。"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.text_preprocess import variants
from src.text_sentiment import LABELS, MODELS, classify, get_model


def read_cases(path: Path, smoke: bool = False) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        cases = list(csv.DictReader(f))
    if Counter(r["expected"] for r in cases) != Counter(dict.fromkeys(LABELS, 20)):
        raise ValueError("測試集應有 60 句，每類各 20 句")
    for field in ("id", "text"):
        values = {r[field].strip() for r in cases}
        if "" in values or len(values) != len(cases):
            raise ValueError(f"{field} 不能重複或留白")
    if smoke:
        return [next(r for r in cases if r["expected"] == label) for label in LABELS]
    return cases


def write_csv(path: Path, rows: list[dict], fields) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summary(rows: list[dict]) -> dict:
    metrics = {"model": rows[0]["model"], "script": rows[0]["script"], "n": len(rows)}
    correct = sum(r["expected"] == r["predicted"] for r in rows)
    metrics.update(correct=correct, accuracy=round(correct / len(rows), 6))
    f1_scores = []
    for label in LABELS:
        tp = sum(r["expected"] == label == r["predicted"] for r in rows)
        actual = sum(r["expected"] == label for r in rows)
        predicted = sum(r["predicted"] == label for r in rows)
        score = 2 * tp / (actual + predicted) if actual + predicted else 0.0
        metrics[f"f1_{label}"] = round(score, 6)
        f1_scores.append(score)
    metrics["macro_f1"] = round(sum(f1_scores) / len(f1_scores), 6)
    return metrics


def evaluate(cases: list[dict], out: Path, smoke: bool = False) -> None:
    inputs = [(r, variants(r["text"])) for r in cases]
    predictions, totals = [], []
    for alias, model in MODELS.items():
        print(f"載入 {model}", flush=True)
        get_model(alias)  # 不把模型下載時間計入單句耗時
        for script in ("tw", "cn"):
            rows = []
            for case, scripts in inputs:
                sentence = scripts[script]
                pred = classify(sentence, alias)
                if pred["error"]:
                    raise RuntimeError(f'{alias}/{script}/{case["id"]} {pred["error"]}')
                if smoke:
                    print(alias, script, sentence, pred["label"], pred["scores"])
                rows.append({**case, "model": model, "script": script, "input": sentence,
                             "predicted": pred["label"], **pred["scores"],
                             "latency_ms": pred["latency_ms"]})
            predictions.extend(rows)
            stats = summary(rows)
            totals.append(stats)
            print(f'{alias}/{script} 答對 {stats["correct"]}/{stats["n"]}，'
                  f'準確率 {stats["accuracy"]:.2%}，Macro-F1 {stats["macro_f1"]:.3f}')
    out.mkdir(parents=True, exist_ok=True)
    errors = [r for r in predictions if r["predicted"] != r["expected"]]
    write_csv(out / "predictions.csv", predictions, predictions[0].keys())
    write_csv(out / "errors.csv", errors, predictions[0].keys())
    write_csv(out / "summary.csv", totals, totals[0].keys())
    print(f"結果已寫入 {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="每類取一句測試，另存 smoke 子目錄")
    args = parser.parse_args()
    out = ROOT / "eval" / "text_results"
    try:
        cases = read_cases(ROOT / "data" / "text_cases.csv", args.smoke)
        evaluate(cases, out / "smoke" if args.smoke else out, args.smoke)
    except Exception as exc:
        print(f"文字評測未完成，請勿把舊檔當成本次結果。{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
