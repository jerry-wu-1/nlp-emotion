"""用實際錄音評測。--mock 只檢查程式流程，不輸出實驗值。"""

import argparse
import csv
import os
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.contracts import POLARITIES, VERDICTS
from src.fusion import TEXT_CONF_MIN, fuse_at_threshold
from eval.metrics import FALLBACK_LABELS, best_weights, matrix_scores


def load_cases(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        cases = list(csv.DictReader(handle))
    if not cases:
        raise ValueError("錄音清單是空的。")
    seen = set()
    for i, case in enumerate(cases, 2):
        name = case.get("filename")
        if (not name or not name.strip() or name.strip().casefold() in seen or Path(name).name != name
                or case.get("expected_text") not in POLARITIES
                or case.get("expected_speech") not in POLARITIES
                or case.get("expected_verdict") not in VERDICTS):
            raise ValueError(f"清單第 {i} 行的檔名重複、格式有誤或標籤未定義。")
        seen.add(name.strip().casefold())
    return cases


def smoke_test():
    os.environ.update(MOCK_ASR="1", MOCK_TEXT="1", MOCK_FUSION="0")
    from src.pipeline import analyze

    print("模擬語音和文字，使用正式融合規則。僅供流程測試。")
    for name in ("happy", "sad", "flat", "sarcasm", "bitter", "silence"):
        out = analyze(name + ".wav")
        result = out["fusion"]
        if (result["rule_id"] not in ("R0", "R1", "R2", "R3", "R4")
                or (result["rule_id"] == "R0") != (name == "silence")
                or out["asr"]["error"]):
            raise SystemExit(f"模擬流程失敗，請檢查 {name} 的輸出。")
        print(name, result["rule_id"], result["verdict_zh"])


def new_sweep():
    # 常數記憶體，只保留 101 個四類混淆矩陣。
    return [[[0] * len(VERDICTS) for _ in VERDICTS] for _ in range(101)]


def _accumulate(sweep, actual, output):
    from src.fusion import weight_sweep

    if output["weighted"]["fallback"]:
        predictions = [output["fusion"]["verdict"]] * 101
    else:
        points = weight_sweep(output["asr"], output["text_sentiment"], output.get("emotion2vec"))
        predictions = [decision["verdict"] for decision, info in points if not info["fallback"]]
    if len(predictions) != 101:
        raise ValueError("權重搜尋結果不完整，請檢查語音分數。")
    actual_index = VERDICTS.index(actual)
    for matrix, predicted in zip(sweep, predictions):
        matrix[actual_index][VERDICTS.index(predicted)] += 1


def summarize_sweep(sweep, run_id, fallback, truncated):
    """輸出固定的彙整欄位，絕不寫入單筆預測或原始分數。"""
    results = []
    for percent, matrix in enumerate(sweep):
        stats = matrix_scores(matrix, VERDICTS)
        applied = stats["n"] - fallback
        if not applied:
            return []
        results.append(dict(run_id=run_id, sense_percent=percent, applied=applied,
                            fallback=fallback, truncated=truncated,
                            **{k: stats[k] for k in ("n", "accuracy", "macro_f1", "f1",
                                                      "fp", "fn", "undetermined")}))
    return results


def predict_case(case, output, alternate, *, sweep=None):
    a, b, c = output["asr"], output["text_sentiment"], output["fusion"]
    if any(output["mode"].get(k) != "real" for k in ("asr", "text", "fusion")):
        raise ValueError("正式評測禁止使用模擬資料，請關閉 MOCK_ASR、MOCK_TEXT、MOCK_FUSION。")
    invalid = {"INVALID_SCORES", "FUSION_ERROR", "ASR_ERROR", "TEXT_ERROR"}
    if a.get("error") or b.get("error") or c["sub_type"] in invalid:
        raise ValueError("模型或融合規則執行失敗，請先排除錯誤。")
    other = fuse_at_threshold(a, b, alternate)
    if other["sub_type"] in invalid:
        raise ValueError("替代門檻判讀失敗。")
    extra = {}
    if "weighted" in output:
        dual, weighted = output.get("fusion_dual"), output["weighted"]
        if not dual or dual["sub_type"] in invalid or not weighted:
            raise ValueError("加權判讀失敗。")
        code = weighted.get("fallback_code")
        if code not in FALLBACK_LABELS:
            code = "unknown"
        extra = {
            "weighted_verdict": dual["verdict"], "weighted_rule": dual["rule_id"],
            "sense_weight": weighted["sense_weight"],
            "weighted_fallback": int(bool(weighted["fallback"])),
            "fallback_code": code if weighted["fallback"] else "",
            "emotion2vec_truncated": int(bool(output.get("emotion2vec", {}).get("truncated"))),
        }
        if sweep is not None:
            _accumulate(sweep, case["expected_verdict"], output)
    # 若清單沿用舊版 predictions.csv，不能把上次的加權欄位當成本次結果。
    previous = {"weighted_verdict", "weighted_rule", "weighted_fallback",
                "sense_weight", "emotion2vec_truncated", "fallback_code", "run_id", "text_truncated"}
    clean_case = {k: v for k, v in case.items() if k not in previous}
    return {
        **clean_case, "transcript": a["text"], "speech_emotion": a["speech_emotion"],
        "text_model": b["model_name"], "text_truncated": int(bool(b.get("truncated"))),
        "speech": c["speech_polarity"],
        "text": b["label"] if a["text"].strip() else "unknown",  # 使用原始分類
        **{f"score_{label}": b["scores"].get(label) for label in ("positive", "neutral", "negative")},
        "text_after_threshold": c["text_polarity"], "confidence": c["confidence"],
        "verdict": c["verdict"], "rule": c["rule_id"], "explanation": c["explanation"],
        "alt_verdict": other["verdict"], "alt_rule": other["rule_id"],
        "threshold": TEXT_CONF_MIN, "alt_threshold": alternate, **extra,
    }


def save_results(rows, out, alternate, *, sweep=None):
    import pandas as pd
    from matplotlib.figure import Figure
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    metrics = []
    mismatches = frame.verdict != frame.expected_verdict
    thresholds = {"verdict": TEXT_CONF_MIN, "alt_verdict": alternate}
    points = []
    if "weighted_verdict" in frame:
        fallback = int(frame.weighted_fallback.sum())
        truncated = int(frame.emotion2vec_truncated.sum())
        print(f"加權套用 {len(rows) - fallback}/{len(rows)} 筆，回退 {fallback} 筆，截短 {truncated} 筆。")
        if sweep is not None:
            run_id = uuid4().hex
            frame["run_id"] = run_id
            points = summarize_sweep(sweep, run_id, fallback, truncated)
        if fallback < len(rows):
            thresholds["weighted_verdict"] = TEXT_CONF_MIN
        else:
            print("本批全部沿用原判讀，沒有可評估的加權結果。")
    for pred in ("speech", "text", *thresholds):
        exp = frame["expected_verdict"] if pred in thresholds else frame["expected_" + pred]
        valid = exp != "unknown"  # 靜音不列入語氣和文字的三分類分母
        correct = frame[pred] == exp
        n = int(valid.sum())
        hits = int((valid & correct).sum())
        threshold = thresholds.get(pred)
        metrics.append(dict(metric=pred, threshold=threshold, correct=hits,
                            total=n, accuracy=hits / n if n else None))
        mismatches |= valid & ~correct

    def write(df, filename, index=False):
        df.to_csv(out / filename, index=index, encoding="utf-8-sig")

    write(frame[mismatches], "errors.csv")
    write(pd.DataFrame(metrics), "metrics.csv")
    print(pd.DataFrame(metrics).to_string(index=False))
    fig = Figure(figsize=(6 * len(thresholds), 6), layout="constrained")
    axes = fig.subplots(1, len(thresholds))
    for ax, (column, threshold) in zip(axes, thresholds.items()):
        cm = confusion_matrix(frame.expected_verdict, frame[column], labels=VERDICTS)
        matrix = pd.DataFrame(cm, index=VERDICTS, columns=VERDICTS)
        write(matrix.rename_axis("expected/predicted"), f"confusion_{column}.csv", index=True)
        ConfusionMatrixDisplay(cm, display_labels=VERDICTS).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d", xticks_rotation=30)
        title = f"Text threshold = {threshold:g}"
        if column == "weighted_verdict":
            title += f' · SenseVoice {100*frame["sense_weight"].iloc[0]:g}%'
        ax.set_title(title)
    fig.savefig(out / "confusion.png", dpi=160)
    if points:
        write(pd.DataFrame(points), "weight_sweep.csv")
        winners = best_weights(points)
        print(f'本批探索最高 Macro-F1 {points[winners[0]]["macro_f1"]:.2%}，'
              f'共 {len(winners)} 組。詳見自動評測頁，模型預設值不變。')
    # 最後發布主檔。中途失敗或舊掃描殘留時，儀表板仍會拒絕混用不同批次。
    write(frame, "predictions.csv")
    print(f"評測結果已寫入 {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="檢查六組模擬資料，不計分")
    parser.add_argument("--cases", type=Path, default=ROOT / "data/eval_set.csv")
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "data/eval_audio")
    parser.add_argument("--output", type=Path, default=ROOT / "eval/results")
    parser.add_argument("--compare", type=float, default=.7, help="比較用文字信心門檻")
    parser.add_argument("--sense-weight", type=float, default=.4,
                        help="啟用 emotion2vec+ 時，另比較加權語音結果（SenseVoice 權重 0～1）")
    args = parser.parse_args()
    if args.mock or os.getenv("MOCK_ASR") == "1":
        return smoke_test()
    if "1" in (os.getenv("MOCK_TEXT"), os.getenv("MOCK_FUSION")):
        parser.error("正式評測需關閉 MOCK_TEXT 和 MOCK_FUSION。只檢查流程可加 --mock。")
    if not 0 <= args.compare <= 1:
        parser.error("--compare 必須介於 0 與 1 之間。")
    if not 0 <= args.sense_weight <= 1:
        parser.error("--sense-weight 必須介於 0 與 1 之間。")
    try:
        cases = load_cases(args.cases)
        missing = [r["filename"] for r in cases if not (args.audio_dir / r["filename"]).is_file()]
        if missing:
            parser.error(f"缺少 {len(missing)} 個音檔，請先把 {missing[0]} 等錄音放入 {args.audio_dir}。"
                         "只檢查流程可加 --mock。")
        from src.pipeline import analyze
        rows = []
        options = {}
        if os.getenv("EMOTION2VEC_ENABLED") == "1":
            options = dict(strategy="weighted", sense_weight=args.sense_weight)
        sweep = new_sweep() if options else None
        for i, row in enumerate(cases, 1):
            print(f"[{i}/{len(cases)}] {row['filename']}")
            output = analyze(str(args.audio_dir / row["filename"]), **options)
            if options and not output.get("weighted"):
                raise ValueError("缺少加權判讀，無法進行同批比較。")
            rows.append(predict_case(row, output, args.compare, sweep=sweep))
        save_results(rows, args.output, args.compare, sweep=sweep)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
