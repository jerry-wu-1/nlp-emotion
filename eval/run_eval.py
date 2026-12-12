"""用實際錄音評測。--mock 只檢查程式流程，不輸出實驗值。"""

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.contracts import POLARITIES, VERDICTS
from src.fusion import TEXT_CONF_MIN, fuse_at_threshold


def load_cases(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        cases = list(csv.DictReader(handle))
    if not cases:
        raise ValueError("錄音清單是空的。")
    seen = set()
    for i, case in enumerate(cases, 2):
        name = case.get("filename")
        if (not name or name in seen or Path(name).name != name
                or case.get("expected_text") not in POLARITIES
                or case.get("expected_speech") not in POLARITIES
                or case.get("expected_verdict") not in VERDICTS):
            raise ValueError(f"清單第 {i} 行的檔名重複、格式有誤或標籤未定義。")
        seen.add(name)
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


def predict_case(case, output, alternate):
    a, b, c = output["asr"], output["text_sentiment"], output["fusion"]
    if any(output["mode"].get(k) != "real" for k in ("asr", "text", "fusion")):
        raise ValueError("正式評測禁止使用模擬資料，請關閉 MOCK_ASR、MOCK_TEXT、MOCK_FUSION。")
    error = a.get("error") or b.get("error")
    if error or c["sub_type"] == "INVALID_SCORES":
        raise ValueError(f"{case['filename']} 推論失敗，請先排除錯誤。{error or c['explanation']}")
    other = fuse_at_threshold(a, b, alternate)
    return {
        **case, "transcript": a["text"], "speech_emotion": a["speech_emotion"],
        "text_model": b["model_name"], "speech": c["speech_polarity"],
        "text": b["label"] if a["text"].strip() else "unknown",  # 使用原始分類
        **{f"score_{label}": b["scores"].get(label) for label in ("positive", "neutral", "negative")},
        "text_after_threshold": c["text_polarity"], "confidence": c["confidence"],
        "verdict": c["verdict"], "rule": c["rule_id"], "explanation": c["explanation"],
        "alt_verdict": other["verdict"], "alt_rule": other["rule_id"],
    }


def save_results(rows, out, alternate):
    import pandas as pd
    from matplotlib.figure import Figure
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    metrics = []
    mismatches = frame.verdict != frame.expected_verdict
    for pred in ("speech", "text", "verdict", "alt_verdict"):
        exp = frame["expected_" + pred.removeprefix("alt_")]
        valid = exp != "unknown"  # 靜音不列入語氣和文字的三分類分母
        correct = frame[pred] == exp
        n = int(valid.sum())
        hits = int((valid & correct).sum())
        threshold = {"verdict": TEXT_CONF_MIN, "alt_verdict": alternate}.get(pred)
        metrics.append(dict(metric=pred, threshold=threshold, correct=hits,
                            total=n, accuracy=hits / n if n else None))
        mismatches |= valid & ~correct

    def write(df, filename, index=False):
        df.to_csv(out / filename, index=index, encoding="utf-8-sig")

    write(frame, "predictions.csv")
    write(frame[mismatches], "errors.csv")
    write(pd.DataFrame(metrics), "metrics.csv")
    print(pd.DataFrame(metrics).to_string(index=False))
    fig = Figure(figsize=(12, 6), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, column, threshold in zip(axes, ["verdict", "alt_verdict"], [TEXT_CONF_MIN, alternate]):
        cm = confusion_matrix(frame.expected_verdict, frame[column], labels=VERDICTS)
        matrix = pd.DataFrame(cm, index=VERDICTS, columns=VERDICTS)
        write(matrix.rename_axis("expected/predicted"), f"confusion_{column}.csv", index=True)
        ConfusionMatrixDisplay(cm, display_labels=VERDICTS).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d", xticks_rotation=30)
        ax.set_title(f"Text threshold = {threshold:g}")
    fig.savefig(out / "confusion.png", dpi=160)
    print(f"評測結果已寫入 {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="檢查六組模擬資料，不計分")
    parser.add_argument("--cases", type=Path, default=ROOT / "data/eval_set.csv")
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "data/eval_audio")
    parser.add_argument("--output", type=Path, default=ROOT / "eval/results")
    parser.add_argument("--compare", type=float, default=.7, help="比較用文字信心門檻")
    args = parser.parse_args()
    if args.mock or os.getenv("MOCK_ASR") == "1":
        return smoke_test()
    if "1" in (os.getenv("MOCK_TEXT"), os.getenv("MOCK_FUSION")):
        parser.error("正式評測需關閉 MOCK_TEXT 和 MOCK_FUSION。只檢查流程可加 --mock。")
    if not 0 <= args.compare <= 1:
        parser.error("--compare 必須介於 0 與 1 之間。")
    try:
        cases = load_cases(args.cases)
        missing = [r["filename"] for r in cases if not (args.audio_dir / r["filename"]).is_file()]
        if missing:
            parser.error(f"缺少 {len(missing)} 個音檔，請先把 {missing[0]} 等錄音放入 {args.audio_dir}。"
                         "只檢查流程可加 --mock。")
        from src.pipeline import analyze
        rows = []
        for i, row in enumerate(cases, 1):
            print(f"[{i}/{len(cases)}] {row['filename']}")
            output = analyze(str(args.audio_dir / row["filename"]))
            rows.append(predict_case(row, output, args.compare))
        save_results(rows, args.output, args.compare)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
