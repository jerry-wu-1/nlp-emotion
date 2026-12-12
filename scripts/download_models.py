"""預載目前部署需要的模型。第一次執行須聯網。"""
import argparse
from pathlib import Path
import sys

if __package__ in {"", None}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--asr-only", action="store_true", help="只載入語音模型與 VAD")
    group.add_argument("--text-only", action="store_true", help="只載入目前選定的文字模型")
    args = parser.parse_args()
    failures = []
    if not args.text_only:
        try:
            from src.asr_sensevoice import get_model
            get_model()
            print("SenseVoiceSmall 與 FSMN-VAD 已載入。")
        except Exception as exc:
            print("語音模型載入失敗", type(exc).__name__, exc, file=sys.stderr)
            failures.append("ASR")
    if not args.asr_only:
        try:
            from src.text_sentiment import get_model
            get_model()
            print("文字模型已載入。")
        except Exception as exc:
            print("文字模型載入失敗", type(exc).__name__, exc, file=sys.stderr)
            failures.append("text")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
