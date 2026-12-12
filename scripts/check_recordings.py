"""依錄音清單檢查 WAV 檔案，僅讀取本機音檔，不下載或執行模型。"""
import argparse
import importlib.util
import shutil
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from eval.run_eval import load_cases
from src.asr_sensevoice import MAX_SECONDS, MIN_SECONDS, SAMPLE_RATE, convert_audio


def check_wav(path, speech, full):
    with path.open("rb") as handle:
        header = handle.read(12)
    if header[:4] not in (b"RIFF", b"RF64") or header[8:] != b"WAVE":
        raise ValueError("找不到 WAV 檔頭，請用原檔轉成 WAV。")
    if full:
        samples = convert_audio(path)
        duration = len(samples) / SAMPLE_RATE
        has_sound = samples.any()
    else:
        # 標準函式庫只能檢查支援的 PCM WAV，不做單聲道混音。
        with wave.open(str(path), "rb") as wav:
            frames = wav.getnframes()
            if wav.getframerate() <= 0:
                raise ValueError("WAV 取樣率須大於零。")
            duration = frames / wav.getframerate()
            width = wav.getsampwidth() * wav.getnchannels()
            silence = 128 if wav.getsampwidth() == 1 else 0
            has_sound = False
            while frames and duration <= MAX_SECONDS:
                count = min(frames, 8192)
                block = wav.readframes(count)
                if len(block) != count * width:
                    raise ValueError("音檔不完整。")
                has_sound |= block.count(silence) != len(block)
                frames -= count
    if not MIN_SECONDS <= duration <= MAX_SECONDS:
        raise ValueError(f"長度 {duration:.2f} 秒，需介於 {MIN_SECONDS} 至 {MAX_SECONDS} 秒。")
    if speech and not has_sound:
        raise ValueError("這段有台詞，但音檔完全靜音。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speaker", choices=list("ABCD"), type=str.upper, help="只檢查一位組員")
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "data/eval_audio")
    args = parser.parse_args(argv)
    cases = load_cases(ROOT / "data/eval_set.csv")
    full = bool(shutil.which("ffmpeg") and importlib.util.find_spec("numpy"))
    print("錄音資料夾", args.audio_dir)
    if full:
        print("使用正式流程解碼並檢查長度和靜音。")
    else:
        print("僅做 PCM WAV 基本檢查。請安裝 FFmpeg 和 NumPy 後重跑完整解碼檢查。")
    total = passed = 0
    for speaker in args.speaker or "ABCD":
        rows = [row for row in cases if row["speaker"] == speaker]
        missing, bad = [], []
        for row in rows:
            path = args.audio_dir / row["filename"]
            if not path.is_file():
                missing.append(path.name)
                continue
            try:
                check_wav(path, bool(row["prompt"].strip()), full)
            except (OSError, ValueError, EOFError, wave.Error) as exc:
                bad.append(f"{path.name}　{exc or '無法讀取 WAV，請核對格式。'}")
        valid = len(rows) - len(missing) - len(bad)
        total += len(rows)
        passed += valid
        print(f"{speaker} 組檢查通過 {valid}/{len(rows)}，缺少 {len(missing)}，異常 {len(bad)}")
        if missing:
            print("缺少", "、".join(missing))
        for message in bad:
            print(message)
    print(f"合計 {passed}/{total}。請回聽確認台詞、語氣與安靜段，程式無法判定內容。")
    return 0 if total and passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
