"""可核對的音訊統計與文字表面線索；不是兩個模型的內部注意力或權重。"""
from __future__ import annotations

import re
from .asr_sensevoice import SAMPLE_RATE, AudioSource

EMOTION_WORDS = (
    "開心", "快樂", "幸福", "感動", "興奮", "喜歡", "太棒了", "棒", "很好", "美味",
    "失望", "難過", "傷心", "沮喪", "生氣", "討厭", "糟透了", "糟糕", "害怕", "醜死了",
    "开心", "快乐", "喜欢", "难过", "伤心", "失望", "糟透了", "讨厌", "生气", "太棒了",
)
NEGATIONS = ("一點都不", "一点都不", "並不是", "并不是", "不太", "不是", "沒有", "没有", "不能", "無法", "无法", "不", "沒", "没", "別", "别")
CONTRASTS = ("雖然", "虽然", "但是", "不過", "不过", "可是", "然而", "卻", "却", "反而", "儘管", "尽管", "即使", "結果", "结果", "但")


def _matches(text: str, words: tuple[str, ...]) -> list[str]:
    """找出最長且互不重疊的字面片段，避免「不是」重複列出「不」。"""
    taken = [False] * len(text)
    found = []
    for term in sorted(set(words), key=lambda x: (-len(x), x)):
        for match in re.finditer(re.escape(term), text):
            if not any(taken[match.start():match.end()]):
                found.append((match.start(), term))
                for i in range(match.start(), match.end()):
                    taken[i] = True
    return [term for _, term in sorted(found)]


def text_clues(text: str) -> dict[str, list[str]]:
    """只計算可驗證的文字線索，不宣稱模型依這些詞下判斷。"""
    text = (text or "").strip()
    punct = []
    questions = text.count("?") + text.count("？")
    exclaims = text.count("!") + text.count("！")
    if questions:
        punct.append(f"問號 ×{questions}")
    if exclaims:
        punct.append(f"驚嘆號 ×{exclaims}")
    if not punct and text:
        punct.append("未見問號或驚嘆號")
    return {
        "情緒字詞": _matches(text, EMOTION_WORDS),
        "否定用語": _matches(text, NEGATIONS),
        "轉折用語": _matches(text, CONTRASTS),
        "句型與標點提示": punct,
    }


def acoustic_features(samples, transcript: str, sample_rate: int = 16000) -> dict:
    """取得音高、相對能量、估計停頓與字速；皆是描述性測量，非情緒因果解釋。"""
    import numpy as np

    wave = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not wave.size or not np.isfinite(wave).all():
        raise ValueError("音訊為空或包含無效數值")

    step = int(sample_rate * 0.02)  # 20 ms
    n = wave.size // step
    # 完整幀與全段 RMS 共用一次平方；全段仍納入最後不足 20 ms 的取樣。
    squares = np.square(wave, dtype=np.float64)
    chunks = squares[:n * step].reshape(n, step) if n else squares.reshape(1, -1)
    rms = np.sqrt(np.mean(chunks, axis=1))
    global_rms = float(np.sqrt(np.mean(squares)))
    del chunks, squares
    dbfs = round(20 * float(np.log10(max(global_rms, 1e-9))), 1)

    # 由相對能量推估活動區間，不等於 VAD 的語音切分。
    threshold = max(0.0015, float(np.percentile(rms, 90)) * 0.2)
    active = rms >= threshold
    active_sec = float(active.sum()) * (step / sample_rate)
    pause_frames = max(1, round(0.16 / (step / sample_rate)))
    pause_count = 0
    pause_sec = 0.0
    if active.any():
        lo, hi = np.flatnonzero(active)[[0, -1]]
        section = ~active[lo:hi + 1]
        runs = re.findall(r"1+", "".join("1" if flag else "0" for flag in section))
        long_runs = [len(run) for run in runs if len(run) >= pause_frames]
        pause_count = len(long_runs)
        pause_sec = round(sum(long_runs) * step / sample_rate, 2)
    chars = len(re.findall(r"[\u4e00-\u9fff]", transcript or ""))
    char_rate = round(chars / active_sec, 2) if chars and active_sec > 0 else None

    energy_spread = None
    if active.sum() >= 2:
        live = rms[active]
        low = max(float(np.percentile(live, 10)), 1e-8)
        high = max(float(np.percentile(live, 90)), low)
        energy_spread = round(20 * float(np.log10(high / low)), 1)

    # 音高僅測量前 20 秒以避免長音檔在 CPU 上造成額外負擔。
    pitch_mid = pitch_span = None
    analyzed = min(round(wave.size / sample_rate, 2), 20.0)
    segment = wave[:20 * sample_rate]
    pitch_frames = len(segment) // step
    if len(segment) >= sample_rate // 2 and active[:pitch_frames].any():
        try:
            import torch
            from torchaudio.functional import detect_pitch_frequency
            freqs = detect_pitch_frequency(
                torch.as_tensor(segment).unsqueeze(0), sample_rate,
                frame_time=0.02, win_length=5, freq_low=75, freq_high=450,
            )[0].cpu().numpy()
            usable = min(len(freqs), pitch_frames)
            voiced = freqs[:usable][active[:usable] & (freqs[:usable] >= 75) & (freqs[:usable] <= 450)]
            if len(voiced) >= 4:
                pitch_mid = round(float(np.median(voiced)), 1)
                pitch_span = round(float(np.percentile(voiced, 90) - np.percentile(voiced, 10)), 1)
        except (ImportError, OSError, RuntimeError, ValueError):
            # 音高不可用時仍顯示其他指標；不影響情緒模型與融合結果。
            pass

    return {
        "rms_dbfs": dbfs,
        "energy_spread_db": energy_spread,
        "pitch_median_hz": pitch_mid,
        "pitch_spread_hz": pitch_span,
        "pitch_analyzed_s": analyzed,
        "pause_count": pause_count,
        "pause_total_s": pause_sec,
        "chinese_chars_per_s": char_rate,
    }


def extract_acoustic_features(audio_path: str | AudioSource, transcript: str) -> dict:
    """重用專案 FFmpeg 解碼規則，獨立於語音模型推論。"""
    source = AudioSource.from_input(audio_path)
    return acoustic_features(source.samples, transcript, SAMPLE_RATE)
