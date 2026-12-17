"""語音模組。只有辨識非靜音音檔時才載入 FunASR 和 PyTorch。"""
from __future__ import annotations

import json
import logging
import os
import re
import struct
import subprocess
import threading
import time
import wave
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

from .contracts import ASRResult, SPEECH_EMOTIONS

SAMPLE_RATE = 16000
MIN_SECONDS, MAX_SECONDS = 0.2, 300
# PCM、單聲道、取樣率、每秒位元組數、幀大小、每個取樣的位元數。
_PCM16_FMT = b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, SAMPLE_RATE, 2 * SAMPLE_RATE, 2, 16)
TAG = re.compile(r"<\|([^|<>]+)\|>")
LANGUAGES = {"zh", "en", "yue", "ja", "ko"}
EVENTS = {"Speech", "BGM", "Applause", "Laughter", "Cry", "Sneeze", "Breath", "Cough"}
_model = None
_lock = threading.RLock()
_log = logging.getLogger(__name__)
_SCORE_TAGS = ("HAPPY", "SAD", "ANGRY", "NEUTRAL", "FEARFUL", "DISGUSTED",
               "SURPRISED", "OTHER", "EMO_UNKNOWN")


class AudioInputError(ValueError):
    """可直接顯示在介面上的輸入或設定錯誤。"""


def _model_source(variable: str, default: str) -> str:
    configured = os.getenv(variable, "").strip()
    if not configured:
        return default
    directory = Path(configured).expanduser()
    if not directory.is_dir():
        raise AudioInputError(f"{variable} 須指向存在的本機模型資料夾。")
    return str(directory.resolve())


def get_model():
    """只在初始化成功後快取，避免兩次請求同時載入。"""
    global _model
    with _lock:
        if _model is None:
            model = _model_source("ASR_MODEL_DIR", "iic/SenseVoiceSmall")
            vad_model = _model_source("VAD_MODEL_DIR", "fsmn-vad")
            import torch
            from funasr import AutoModel

            device = os.getenv("ASR_DEVICE", "auto").lower()
            if device not in {"auto", "cpu", "cuda", "cuda:0"}:
                raise AudioInputError("ASR_DEVICE 只接受 auto、cpu、cuda 或 cuda:0")
            use_cuda = device != "cpu" and torch.cuda.is_available()
            _model = AutoModel(
                model=model,
                vad_model=vad_model,
                vad_kwargs={"max_single_segment_time": 30000},
                device="cuda:0" if use_cuda else "cpu",
                disable_update=True,
            )
        return _model


def _read_pcm_wav(path: Path):
    """直接讀取符合目標格式的 PCM16 WAV，其他容器或編碼交給 FFmpeg。"""
    if path.suffix.lower() not in (".wav", ".wave"):
        return None
    try:
        with path.open("rb") as stream:
            # wave.getsampwidth() 僅回傳整數位元組，還需排除 12 位等非標準格式。
            header = stream.read(36)
            if header[:4] != b"RIFF" or header[8:] != _PCM16_FMT:
                return None
            actual = os.fstat(stream.fileno()).st_size
            declared = int.from_bytes(header[4:8], "little")
            if declared in (0, 0xffffffff) or declared + 8 < actual:
                return None
            if declared + 8 > actual:
                raise AudioInputError("無法解碼音檔，WAV 音訊資料不完整。")
            stream.seek(0)
            with wave.open(stream, "rb") as wav:
                # 允許 data 前的中繼資料，尾端另有區塊時交給 FFmpeg 判讀。
                length = stream.tell() + wav.getnframes() * 2
                if length < actual:
                    return None
                frames = min(wav.getnframes(), SAMPLE_RATE * (MAX_SECONDS + 1))
                raw = wav.readframes(frames)
                if length > actual or len(raw) != frames * 2:
                    raise AudioInputError("無法解碼音檔，WAV 音訊資料不完整。")
    except (wave.Error, EOFError, OSError, RuntimeError):
        return None

    import numpy as np
    # FFmpeg pcm_s16le → f32le 將 -32768 映射到 -1，32767 略小於 1。
    return np.multiply(np.frombuffer(raw, dtype="<i2"), 1 / 32768, dtype=np.float32)


def convert_audio(path: Path):
    """只解碼本機音檔第一條音軌。最多多讀一秒以識別超長音檔。"""
    import numpy as np

    samples = _read_pcm_wav(path)
    if samples is not None:
        return samples

    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror",
        "-protocol_whitelist", "file",
        "-format_whitelist", "wav,mp3,ogg,flac,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,aac,aiff",
        "-i", str(path.resolve()), "-map", "0:a:0", "-t", str(MAX_SECONDS + 1),
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
    ]
    try:
        output = subprocess.run(command, check=True, capture_output=True, timeout=60)
    except FileNotFoundError as exc:
        raise AudioInputError("找不到 FFmpeg，請安裝並確認已加入 PATH。") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise AudioInputError("無法解碼音檔，請檢查檔案或改用 WAV 格式。") from exc
    # 產生可寫的浮點陣列，避免從唯讀 bytes 建立 PyTorch 張量。
    samples = np.frombuffer(output.stdout, dtype="<f4").copy()
    if not np.isfinite(samples).all():
        raise AudioInputError("音訊取樣值異常，請重新錄音。")
    return samples


@dataclass(frozen=True)
class AudioSource:
    """一次分析專用。通過路徑檢查後才解碼，不跨請求保存波形。"""

    path: str | Path

    @classmethod
    def from_input(cls, value: str | Path | AudioSource) -> AudioSource:
        return value if isinstance(value, cls) else cls(value)

    @cached_property
    def samples(self):
        return convert_audio(Path(self.path))


def parse_output(raw: str) -> dict:
    """同一個 text 可能含多組語言、情緒和事件標籤。"""
    tags = TAG.findall(raw)
    languages = [tag for tag in tags if tag in LANGUAGES]
    emotions = [tag for tag in tags if tag in SPEECH_EMOTIONS and tag != "UNKNOWN"]
    meaningful = [tag for tag in emotions if tag != "NEUTRAL"]
    # Counter 在票數相同時優先採用最早出現的標籤。
    votes = meaningful or emotions
    emotion = Counter(votes).most_common(1)[0][0] if votes else "UNKNOWN"
    language = Counter(languages).most_common(1)[0][0] if languages else "unknown"
    # 不讓上一段英文的字尾黏到下一段英文的字首。
    clean = TAG.sub(lambda m: " " if m[1] == "en" else "", raw)
    text = " ".join(clean.split())
    if not text or ("nospeech" in tags and not languages):
        language, emotion, text = "nospeech", "UNKNOWN", ""
    return {
        "language": language,
        "speech_emotion": emotion,
        "events": list(dict.fromkeys(t for t in tags if t in EVENTS)),
        "text": text,
        "raw_output": raw,
    }


def merge_results(results) -> dict:
    """FunASR 可回傳多個結果，也可能已將所有片段串入同一個 text。"""
    if isinstance(results, dict):
        results = [results]
    if not isinstance(results, (list, tuple)) or any(
        not isinstance(r, dict) or not isinstance(r.get("text"), str) for r in results
    ):
        raise RuntimeError("非預期的 FunASR 輸出格式")
    return parse_output("\n".join(r["text"] for r in results))


@lru_cache(maxsize=1)
def _file_emotion_ids(directory):
    vocab = json.loads((Path(directory) / "tokens.json").read_text(encoding="utf-8"))
    return len(vocab), [vocab.index(f"<|{tag}|>") for tag in _SCORE_TAGS]


def _emotion_ids(model):
    """優先使用目前模型的詞表，避免不同版本共用寫死的 token 編號。"""
    kwargs = getattr(model, "kwargs", {})
    sp = getattr(kwargs.get("tokenizer"), "sp", None)
    if sp is not None:
        tokens = [f"<|{tag}|>" for tag in _SCORE_TAGS]
        ids = [sp.piece_to_id(token) for token in tokens]
        # 不存在的詞可能都映射成同一個 unk ID。
        if [sp.id_to_piece(i) for i in ids] != tokens:
            raise ValueError("SenseVoice 缺少情緒標籤")
        return sp.get_piece_size(), ids
    folder = (getattr(model, "model_path", None) or kwargs.get("model_path")
              or os.getenv("ASR_MODEL_DIR"))
    if not folder:
        raise ValueError("找不到 SenseVoice 詞表")
    return _file_emotion_ids(folder)


@contextmanager
def _observe_emotions(model):
    """僅在該次 generate 期間觀察 CTC；失敗仍保留原本轉錄及規則判讀。"""
    scores, rows = {}, []

    def observe(_layer, _args, output):
        if rows is None:
            return
        try:
            # 第 2 個位置是情緒。只複製該位置，不留完整語音張量。
            rows.append(output[:, 1, :].detach().float().cpu().clone())
        except Exception:
            rows.append(None)

    try:
        size, ids = _emotion_ids(model)
        handle = model.model.ctc.ctc_lo.register_forward_hook(observe)
    except Exception:
        _log.warning("無法取得 SenseVoice 情緒輸出層或詞表")
        yield scores
        return
    try:
        yield scores
    finally:
        try:
            handle.remove()
        except Exception:
            _log.warning("無法移除 SenseVoice 取分 hook，停用該次觀察器")
            rows = None
    if not rows:
        return
    try:
        import torch
        logits = torch.cat(rows, dim=0)
        if logits.shape[1] != size:
            raise ValueError("輸出維度與詞表不一致")
        # 和訓練特徵完全相同：先對完整詞表計算，再取九類並平均所有片段。
        values = logits.double().softmax(-1)[:, ids].mean(0)
        if torch.isfinite(values).all():
            scores.update(zip(_SCORE_TAGS, values.tolist()))
    except Exception:
        _log.warning("SenseVoice 分段分數不可用")


def transcribe(audio_path: str | AudioSource, *, collect_scores: bool = False) -> ASRResult:
    """供 pipeline 呼叫。靜音屬正常輸入，解碼或推論失敗才設定 error。"""
    started = time.perf_counter()
    result: ASRResult = {
        "audio_path": "", "language": "nospeech", "speech_emotion": "UNKNOWN",
        "events": [], "text": "", "raw_output": "", "duration_sec": 0.0,
        "latency_ms": 0, "error": None,
    }
    try:
        source = AudioSource.from_input(audio_path)
        audio_path = source.path
        if not audio_path or not isinstance(audio_path, (str, Path)):
            raise AudioInputError("請選擇音檔或錄製一段語音。")
        result["audio_path"] = str(audio_path)
        path = Path(audio_path)
        if not path.is_file():
            raise AudioInputError("找不到音檔，請重新選擇。")
        samples = source.samples
        duration = len(samples) / SAMPLE_RATE
        result["duration_sec"] = round(duration, 4)
        if duration < MIN_SECONDS or duration > MAX_SECONDS:
            raise AudioInputError(f"音檔長度須介於 {MIN_SECONDS} 與 {MAX_SECONDS} 秒。")
        if not samples.any():
            return result
        # FunASR 會維護推論參數。共用一個模型時，將多位使用者的請求依序處理。
        with _lock:
            model = get_model()
            with _observe_emotions(model) if collect_scores else nullcontext() as scores:
                results = model.generate(
                    # 隔離第三方模型可能對輸入的原地修改，保留原始波形給其他分析。
                    input=samples.copy(), cache={}, language="auto", use_itn=True,
                    batch_size_s=60, merge_vad=True, merge_length_s=15,
                )
        result.update(merge_results(results))
        if scores and result["text"]:
            result["emotion_scores"] = scores
    except AudioInputError as exc:
        result["error"] = str(exc)
    except Exception as exc:
        _log.exception("語音辨識失敗")
        result["error"] = f"語音辨識失敗（{type(exc).__name__}），請檢查套件及模型快取。"
    finally:
        result["latency_ms"] = round((time.perf_counter() - started) * 1000)
    return result
