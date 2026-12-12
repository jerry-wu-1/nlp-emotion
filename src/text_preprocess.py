"""文字線的前處理。OpenCC 只在處理非空輸入時載入。"""
from __future__ import annotations

import logging
import os
import re
from contextvars import ContextVar
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.contracts import TextPre

_TAG = re.compile(r"<\|[^<>|]*\|>")
_last_error: ContextVar[str | None] = ContextVar("preprocessing_error", default=None)


@lru_cache(maxsize=2)
def _converter(config: str):
    from opencc import OpenCC

    return OpenCC(config)


def variants(text: str) -> dict[str, str]:
    """同一句先統一台灣用詞，再轉出簡體對照，讓兩條路徑用詞盡量一致。"""
    clean = " ".join(_TAG.sub("", text or "").replace("\u200b", "").split())
    if not clean:
        return {"tw": "", "cn": ""}
    tw = _converter("s2twp").convert(clean)
    return {"tw": tw, "cn": _converter("t2s").convert(tw)}


def last_error() -> str | None:
    """TextPre 無 error 欄，允許同一請求的呼叫端另行區分空白與轉換失敗。"""
    return _last_error.get()


def normalize(text: str) -> TextPre:
    _last_error.set(None)
    try:
        scripts = variants(text)
        script = os.getenv("TEXT_SCRIPT", "cn").strip().lower()
        if script not in scripts:
            raise ValueError("TEXT_SCRIPT 請設為 tw 或 cn")
        return {"text_tw": scripts["tw"], "text_for_model": scripts[script],
                "is_empty": not scripts[script].strip()}
    except Exception as exc:
        _last_error.set(f"文字轉換失敗，請檢查 OpenCC 和 TEXT_SCRIPT 設定（{exc}）")
        logging.getLogger(__name__).error("%s", last_error())
        return {"text_tw": "", "text_for_model": "", "is_empty": True}
