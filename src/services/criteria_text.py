"""
分析标准文本清洗工具。

用于处理 AI 生成 criteria 文件时夹带的拒答前言、尾部追问等无关内容，
避免把这些文本再次喂给分析模型，导致后续商品分析继续拒答。
"""

from __future__ import annotations

import re


_SECTION_START_PATTERNS = (
    r"###\s*\*\*第一部分",
    r"###\s*第一部分",
    r"\*\*第一部分",
    r"第一部分：核心分析原则",
)

_TAIL_MARKERS = (
    r"\n如果你愿意[，,].*$",
    r"\n如果需要[，,].*$",
    r"\nWould you like help with any of these instead\?.*$",
)


def normalize_criteria_text(text: str) -> str:
    """尽量提取真正的 criteria 主体，去掉拒答包袱和尾部闲聊。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""

    cleaned = _trim_to_first_section(cleaned)

    for pattern in _TAIL_MARKERS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE | re.DOTALL)

    return cleaned.strip()


def _trim_to_first_section(text: str) -> str:
    first_match_start: int | None = None
    for pattern in _SECTION_START_PATTERNS:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        if first_match_start is None or match.start() < first_match_start:
            first_match_start = match.start()

    if first_match_start is None:
        return text
    return text[first_match_start:]
