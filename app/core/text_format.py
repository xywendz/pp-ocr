from __future__ import annotations

import re

# 换行、制表、全角空格、不换行空格等所有常见空白字符
_WHITESPACE = r"[ \t\r\n\f\v\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]"
_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u2060\ufeff]")
_WHITESPACE_RUNS = re.compile(rf"{_WHITESPACE}+")

# 标点后的换行通常对应原文换行，需要保留
_LINE_BREAK_PUNCTUATION = frozenset("。，、；：！？…）》」』】〉”’.,;:!?)]}%\"'")

# CJK 汉字、全角标点（中文语境下与空格相邻通常属于 OCR 噪声）
_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef"
_CJK_TRAILING_SPACE = re.compile(rf"(?<=[{_CJK}]) +")
_CJK_LEADING_SPACE = re.compile(rf" +(?=[{_CJK}])")
_BEFORE_PUNCT = re.compile(r" +([,.;:!?%)\]}])")
_AFTER_OPEN_PUNCT = re.compile(r"([(\[{]) +")


def _clean_line(text: str) -> str:
    """清理单行内的多余空白，保留英文单词间距。"""
    if not text:
        return ""
    cleaned = _ZERO_WIDTH.sub("", text)
    cleaned = _WHITESPACE_RUNS.sub(" ", cleaned)
    cleaned = _CJK_TRAILING_SPACE.sub("", cleaned)
    cleaned = _CJK_LEADING_SPACE.sub("", cleaned)
    cleaned = _BEFORE_PUNCT.sub(r"\1", cleaned)
    cleaned = _AFTER_OPEN_PUNCT.sub(r"\1", cleaned)
    return cleaned.strip()


def _ends_with_punctuation(text: str, end: int) -> bool:
    """检查 end 之前最近的非空白字符是否为标点。"""
    pos = end - 1
    while pos >= 0 and text[pos].isspace():
        pos -= 1
    return pos >= 0 and text[pos] in _LINE_BREAK_PUNCTUATION


def clean_ocr_text(text: str) -> str:
    """清理 OCR 文本：去掉多余换行、空格和全角空格，保留标点后的原文换行。"""
    if not text:
        return ""
    raw = _ZERO_WIDTH.sub("", str(text))
    parts: list[str] = []
    last = 0
    for match in _WHITESPACE_RUNS.finditer(raw):
        segment = match.group()
        parts.append(raw[last : match.start()])
        if "\n" in segment and _ends_with_punctuation(raw, match.start()):
            parts.append("\n")
        else:
            parts.append(" ")
        last = match.end()
    parts.append(raw[last:])

    lines: list[str] = []
    for line in "".join(parts).split("\n"):
        cleaned = _clean_line(line)
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def format_layout_text(text: str) -> str:
    """整理排版文本：去除行首尾空格、折叠连续空行并规范每行空白。"""
    if not text:
        return ""
    lines: list[str] = []
    normalized = str(text).replace("\r\n", "\n").replace("\r", "\n")
    for raw in normalized.split("\n"):
        cleaned = _clean_line(raw)
        if not cleaned:
            if lines and lines[-1] != "":
                lines.append("")
            continue
        lines.append(cleaned)
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)
