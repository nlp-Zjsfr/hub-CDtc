"""文本分块工具。

特点：
1. 优先按完整段落切分；只有单个段落超过上限时，才进一步按句子切分。
2. 每个分块的长度不超过 max_chars。
3. 相邻分块之间尽量保留 overlap_chars 个字符左右的重叠；为了让重叠部分
   从句子或段落边界开始，可能略微超过该值，空间不足时会自动缩短。
"""

import re
from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class _Unit:
    """一个可独立拼接的文本单元及其后面的分隔符。"""

    text: str
    sep_after: str


def _split_paragraphs(text: str) -> List[str]:
    """按空行切分段落，并清理首尾空白。"""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []
    paragraphs = re.split(r"\n\s*\n", normalized)
    return [p.strip() for p in paragraphs if p.strip()]


def _sentence_parts(paragraph: str) -> List[Tuple[str, str]]:
    """把段落拆成 (句子, 句子后的空白) 列表。

    支持中英文常见句末标点。英文句号只有在后面是空白或段落末尾时才算
    句末，避免错误切分小数、网址等情况。
    """
    pattern = re.compile(r"[。！？!?；;]|\.(?=\s|$)")
    parts: List[Tuple[str, str]] = []
    start = 0

    for match in pattern.finditer(paragraph):
        end = match.end()
        # 把句子后面的空白也纳入当前片段，之后作为句子间的分隔符保留下来。
        while end < len(paragraph) and paragraph[end].isspace():
            end += 1
        raw = paragraph[start:end]
        if raw.strip():
            stripped = raw.rstrip()
            parts.append((stripped, raw[len(stripped):]))
        start = end

    if start < len(paragraph):
        raw = paragraph[start:]
        if raw.strip():
            stripped = raw.rstrip()
            parts.append((stripped, raw[len(stripped):]))

    return parts


def _hard_split(text: str, max_chars: int) -> List[str]:
    """对没有标点、无法再按句子切分的长文本做兜底硬切分。"""
    if not text:
        return []
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def _split_long_paragraph(paragraph: str, max_chars: int) -> List[_Unit]:
    """拆分超过上限的段落：先按句子，句子仍然过长时再按字符硬切分。"""
    parts = _sentence_parts(paragraph)
    if not parts:
        parts = [(paragraph, "")]

    units: List[_Unit] = []
    for index, (sentence, sentence_sep) in enumerate(parts):
        pieces = _hard_split(sentence, max_chars)
        for piece_index, piece in enumerate(pieces):
            if piece_index < len(pieces) - 1:
                sep_after = ""
            elif index < len(parts) - 1:
                sep_after = sentence_sep
            else:
                sep_after = "\n\n"
            units.append(_Unit(piece, sep_after))
    return units


def _build_units(text: str, max_chars: int) -> List[_Unit]:
    """构造切分单元：正常段落保持完整，超长段落才拆成句子/片段。"""
    units: List[_Unit] = []
    for paragraph in _split_paragraphs(text):
        if len(paragraph) <= max_chars:
            units.append(_Unit(paragraph, "\n\n"))
        else:
            units.extend(_split_long_paragraph(paragraph, max_chars))
    return units


def _overlap_suffix(text: str, target_len: int, max_len: int) -> str:
    """从文本末尾截取重叠内容。

    优先让重叠部分从句子/段落边界开始，避免新分块以半句话开头。
    优先选择不超过 target_len 的最长自然边界后缀；如果不存在，则选择
    不超过 max_len 的最短自然边界后缀（可能略微超过目标值）；
    再找不到就退回按字符截取。
    """
    if target_len <= 0 or max_len <= 0 or not text:
        return ""

    boundary_lengths: List[int] = []
    index = 0

    while index < len(text):
        char = text[index]
        next_index = index + 1

        if char in "。！？!?；;":
            while next_index < len(text) and text[next_index].isspace():
                next_index += 1
        elif char == "." and (index + 1 == len(text) or text[index + 1].isspace()):
            while next_index < len(text) and text[next_index].isspace():
                next_index += 1
        elif char == "\n":
            while next_index < len(text) and text[next_index].isspace():
                next_index += 1
        else:
            index += 1
            continue

        if 0 < next_index < len(text):
            boundary_lengths.append(len(text) - next_index)
        index = next_index

    within_target = [
        length
        for length in boundary_lengths
        if length <= target_len and length <= max_len
    ]
    if within_target:
        chosen_length = max(within_target)
    else:
        above_target = [
            length
            for length in boundary_lengths
            if target_len < length <= max_len
        ]
        if above_target:
            chosen_length = min(above_target)
        else:
            chosen_length = min(target_len, max_len)

    return text[-chosen_length:]


class TextChunker:
    """按段落优先、相邻块重叠的方式切分文本。"""

    def __init__(self, max_chars: int = 1000, overlap_chars: int = 100):
        if max_chars <= 0:
            raise ValueError("max_chars 必须大于 0")
        if overlap_chars < 0:
            raise ValueError("overlap_chars 不能小于 0")
        if overlap_chars >= max_chars:
            raise ValueError("overlap_chars 必须小于 max_chars")

        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def chunk(self, text: str) -> List[str]:
        """将文本切分为多个分块。"""
        if not isinstance(text, str):
            raise TypeError("text 必须是字符串")

        units = _build_units(text, self.max_chars)
        if not units:
            return []

        chunks: List[str] = []
        previous_chunk = ""
        start = 0
        total_units = len(units)

        while start < total_units:
            cursor = start
            parts: List[str] = []
            length = 0
            separator = ""

            # 从上个分块末尾截取重叠文本，并保证本分块至少能容纳下一个新单元。
            if previous_chunk and self.overlap_chars > 0:
                separator = units[start - 1].sep_after
                max_overlap = (
                    self.max_chars - len(units[start].text) - len(separator)
                )
                if max_overlap > 0:
                    target_overlap = min(
                        self.overlap_chars, len(previous_chunk), max_overlap
                    )
                    overlap_text = _overlap_suffix(
                        previous_chunk, target_overlap, max_overlap
                    )
                    if overlap_text:
                        parts.append(overlap_text)
                        length += len(overlap_text)
                        parts.append(separator)
                        length += len(separator)
                    else:
                        separator = ""
                else:
                    separator = ""

            # 先放入第一个新单元（前面已保证它一定放得下）。
            parts.append(units[cursor].text)
            length += len(units[cursor].text)
            cursor += 1

            # 在不超过 max_chars 的前提下继续向后拼接完整单元。
            while cursor < total_units:
                between = units[cursor - 1].sep_after
                addition = len(between) + len(units[cursor].text)
                if length + addition > self.max_chars:
                    break
                parts.append(between)
                parts.append(units[cursor].text)
                length += addition
                cursor += 1

            chunk = "".join(parts)
            chunks.append(chunk)
            previous_chunk = chunk
            start = cursor

        return chunks


def chunk_text(
    text: str,
    max_chars: int = 1000,
    overlap_chars: int = 100,
) -> List[str]:
    """便捷函数：按上限和重叠量切分文本，返回分块列表。"""
    return TextChunker(max_chars=max_chars, overlap_chars=overlap_chars).chunk(text)


if __name__ == "__main__":
    sample = (
        "第一段内容。这里介绍背景信息。\n\n"
        "第二段内容。这里进一步说明问题，并且这一段稍微长一些，用来演示分块效果。\n\n"
        "第三段内容。最后给出结论。"
    )

    for index, chunk in enumerate(
        chunk_text(sample, max_chars=50, overlap_chars=10), start=1
    ):
        print(f"--- 分块 {index}（{len(chunk)} 字符）---")
        print(chunk)
