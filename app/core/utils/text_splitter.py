"""
按段落与句子边界切分文本，控制分块大小、重叠和总量，并保留用于还原连续片段的字符范围。
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

from app.core.constants import (
    ERR_KB_CHUNK_COUNT_EXCEEDED,
    ERR_KB_CHUNK_OVERLAP_ERROR,
    ERR_KB_CHUNK_TOTAL_CHARS_EXCEEDED,
)
from app.core.exceptions import ParameterException


@dataclass(frozen=True, slots=True)
class _SplitChunk:
    content: str
    start: int
    end: int


class TextSplitter:
    def __init__(self, chunk_size: int, chunk_overlap: int):
        """校验分块大小与重叠关系并保存切分配置。"""
        if chunk_overlap >= chunk_size:
            raise ParameterException(ERR_KB_CHUNK_OVERLAP_ERROR)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(
        self,
        text: str,
        *,
        max_chunks: int | None = None,
        max_total_chars: int | None = None,
    ) -> list[str]:
        """按分块数量和累计字符预算切分文本并返回正文列表。"""
        _, chunks = self._split_with_spans(text, max_chunks, max_total_chars)
        return [chunk.content for chunk in chunks]

    def reconstruct_chunk_range(self, text: str, start_index: int, end_index: int) -> str | None:
        """根据分块编号还原规范文本中的连续内容。"""
        normalized_text, chunks = self._split_with_spans(text)
        if start_index < 0 or end_index < start_index or end_index >= len(chunks):
            return None
        return normalized_text[chunks[start_index].start : chunks[end_index].end]

    def _split_with_spans(
        self,
        text: str,
        max_chunks: int | None = None,
        max_total_chars: int | None = None,
    ) -> tuple[str, list[_SplitChunk]]:
        """整理段落、生成带字符范围的分块并校验数量与累计大小。"""
        normalized_text = text.replace("\r\n", "\n").strip()
        if not normalized_text:
            return "", []

        paragraphs: list[str] = []
        for raw_paragraph in re.split(r"\n\s*\n+", normalized_text):
            paragraph = raw_paragraph.strip()
            if paragraph:
                paragraphs.append(paragraph)

        normalized_text = "\n\n".join(paragraphs)
        paragraph_spans: list[tuple[str, int, int]] = []
        cursor = 0
        for paragraph in paragraphs:
            start = cursor
            end = start + len(paragraph)
            paragraph_spans.append((paragraph, start, end))
            cursor = end + 2

        chunks: list[_SplitChunk] = []
        total_chars = 0

        def add_chunk(chunk: _SplitChunk) -> None:
            """校验本次分块的数量及累计字符预算后收录内容。"""
            nonlocal total_chars
            if not chunk.content:
                return
            if max_chunks is not None and len(chunks) >= max_chunks:
                raise ParameterException(ERR_KB_CHUNK_COUNT_EXCEEDED, max_chunks=max_chunks)
            next_total_chars = total_chars + len(chunk.content)
            if max_total_chars is not None and next_total_chars > max_total_chars:
                raise ParameterException(
                    ERR_KB_CHUNK_TOTAL_CHARS_EXCEEDED,
                    max_chars=max_total_chars,
                )
            chunks.append(chunk)
            total_chars = next_total_chars

        current = ""
        current_start: int | None = None
        current_end: int | None = None

        for paragraph, paragraph_start, paragraph_end in paragraph_spans:
            if len(paragraph) > self.chunk_size:
                if current:
                    add_chunk(_SplitChunk(content=current.strip(), start=current_start or 0, end=current_end or 0))
                    current = ""
                    current_start = None
                    current_end = None
                for chunk in self._split_long_text_with_spans(paragraph, paragraph_start):
                    add_chunk(chunk)
                continue

            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if len(candidate) <= self.chunk_size:
                if not current:
                    current_start = paragraph_start
                current = candidate
                current_end = paragraph_end
            else:
                if current:
                    add_chunk(_SplitChunk(content=current.strip(), start=current_start or 0, end=current_end or 0))
                current = paragraph
                current_start = paragraph_start
                current_end = paragraph_end

        if current:
            add_chunk(_SplitChunk(content=current.strip(), start=current_start or 0, end=current_end or 0))

        return normalized_text, chunks

    def _split_long_text_with_spans(self, text: str, base_start: int) -> Iterator[_SplitChunk]:
        """按句子边界和重叠设置拆分长段落并交付字符范围。"""
        start = 0
        text_length = len(text)
        step = self.chunk_size - self.chunk_overlap

        while start < text_length:
            hard_end = min(start + self.chunk_size, text_length)
            end = self._find_sentence_boundary(text, start, hard_end)
            raw_chunk = text[start:end]
            chunk = raw_chunk.strip()
            if chunk:
                leading_trim = len(raw_chunk) - len(raw_chunk.lstrip())
                trailing_trim = len(raw_chunk) - len(raw_chunk.rstrip())
                chunk_start = base_start + start + leading_trim
                chunk_end = base_start + end - trailing_trim
                yield _SplitChunk(content=chunk, start=chunk_start, end=chunk_end)
            if end >= text_length:
                break
            next_start = end - self.chunk_overlap
            start = next_start if next_start > start else start + step

    def _split_long_text(self, text: str) -> list[str]:
        """按长文本切分规则返回正文分块列表。"""
        return [chunk.content for chunk in self._split_long_text_with_spans(text, 0)]

    def _find_sentence_boundary(self, text: str, start: int, hard_end: int) -> int:
        """在分块后段查找句子分隔位置以确定切分边界。"""
        if hard_end >= len(text):
            return hard_end

        boundary_chars = "。！？；.!?;\n"
        search_start = start + max(int(self.chunk_size * 0.6), 1)
        for index in range(hard_end - 1, search_start - 1, -1):
            if text[index] in boundary_chars:
                return index + 1
        return hard_end
