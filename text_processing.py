from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter

from langdetect import DetectorFactory, LangDetectException, detect

from .models import Chunk, ExtractedPage

DetectorFactory.seed = 0

_SPACE_RE = re.compile(r"[ \t]+")
_BLANK_RE = re.compile(r"\n{3,}")
_WORD_RE = re.compile(r"\S+")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
    lines = [_SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    return _BLANK_RE.sub("\n\n", "\n".join(line for line in lines if line)).strip()


def detect_language(text: str) -> str:
    if len(text.strip()) < 40:
        return "unknown"
    try:
        return detect(text[:5000])
    except LangDetectException:
        return "unknown"


def remove_repeated_marginal_lines(pages: list[ExtractedPage]) -> list[ExtractedPage]:
    if len(pages) < 3:
        return pages
    occurrences: Counter[str] = Counter()
    for page in pages:
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        for line in set(lines[:3] + lines[-3:]):
            if 3 <= len(line) <= 160:
                occurrences[line] += 1
    threshold = max(3, round(len(pages) * 0.5))
    repeated = {line for line, count in occurrences.items() if count >= threshold}
    if not repeated:
        return pages
    for page in pages:
        for block in page.blocks:
            block.text = "\n".join(
                line for line in block.text.splitlines() if line.strip() not in repeated
            )
    return pages


def _token_spans(text: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in _WORD_RE.finditer(text)]


def chunk_pages(
    pages: list[ExtractedPage],
    chunk_tokens: int,
    overlap_tokens: int,
) -> list[Chunk]:
    if not pages:
        return []

    segments: list[tuple[str, int, tuple[float, float, float, float] | None, str]] = []
    for page in pages:
        for block in page.blocks:
            cleaned = normalize_text(block.text)
            if cleaned:
                segments.append((cleaned, page.page_number, block.bbox, page.extraction_method))

    separator = "\n\n"
    full_text_parts: list[str] = []
    ranges: list[tuple[int, int, int, tuple[float, float, float, float] | None, str]] = []
    cursor = 0
    for text, page_number, bbox, method in segments:
        if full_text_parts:
            cursor += len(separator)
        start = cursor
        full_text_parts.append(text)
        cursor += len(text)
        ranges.append((start, cursor, page_number, bbox, method))
    full_text = separator.join(full_text_parts)
    spans = _token_spans(full_text)
    if not spans:
        return []

    step = chunk_tokens - overlap_tokens
    chunks: list[Chunk] = []
    for token_start in range(0, len(spans), step):
        token_end = min(token_start + chunk_tokens, len(spans))
        char_start = spans[token_start][0]
        char_end = spans[token_end - 1][1]
        text = full_text[char_start:char_end].strip()
        intersecting = [
            item for item in ranges if item[0] < char_end and item[1] > char_start
        ]
        page_numbers = [item[2] for item in intersecting]
        methods = sorted({item[4] for item in intersecting})
        bboxes = [
            {"page": item[2], "bbox": list(item[3])}
            for item in intersecting
            if item[3] is not None
        ]
        identity = (
            f"{pages[0].pdf_id}:{min(page_numbers)}:{max(page_numbers)}:"
            f"{token_start}:{hashlib.sha256(text.encode()).hexdigest()}"
        )
        chunk_id = hashlib.sha256(identity.encode()).hexdigest()
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                pdf_id=pages[0].pdf_id,
                filename=pages[0].filename,
                page_start=min(page_numbers),
                page_end=max(page_numbers),
                text=text,
                language=detect_language(text),
                extraction_methods=methods,
                bboxes=bboxes,
            )
        )
        if token_end == len(spans):
            break
    return chunks

