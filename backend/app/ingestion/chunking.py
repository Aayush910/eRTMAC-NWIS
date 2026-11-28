"""Split content units (PDF pages, sheets, tables, documents) into chunks."""
import re
from dataclasses import dataclass
from typing import Optional

from app.ingestion.document_content import PageContent

MIN_CHARS = 100   # a block shorter than this is joined with the following block(s)
MAX_CHARS = 1200  # a block longer than this is split at sentence ends


@dataclass
class TextChunk:
    index: int                 # position within the whole document
    unit_index: int            # which content unit (page, sheet, table...) it came from
    page_number: Optional[int]
    content: str
    source_type: str = "text"  # text or table
    section_label: Optional[str] = None


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split an over-long block at sentence boundaries."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        while len(sentence) > max_chars:  # one giant "sentence": hard cut
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _chunk_unit(page: PageContent, min_chars: int, max_chars: int) -> list[str]:
    if not page.merge_blocks:  # table rows: one chunk each, never merged
        texts: list[str] = []
        for block in page.blocks:
            texts.extend(_split_long(block, max_chars))
        return texts

    texts = []
    current: list[str] = []
    length = 0
    for block in page.blocks:
        for piece in _split_long(block, max_chars):
            if current and length + len(piece) > max_chars:
                texts.append("\n".join(current))
                current, length = [], 0
            current.append(piece)
            length += len(piece) + 1
            if length >= min_chars:  # big enough: close this chunk
                texts.append("\n".join(current))
                current, length = [], 0
    if current:
        texts.append("\n".join(current))
    return texts


def chunk_pages(pages: list[PageContent], min_chars: int = MIN_CHARS, max_chars: int = MAX_CHARS) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for unit_index, page in enumerate(pages):
        for text in _chunk_unit(page, min_chars, max_chars):
            chunks.append(TextChunk(
                index=len(chunks), unit_index=unit_index, page_number=page.page_number,
                content=text, source_type=page.source_type, section_label=page.label,
            ))
    return chunks