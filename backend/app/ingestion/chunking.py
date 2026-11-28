"""Split page text into chunks that never cross a page boundary."""
import re
from dataclasses import dataclass

from app.ingestion.pdf_loader import PageContent

MIN_CHARS = 100   # a block shorter than this is joined with the following block(s)
MAX_CHARS = 1200  # a block longer than this is split at sentence ends


@dataclass
class TextChunk:
    index: int        # position within the whole document
    page_number: int
    content: str
    source_type: str = "text"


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


def _chunk_page(page: PageContent, min_chars: int, max_chars: int) -> list[str]:
    texts: list[str] = []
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
    for page in pages:
        for text in _chunk_page(page, min_chars, max_chars):
            chunks.append(TextChunk(index=len(chunks), page_number=page.page_number, content=text))
    return chunks