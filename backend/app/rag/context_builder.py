"""Turn retrieved chunks into the numbered EVIDENCE block the LLM reads."""
from dataclasses import dataclass
from typing import Optional

from app.config import settings
from app.rag.retriever import RetrievedChunk


@dataclass
class BuiltContext:
    text: str
    used: list[RetrievedChunk]  # position + 1 is the evidence number


def _num(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.1f}"


def format_depth(chunk) -> Optional[str]:
    """Chunk depths are stored in metres (feet were converted at ingestion)."""
    if chunk.depth_start is None:
        return None
    reference = f" {chunk.depth_reference}" if chunk.depth_reference else ""
    if chunk.depth_end is None or chunk.depth_end == chunk.depth_start:
        return f"{_num(chunk.depth_start)} m{reference}"
    return f"{_num(chunk.depth_start)}-{_num(chunk.depth_end)} m{reference}"


def evidence_header(number: int, item: RetrievedChunk) -> str:
    chunk = item.chunk
    parts = [f"Document: {chunk.document.original_filename}"]
    if chunk.page_number is not None:
        parts.append(f"Page: {chunk.page_number}")
    if chunk.section_label:
        parts.append(f"Section: {chunk.section_label}")
    if chunk.well_code:
        parts.append(f"Well: {chunk.well_code}")
    if chunk.formation_name:
        parts.append(f"Formation: {chunk.formation_name}")
    depth = format_depth(chunk)
    if depth:
        parts.append(f"Depth: {depth}")
    if chunk.incident_type:
        parts.append(f"Incident: {chunk.incident_type}")
    if chunk.source_type == "ocr":
        parts.append("Read by OCR (may contain errors)")
    if chunk.is_synthetic:
        parts.append("SYNTHETIC DATA")
    return f"[{number}] " + " | ".join(parts)


def build_context(retrieved: list[RetrievedChunk], max_chars: Optional[int] = None) -> BuiltContext:
    limit = max_chars or settings.rag_max_context_chars
    blocks: list[str] = []
    used: list[RetrievedChunk] = []
    total = 0
    for item in retrieved:
        block = f"{evidence_header(len(used) + 1, item)}\n{item.chunk.content}"
        if used and total + len(block) > limit:
            break  # keep the best-ranked passages, drop the rest
        blocks.append(block)
        used.append(item)
        total += len(block) + 2
    return BuiltContext(text="\n\n".join(blocks), used=used)