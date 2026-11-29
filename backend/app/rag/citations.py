"""Build citations from DATABASE records, never from LLM text."""
import re

from app.rag.retriever import RetrievedChunk

CITATION_RE = re.compile(r"\[(\d{1,3})\]")
SNIPPET_CHARS = 500


def build_sources(used: list[RetrievedChunk]) -> list[dict]:
    sources = []
    for number, item in enumerate(used, start=1):
        chunk = item.chunk
        snippet = chunk.content if len(chunk.content) <= SNIPPET_CHARS else chunk.content[:SNIPPET_CHARS].rstrip() + "..."
        sources.append({
            "number": number,
            "chunk_id": chunk.id,
            "document_id": chunk.document_id,
            "document_name": chunk.document.original_filename,
            "page_number": chunk.page_number,
            "section_label": chunk.section_label,
            "well_code": chunk.well_code,
            "formation_name": chunk.formation_name,
            "depth_start": chunk.depth_start,
            "depth_end": chunk.depth_end,
            "depth_reference": chunk.depth_reference,
            "incident_type": chunk.incident_type,
            "source_type": chunk.source_type,
            "from_ocr": chunk.source_type == "ocr",
            "snippet": snippet,
            "score": round(item.score, 4),
            "vector_score": round(item.vector_score, 3) if item.vector_score is not None else None,
            "keyword_score": round(item.keyword_score, 3) if item.keyword_score is not None else None,
            "rerank_score": round(item.rerank_score, 3) if item.rerank_score is not None else None,
            "data_source": chunk.data_source,
            "is_synthetic": bool(chunk.is_synthetic),
            "also_in": list(item.also_in),
            "cited": False,  # set to True later for sources the answer actually cites
        })
    return sources