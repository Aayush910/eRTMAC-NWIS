"""Find the chunks most relevant to a question (vector, keyword or hybrid search)."""
from dataclasses import dataclass, field, replace
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.config import settings
from app.database.models import DocumentChunk
from app.rag import hybrid_search
from app.rag.hybrid_search import SearchFilters

CANDIDATE_MULTIPLIER = 3  # fetch extra candidates so copies of the same text do not crowd out other results


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    score: float                              # final ranking score (not a probability; depends on the mode)
    vector_score: Optional[float] = None      # cosine similarity, if the vector search found it
    keyword_score: Optional[float] = None     # BM25 score, if the keyword search found it
    also_in: list[str] = field(default_factory=list)   # other documents containing identical text


def _fingerprint(text: str) -> str:
    return " ".join(text.lower().split())


def retrieve(
    db: Session, question: str, *, top_k: Optional[int] = None, min_score: Optional[float] = None,
    mode: Optional[str] = None, filters: Optional[SearchFilters] = None, bm25_text: Optional[str] = None,
    well_code: Optional[str] = None, incident_type: Optional[str] = None,
) -> list[RetrievedChunk]:
    """`min_score` is a floor for the VECTOR similarity only. `well_code` and `incident_type`
    are shortcuts for explicit hard filters."""
    top_k = top_k or settings.rag_top_k
    min_vector = settings.rag_min_score if min_score is None else min_score
    mode = mode or settings.rag_retrieval_mode

    filters = replace(filters) if filters is not None else SearchFilters()
    if well_code and not filters.well_codes:
        filters.well_codes = [well_code]
    if incident_type and not filters.incident_type:
        filters.incident_type = incident_type

    candidates = hybrid_search.search(
        db, question=question, bm25_text=bm25_text, filters=filters, mode=mode,
        n_candidates=top_k * CANDIDATE_MULTIPLIER, min_vector_score=min_vector)
    if not candidates:
        return []

    rows = db.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.id.in_([c.chunk_id for c in candidates]))
        .options(selectinload(DocumentChunk.document))
    ).all()
    by_id = {row.id: row for row in rows}

    results: list[RetrievedChunk] = []
    seen: dict[str, RetrievedChunk] = {}
    for candidate in candidates:  # best first
        chunk = by_id.get(candidate.chunk_id)
        if chunk is None:  # an index entry whose SQLite row was deleted: ignore it
            continue
        key = _fingerprint(chunk.content)
        if key in seen:  # identical text seen already: remember where else it appears
            kept = seen[key]
            name = chunk.document.original_filename
            if name != kept.chunk.document.original_filename and name not in kept.also_in:
                kept.also_in.append(name)
            continue
        if len(results) >= top_k:
            continue
        item = RetrievedChunk(chunk=chunk, score=candidate.score,
                              vector_score=candidate.vector_score, keyword_score=candidate.bm25_score)
        seen[key] = item
        results.append(item)
    return results