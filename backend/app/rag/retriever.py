"""Find the chunks most similar to a question (simple version: vector search only)."""
from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.config import settings
from app.database.models import DocumentChunk
from app.ingestion import embedding
from app.rag import vector_store

CANDIDATE_MULTIPLIER = 3  # fetch extra candidates so copies of the same text do not crowd out other results


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    score: float                                          # cosine similarity, 0 to 1
    also_in: list[str] = field(default_factory=list)      # other documents containing identical text


def _fingerprint(text: str) -> str:
    return " ".join(text.lower().split())


def retrieve(
    db: Session, question: str, *, top_k: Optional[int] = None, min_score: Optional[float] = None,
    well_code: Optional[str] = None, incident_type: Optional[str] = None,
) -> list[RetrievedChunk]:
    top_k = top_k or settings.rag_top_k
    min_score = settings.rag_min_score if min_score is None else min_score

    embedder = embedding.get_embedder()
    vector = embedder.embed_query(question)
    where = vector_store.build_where(well_code=well_code, incident_type=incident_type)
    hits = vector_store.query(embedder.model_name, vector, n_results=top_k * CANDIDATE_MULTIPLIER, where=where)
    hits = [(chunk_id, score) for chunk_id, score in hits if score >= min_score]
    if not hits:
        return []

    rows = db.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.id.in_([chunk_id for chunk_id, _ in hits]))
        .options(selectinload(DocumentChunk.document))
    ).all()
    by_id = {row.id: row for row in rows}

    results: list[RetrievedChunk] = []
    seen: dict[str, RetrievedChunk] = {}
    for chunk_id, score in hits:  # best first
        chunk = by_id.get(chunk_id)
        if chunk is None:  # vector exists but the SQLite row was deleted: ignore it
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
        item = RetrievedChunk(chunk=chunk, score=score)
        seen[key] = item
        results.append(item)
    return results