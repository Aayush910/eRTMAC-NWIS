"""Find the chunks most relevant to a question: hybrid search, duplicate removal, optional reranking."""
from dataclasses import dataclass, field, replace
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.config import settings
from app.database.models import DocumentChunk
from app.ingestion import embedding
from app.rag import hybrid_search
from app.rag import reranker as reranker_module
from app.rag.hybrid_search import SearchFilters
from app.rag.keyword_index import tokenize

CANDIDATE_MULTIPLIER = 3        # fetch extra candidates so copies of the same text do not crowd out other results
NEAR_DUPLICATE_JACCARD = 0.8    # word overlap above which two passages count as copies (see _near_duplicate)


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    score: float                              # final ranking score of the fusion (not a probability)
    vector_score: Optional[float] = None      # cosine similarity, if the vector search found it
    keyword_score: Optional[float] = None     # BM25 score, if the keyword search found it
    rerank_score: Optional[float] = None      # cross-encoder score, if reranking was used
    also_in: list[str] = field(default_factory=list)   # other documents containing the same text


def _fingerprint(chunk: DocumentChunk) -> tuple:
    return (chunk.well_code, " ".join(chunk.content.lower().split()))


def _near_duplicate(a: DocumentChunk, a_tokens: set, b: DocumentChunk, b_tokens: set) -> bool:
    """Same text up to small differences (for example OCR noise). To avoid merging different events it
    requires: different documents, the same well, and exactly the same depth interval."""
    if a.document_id == b.document_id or a.well_code != b.well_code:
        return False
    if (a.depth_start, a.depth_end) != (b.depth_start, b.depth_end):
        return False
    union = a_tokens | b_tokens
    return bool(union) and len(a_tokens & b_tokens) / len(union) >= NEAR_DUPLICATE_JACCARD


def _rerank(question: str, items: list[RetrievedChunk]) -> list[RetrievedChunk]:
    passages = [embedding.build_embedding_text(i.chunk, i.chunk.document.original_filename) for i in items]
    scores = reranker_module.get_reranker().score(question, passages)
    for item, score in zip(items, scores):
        item.rerank_score = score
    return sorted(items, key=lambda i: i.rerank_score, reverse=True)


def retrieve(
    db: Session, question: str, *, top_k: Optional[int] = None, min_score: Optional[float] = None,
    mode: Optional[str] = None, filters: Optional[SearchFilters] = None, bm25_text: Optional[str] = None,
    rerank: Optional[bool] = None, well_code: Optional[str] = None, incident_type: Optional[str] = None,
) -> list[RetrievedChunk]:
    """`min_score` is a floor for the VECTOR similarity only. `well_code` and `incident_type`
    are shortcuts for explicit hard filters. `rerank=None` follows the RERANK_ENABLED setting."""
    top_k = top_k or settings.rag_top_k
    min_vector = settings.rag_min_score if min_score is None else min_score
    mode = mode or settings.rag_retrieval_mode
    use_rerank = settings.rerank_enabled if rerank is None else rerank
    keep = settings.rerank_candidates if use_rerank else top_k   # how many unique passages to keep before the final cut

    filters = replace(filters) if filters is not None else SearchFilters()
    if well_code and not filters.well_codes:
        filters.well_codes = [well_code]
    if incident_type and not filters.incident_type:
        filters.incident_type = incident_type

    candidates = hybrid_search.search(
        db, question=question, bm25_text=bm25_text, filters=filters, mode=mode,
        n_candidates=max(top_k * CANDIDATE_MULTIPLIER, keep * 2), min_vector_score=min_vector)
    if not candidates:
        return []

    rows = db.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.id.in_([c.chunk_id for c in candidates]))
        .options(selectinload(DocumentChunk.document))
    ).all()
    by_id = {row.id: row for row in rows}

    kept: list[RetrievedChunk] = []
    kept_tokens: list[set] = []
    exact: dict[tuple, RetrievedChunk] = {}
    for candidate in candidates:  # best first
        chunk = by_id.get(candidate.chunk_id)
        if chunk is None:  # an index entry whose SQLite row was deleted: ignore it
            continue
        duplicate_of = exact.get(_fingerprint(chunk))
        tokens = None
        if duplicate_of is None:
            tokens = set(tokenize(chunk.content))
            for other, other_tokens in zip(kept, kept_tokens):
                if _near_duplicate(chunk, tokens, other.chunk, other_tokens):
                    duplicate_of = other
                    break
        if duplicate_of is not None:  # a copy of something already kept: remember where else it appears
            name = chunk.document.original_filename
            if name != duplicate_of.chunk.document.original_filename and name not in duplicate_of.also_in:
                duplicate_of.also_in.append(name)
            continue
        if len(kept) >= keep:
            continue
        item = RetrievedChunk(chunk=chunk, score=candidate.score,
                              vector_score=candidate.vector_score, keyword_score=candidate.bm25_score)
        kept.append(item)
        kept_tokens.append(tokens)
        exact[_fingerprint(chunk)] = item

    if use_rerank and len(kept) > 1:
        kept = _rerank(question, kept)
    return kept[:top_k]