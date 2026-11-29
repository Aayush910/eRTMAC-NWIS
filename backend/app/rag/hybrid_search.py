"""Hybrid search: vector search + keyword search, merged with Reciprocal Rank Fusion."""
from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy.orm import Session

from app.ingestion import embedding
from app.rag import keyword_index, vector_store
from app.rag.keyword_index import ChunkMeta

RRF_K = 60               # standard RRF constant: a larger value flattens the difference between ranks
INCIDENT_BOOST = 0.010   # untuned starting values; the evaluation harness measures their effect
FORMATION_BOOST = 0.005

MODES = ("vector", "bm25", "hybrid")


@dataclass
class SearchFilters:
    # HARD filters: chunks that do not match are excluded.
    well_codes: list[str] = field(default_factory=list)
    document_ids: list[int] = field(default_factory=list)
    incident_type: Optional[str] = None
    depth_range: Optional[tuple[float, float]] = None   # metres; chunk depth interval must overlap
    # SOFT preferences: matching chunks rank a little higher; nothing is excluded.
    prefer_incident_types: list[str] = field(default_factory=list)
    prefer_formation_terms: list[str] = field(default_factory=list)

    def to_where(self) -> Optional[dict]:
        return vector_store.build_where(
            well_codes=self.well_codes, incident_type=self.incident_type,
            document_ids=self.document_ids, depth_range=self.depth_range)

    def accepts(self, meta: ChunkMeta) -> bool:
        """The same hard filters as to_where(), applied to the keyword index."""
        if self.well_codes and meta.well_code not in self.well_codes:
            return False
        if self.incident_type and meta.incident_type != self.incident_type:
            return False
        if self.document_ids and meta.document_id not in self.document_ids:
            return False
        if self.depth_range is not None:
            low, high = self.depth_range
            if meta.depth_start is None or meta.depth_end is None:
                return False
            if not (meta.depth_start <= high and meta.depth_end >= low):
                return False
        return True

    def boost(self, meta: ChunkMeta) -> float:
        bonus = 0.0
        if meta.incident_type and meta.incident_type in self.prefer_incident_types:
            bonus += INCIDENT_BOOST
        if meta.formation_name and any(t in meta.formation_name.lower() for t in self.prefer_formation_terms):
            bonus += FORMATION_BOOST
        return bonus


@dataclass
class Candidate:
    chunk_id: int
    vector_score: Optional[float] = None
    vector_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    score: float = 0.0   # final ranking score (meaning depends on the mode)


def search(db: Session, *, question: str, bm25_text: Optional[str], filters: SearchFilters,
           mode: str, n_candidates: int, min_vector_score: float) -> list[Candidate]:
    """Candidates sorted best first. `question` feeds the vector search, `bm25_text` the keyword search."""
    if mode not in MODES:
        raise ValueError(f"Unknown retrieval mode '{mode}'. Use one of {MODES}.")
    pool: dict[int, Candidate] = {}

    if mode in ("vector", "hybrid"):
        embedder = embedding.get_embedder()
        hits = vector_store.query(embedder.model_name, embedder.embed_query(question),
                                  n_results=n_candidates, where=filters.to_where())
        rank = 0
        for chunk_id, similarity in hits:
            if similarity < min_vector_score:
                continue
            rank += 1
            candidate = pool.setdefault(chunk_id, Candidate(chunk_id))
            candidate.vector_score, candidate.vector_rank = similarity, rank

    index = None
    if mode in ("bm25", "hybrid"):
        index = keyword_index.get_index(db)
        tokens = keyword_index.tokenize(bm25_text or question)
        for rank, (chunk_id, score) in enumerate(index.search(tokens, n_candidates, filters.accepts), start=1):
            candidate = pool.setdefault(chunk_id, Candidate(chunk_id))
            candidate.bm25_score, candidate.bm25_rank = score, rank

    for candidate in pool.values():
        if mode == "vector":
            candidate.score = candidate.vector_score or 0.0
        elif mode == "bm25":
            candidate.score = candidate.bm25_score or 0.0
        else:  # hybrid: Reciprocal Rank Fusion plus small soft boosts
            candidate.score = sum(1.0 / (RRF_K + r) for r in (candidate.vector_rank, candidate.bm25_rank) if r)
            meta = index.by_id.get(candidate.chunk_id)
            if meta is not None:
                candidate.score += filters.boost(meta)
    return sorted(pool.values(), key=lambda c: c.score, reverse=True)