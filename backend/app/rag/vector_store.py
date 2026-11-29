"""ChromaDB wrapper.

Chroma is only an INDEX here: ids, vectors and a little filter metadata. SQLite stays
the source of truth for text and citations.

Vectors are normalised and Chroma's default metric is squared L2 distance, so
    cosine similarity = 1 - distance / 2
"""
import logging
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings
from app.core.exceptions import EmbeddingMismatchError
from app.database.models import DocumentChunk

logger = logging.getLogger(__name__)
_clients: dict = {}


def _client():
    path = str(Path(settings.chroma_dir).resolve())
    if path not in _clients:
        Path(path).mkdir(parents=True, exist_ok=True)
        _clients[path] = chromadb.PersistentClient(
            path=path, settings=ChromaSettings(anonymized_telemetry=False))
    return _clients[path]


def _existing_collection():
    try:
        return _client().get_collection(settings.chroma_collection)
    except Exception:  # Chroma raises different error types by version when it is missing
        return None


def get_collection(embedding_model: str):
    """The collection, created on first use. It remembers which embedding model built it."""
    collection = _existing_collection()
    if collection is None:
        return _client().create_collection(
            settings.chroma_collection, metadata={"embedding_model": embedding_model})
    stored = (collection.metadata or {}).get("embedding_model")
    if stored and stored != embedding_model:
        raise EmbeddingMismatchError(
            f"The index was built with '{stored}' but '{embedding_model}' is configured. "
            "Rebuild the index with: python -m app.rag.index_all --rebuild"
        )
    return collection


def reset_collection(embedding_model: str):
    """Delete the whole index and start an empty one."""
    try:
        _client().delete_collection(settings.chroma_collection)
    except Exception:
        pass
    return _client().create_collection(
        settings.chroma_collection, metadata={"embedding_model": embedding_model})


def vector_id(chunk: DocumentChunk) -> str:
    return f"c{chunk.id}"


def chunk_metadata(chunk: DocumentChunk) -> dict:
    """Fields we can filter on. Chroma rejects None, so empty fields are left out."""
    raw = {
        "chunk_id": chunk.id,
        "document_id": chunk.document_id,
        "page_number": chunk.page_number,
        "well_code": chunk.well_code,
        "formation_name": chunk.formation_name,
        "incident_type": chunk.incident_type,
        "source_type": chunk.source_type,
        "depth_start": chunk.depth_start,
        "depth_end": chunk.depth_end,
        "depth_reference": chunk.depth_reference,
        "is_synthetic": bool(chunk.is_synthetic),
    }
    return {key: value for key, value in raw.items() if value is not None}


def add_chunks(embedding_model: str, chunks: list[DocumentChunk], vectors: list[list[float]], batch_size: int = 64) -> None:
    collection = get_collection(embedding_model)
    for start in range(0, len(chunks), batch_size):
        part = chunks[start:start + batch_size]
        collection.upsert(  # upsert: safe to run twice
            ids=[vector_id(c) for c in part],
            embeddings=vectors[start:start + batch_size],
            metadatas=[chunk_metadata(c) for c in part],
        )


def build_where(
    *, well_code: Optional[str] = None, well_codes: Optional[list] = None,
    incident_type: Optional[str] = None, document_id: Optional[int] = None,
    document_ids: Optional[list] = None, depth_range: Optional[tuple] = None,
) -> Optional[dict]:
    """Chroma filter. Depth filtering keeps chunks whose depth interval OVERLAPS the range
    (chunks with no depth are excluded)."""
    codes = list(well_codes or [])
    if well_code and well_code not in codes:
        codes.append(well_code)
    ids = list(document_ids or [])
    if document_id is not None and document_id not in ids:
        ids.append(document_id)

    conditions = []
    if codes:
        conditions.append({"well_code": codes[0]} if len(codes) == 1 else {"well_code": {"$in": codes}})
    if incident_type:
        conditions.append({"incident_type": incident_type})
    if ids:
        conditions.append({"document_id": ids[0]} if len(ids) == 1 else {"document_id": {"$in": ids}})
    if depth_range is not None:
        low, high = depth_range
        conditions.append({"depth_start": {"$lte": high}})
        conditions.append({"depth_end": {"$gte": low}})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def query(embedding_model: str, vector: list[float], n_results: int, where: Optional[dict] = None) -> list[tuple[int, float]]:
    """Closest chunks as (chunk_id, cosine_similarity), best first."""
    collection = get_collection(embedding_model)
    count = collection.count()
    if count == 0:
        return []
    result = collection.query(
        query_embeddings=[vector], n_results=min(n_results, count), where=where,
        include=["metadatas", "distances"],
    )
    hits = []
    for metadata, distance in zip(result["metadatas"][0], result["distances"][0]):
        similarity = max(0.0, min(1.0, 1.0 - distance / 2.0))
        hits.append((int(metadata["chunk_id"]), similarity))
    return hits


def delete_document_vectors(document_id: int) -> None:
    collection = _existing_collection()
    if collection is not None:
        collection.delete(where={"document_id": document_id})


def vector_count() -> int:
    collection = _existing_collection()
    return collection.count() if collection is not None else 0