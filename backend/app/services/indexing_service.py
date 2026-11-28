"""Put document chunks into the vector index."""
import logging

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import settings
from app.core.exceptions import EmbeddingMismatchError, IndexingError, NotIndexableError
from app.database.models import Document
from app.ingestion import embedding
from app.rag import vector_store

logger = logging.getLogger(__name__)


def index_document(db: Session, document_id: int) -> Document:
    """Embed a document's chunks and store the vectors. Safe to run again (re-index)."""
    document = db.get(Document, document_id)
    if document is None:
        raise LookupError("Document not found")
    if document.status not in ("extracted", "indexed"):
        raise NotIndexableError(
            f"Only documents with successfully extracted text can be indexed (current status: {document.status}).")
    chunks = list(document.chunks)
    if not chunks:
        raise NotIndexableError("The document has no text chunks to index.")

    try:
        embedder = embedding.get_embedder()
        texts = [embedding.build_embedding_text(c, document.original_filename) for c in chunks]
        vectors = embedder.embed_documents(texts)          # embed first: if this fails, old vectors stay
        vector_store.delete_document_vectors(document.id)  # then replace the old ones (re-index)
        vector_store.add_chunks(embedder.model_name, chunks, vectors)
    except EmbeddingMismatchError:
        raise
    except Exception as exc:
        logger.exception("Indexing failed for document %s", document_id)
        raise IndexingError("The document could not be indexed. Check the server log for details.") from exc

    for chunk in chunks:
        chunk.vector_id = vector_store.vector_id(chunk)
    document.status = "indexed"
    db.commit()
    db.refresh(document)
    return document


def index_stats(db: Session) -> dict:
    def count(status: str) -> int:
        return db.scalar(select(func.count()).select_from(Document).where(Document.status == status))

    return {
        "embedding_model": settings.embedding_model,
        "collection": settings.chroma_collection,
        "vectors": vector_store.vector_count(),
        "indexed_documents": count("indexed"),
        "documents_waiting_for_index": count("extracted"),
    }