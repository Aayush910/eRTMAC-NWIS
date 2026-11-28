"""Business logic for documents."""
from pathlib import Path
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.database.models import Document, DocumentChunk


def list_documents(
    db: Session, skip: int = 0, limit: int = 100,
    status: Optional[str] = None, search: Optional[str] = None,
) -> list[Document]:
    stmt = select(Document).order_by(Document.created_at.desc(), Document.id.desc())
    if status:
        stmt = stmt.where(Document.status == status)
    if search:
        stmt = stmt.where(Document.original_filename.ilike(f"%{search}%"))
    return list(db.scalars(stmt.offset(skip).limit(limit)))


def get_document(db: Session, document_id: int) -> Optional[Document]:
    return db.get(Document, document_id)


def get_chunks(db: Session, document_id: int) -> list[DocumentChunk]:
    stmt = (
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
    )
    return list(db.scalars(stmt))


def delete_document(db: Session, document_id: int) -> bool:
    """Delete the document row (chunks and well links go with it) and the stored file.
    In Stage 5 this will also remove the vectors from ChromaDB."""
    document = db.get(Document, document_id)
    if document is None:
        return False
    stored_filename = document.stored_filename
    db.delete(document)
    db.commit()
    # Path(...).name guarantees we can only ever delete inside the raw folder.
    (Path(settings.raw_dir) / Path(stored_filename).name).unlink(missing_ok=True)
    return True