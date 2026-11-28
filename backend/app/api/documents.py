"""Document endpoints. (Authentication is added in the security stage.)"""
import logging
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

from app.config import settings
from app.core.exceptions import (
    DuplicateDocumentError, EmbeddingMismatchError, FileValidationError,
    IndexingError, NotIndexableError,
)
from app.database.connection import get_db
from app.database.document_schemas import ChunkRead, DocumentRead
from app.ingestion.pipeline import ingest_document
from app.services import document_services as document_service, indexing_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/upload", response_model=DocumentRead, status_code=201)
def upload_document(
    file: UploadFile = File(...),
    is_synthetic: bool = Form(...),                 # no default: the uploader must state this
    data_source: str = Form(..., min_length=1),     # e.g. "synthetic:seed_v1" or "USGS public report"
    doc_type: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    # Read at most limit+1 bytes, so a huge upload cannot fill memory.
    content = file.file.read(settings.upload_max_bytes + 1)
    try:
        document = ingest_document(
            db, filename=file.filename or "", content=content,
            is_synthetic=is_synthetic, data_source=data_source, doc_type=doc_type,
        )
    except FileValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except DuplicateDocumentError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    if settings.auto_index_on_upload and document.status == "extracted":
        try:
            indexing_service.index_document(db, document.id)
        except Exception:
            # The upload itself succeeded; indexing can be retried with POST /documents/{id}/index
            logger.warning("Auto-indexing failed for document %s", document.id, exc_info=True)
    return document


@router.get("", response_model=list[DocumentRead])
def list_documents(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    status: Optional[str] = None,
    search: Optional[str] = None,
    db: Session = Depends(get_db),
):
    return document_service.list_documents(db, skip=skip, limit=limit, status=status, search=search)


@router.get("/{document_id}", response_model=DocumentRead)
def read_document(document_id: int, db: Session = Depends(get_db)):
    document = document_service.get_document(db, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@router.get("/{document_id}/chunks", response_model=list[ChunkRead])
def read_document_chunks(document_id: int, db: Session = Depends(get_db)):
    if document_service.get_document(db, document_id) is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return document_service.get_chunks(db, document_id)


@router.post("/{document_id}/index", response_model=DocumentRead)
def index_document(document_id: int, db: Session = Depends(get_db)):
    """Add a document to the vector index (or re-index it)."""
    try:
        return indexing_service.index_document(db, document_id)
    except LookupError:
        raise HTTPException(status_code=404, detail="Document not found")
    except (NotIndexableError, EmbeddingMismatchError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except IndexingError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: int, db: Session = Depends(get_db)):
    if not document_service.delete_document(db, document_id):
        raise HTTPException(status_code=404, detail="Document not found")