"""The ingestion pipeline: validate, store, extract, chunk, tag, save."""
import logging
from pathlib import Path
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.core.exceptions import DuplicateDocumentError, IngestionError
from app.database.models import Document, DocumentChunk, Well, WellDocument
from app.ingestion.chunking import chunk_pages
from app.ingestion.file_validator import validate_upload
from app.ingestion.metadata_extractor import extract_chunk_metadata, extract_well_codes
from app.ingestion.pdf_loader import load_pdf
from app.utils.file_utils import sha256_bytes

logger = logging.getLogger(__name__)


def _single(values: list[str]) -> Optional[str]:
    """Exactly one distinct value gives that value; none or several gives None (never guess)."""
    return values[0] if len(values) == 1 else None


def _extract_and_store(db: Session, document: Document, path: Path) -> None:
    pages = load_pdf(path)
    document.page_count = len(pages)

    if not any(page.has_text for page in pages):
        raise IngestionError(
            "No extractable text was found. This looks like a scanned PDF; OCR support is added in a later stage."
        )

    chunks = chunk_pages(pages)
    page_codes = {page.page_number: extract_well_codes(page.full_text) for page in pages}

    # Work out each chunk's well: its own single code first, else the page header's single code.
    prepared = []
    for chunk in chunks:
        meta = extract_chunk_metadata(chunk.content)
        well_code = _single(meta.well_codes) or _single(page_codes[chunk.page_number])
        prepared.append((chunk, meta, well_code))

    codes_in_document = {code for codes in page_codes.values() for code in codes}
    known: dict[str, int] = {}  # only wells that really exist in our database
    if codes_in_document:
        known = {
            well.well_code: well.id
            for well in db.scalars(select(Well).where(Well.well_code.in_(codes_in_document)))
        }

    for chunk, meta, well_code in prepared:
        db.add(DocumentChunk(
            document_id=document.id,
            chunk_index=chunk.index,
            page_number=chunk.page_number,
            content=chunk.content,
            source_type=chunk.source_type,
            well_code=well_code,
            well_id=known.get(well_code),
            formation_name=_single(meta.formations),
            depth_start=meta.depth_start,
            depth_end=meta.depth_end,
            depth_reference=meta.depth_reference,
            incident_type=_single(meta.incident_types),
            data_source=document.data_source,
            is_synthetic=document.is_synthetic,
        ))

    for well_id in sorted(set(known.values())):
        db.add(WellDocument(well_id=well_id, document_id=document.id))

    document.chunk_count = len(prepared)
    document.extracted_metadata = {
        "extraction_method": "pymupdf",
        "well_codes": sorted(codes_in_document),
        "unregistered_well_codes": sorted(codes_in_document - set(known)),
        "formations": sorted({f for _, meta, _ in prepared for f in meta.formations}),
        "incident_types": sorted({t for _, meta, _ in prepared for t in meta.incident_types}),
        "pages_without_text": [page.page_number for page in pages if not page.has_text],
    }
    document.status = "extracted"
    db.commit()


def ingest_document(
    db: Session,
    *,
    filename: str,
    content: bytes,
    is_synthetic: bool,
    data_source: str,
    uploaded_by: Optional[int] = None,
    doc_type: Optional[str] = None,
) -> Document:
    """Ingest one uploaded file. Raises FileValidationError / DuplicateDocumentError for bad
    uploads. If reading the PDF fails, the document is saved with status "failed"."""
    validated = validate_upload(filename, content)

    file_hash = sha256_bytes(content)
    existing = db.scalar(select(Document).where(Document.file_hash == file_hash))
    if existing is not None:
        raise DuplicateDocumentError(existing.id)

    raw_dir = Path(settings.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{file_hash[:16]}_{validated.safe_name}"
    stored_path = raw_dir / stored_filename
    stored_path.write_bytes(content)

    document = Document(
        original_filename=validated.safe_name,
        stored_filename=stored_filename,
        file_hash=file_hash,
        file_type=validated.extension.lstrip("."),
        file_size_bytes=len(content),
        doc_type=doc_type,
        status="processing",
        data_source=data_source,
        is_synthetic=is_synthetic,
        uploaded_by=uploaded_by,
    )
    db.add(document)
    db.commit()
    db.refresh(document)

    try:
        _extract_and_store(db, document, stored_path)
    except Exception as exc:
        db.rollback()  # discard half-saved chunks, but keep the document row
        if isinstance(exc, IngestionError):
            message = str(exc)
        else:
            logger.exception("Failed to extract document id=%s", document.id)
            message = "The PDF could not be read. It may be corrupted or in an unsupported format."
        document.status = "failed"
        document.error_message = message  # never include file paths or stack traces
        db.commit()

    db.refresh(document)
    return document