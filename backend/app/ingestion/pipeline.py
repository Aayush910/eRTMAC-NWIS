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
from app.ingestion.loaders import load_document
from app.ingestion.metadata_extractor import extract_chunk_metadata, extract_well_codes
from app.utils.file_utils import sha256_bytes

logger = logging.getLogger(__name__)


def _single(values: list[str]) -> Optional[str]:
    """Exactly one distinct value gives that value; none or several gives None (never guess)."""
    return values[0] if len(values) == 1 else None


def _no_text_message(document: Document, loaded) -> str:
    if document.file_type != "pdf":
        return "The file contains no readable text."
    note = loaded.extra_metadata.get("ocr_note")
    if note:
        return f"No extractable text was found. This looks like a scanned PDF. {note}"
    return "No extractable text was found. This looks like a scanned PDF and OCR could not read any text from it."


def _extract_and_store(db: Session, document: Document, path: Path) -> None:
    loaded = load_document(path, f".{document.file_type}")
    pages = loaded.pages
    document.page_count = loaded.page_count

    if not any(page.has_text for page in pages):
        raise IngestionError(_no_text_message(document, loaded))

    chunks = chunk_pages(pages)

    # Which well codes could a chunk inherit? Depends on the format (see loaders.py).
    if loaded.inherit_scope == "document":
        shared = extract_well_codes("\n".join(page.full_text for page in pages))
        unit_codes = [shared] * len(pages)
    else:
        unit_codes = [extract_well_codes(page.full_text) for page in pages]

    prepared = []
    for chunk in chunks:
        meta = extract_chunk_metadata(chunk.content)
        well_code = _single(meta.well_codes) or _single(unit_codes[chunk.unit_index])
        prepared.append((chunk, meta, well_code))

    codes_in_document = {code for codes in unit_codes for code in codes}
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
            section_label=chunk.section_label,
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

    metadata = {
        "extraction_method": loaded.method,
        "well_codes": sorted(codes_in_document),
        "unregistered_well_codes": sorted(codes_in_document - set(known)),
        "formations": sorted({f for _, meta, _ in prepared for f in meta.formations}),
        "incident_types": sorted({t for _, meta, _ in prepared for t in meta.incident_types}),
        "pages_without_text": [],
    }
    if document.file_type == "pdf":
        with_text = {page.page_number for page in pages if page.has_text}
        metadata["pages_without_text"] = [
            number for number in range(1, (loaded.page_count or 0) + 1) if number not in with_text
        ]
    metadata.update(loaded.extra_metadata)  # OCR pages, confidences, notes, table counts

    document.chunk_count = len(prepared)
    document.extracted_metadata = metadata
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
    uploads. If reading the file fails, the document is saved with status "failed"."""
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
            message = "The file could not be read. It may be corrupted or in an unsupported format."
        document.status = "failed"
        document.error_message = message  # never include file paths or stack traces
        db.commit()

    db.refresh(document)
    return document