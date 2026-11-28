"""Pick the right loader for a file type."""
from pathlib import Path

from app.core.exceptions import IngestionError
from app.ingestion.csv_loader import load_csv
from app.ingestion.docx_loader import load_docx
from app.ingestion.document_content import LoadedDocument
from app.ingestion.excel_loader import load_xlsx
from app.ingestion.ocr import ocr_scanned_pages
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.txt_loader import load_txt


def _load_pdf_document(path: Path) -> LoadedDocument:
    pages = load_pdf(path)
    extra = ocr_scanned_pages(path, pages)  # fills in the text of scanned pages
    tables = sum(1 for page in pages if page.source_type == "table")
    if tables:
        extra["tables_extracted"] = tables
    page_count = max((page.page_number for page in pages), default=0)
    method = "pymupdf+tesseract" if extra.get("ocr_pages") else "pymupdf"
    return LoadedDocument(pages, method, page_count=page_count, inherit_scope="unit", extra_metadata=extra)


def load_document(path: Path, extension: str) -> LoadedDocument:
    extension = extension.lower()
    if extension == ".pdf":
        return _load_pdf_document(path)
    if extension == ".docx":
        return LoadedDocument(load_docx(path), "python-docx", inherit_scope="document")
    if extension == ".txt":
        return LoadedDocument(load_txt(path), "plain-text", inherit_scope="document")
    if extension == ".csv":
        return LoadedDocument(load_csv(path), "pandas-csv", inherit_scope="unit")
    if extension == ".xlsx":
        return LoadedDocument(load_xlsx(path), "pandas-openpyxl", inherit_scope="unit")
    raise IngestionError(f"Unsupported file type '{extension}'.")