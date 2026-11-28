"""Pick the right loader for a file type."""
from pathlib import Path

from app.core.exceptions import IngestionError
from app.ingestion.csv_loader import load_csv
from app.ingestion.docx_loader import load_docx
from app.ingestion.document_content import LoadedDocument
from app.ingestion.excel_loader import load_xlsx
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.txt_loader import load_txt


def load_document(path: Path, extension: str) -> LoadedDocument:
    extension = extension.lower()
    if extension == ".pdf":
        pages = load_pdf(path)
        return LoadedDocument(pages, "pymupdf", page_count=len(pages), inherit_scope="unit")
    if extension == ".docx":
        return LoadedDocument(load_docx(path), "python-docx", inherit_scope="document")
    if extension == ".txt":
        return LoadedDocument(load_txt(path), "plain-text", inherit_scope="document")
    if extension == ".csv":
        return LoadedDocument(load_csv(path), "pandas-csv", inherit_scope="unit")
    if extension == ".xlsx":
        return LoadedDocument(load_xlsx(path), "pandas-openpyxl", inherit_scope="unit")
    raise IngestionError(f"Unsupported file type '{extension}'.")