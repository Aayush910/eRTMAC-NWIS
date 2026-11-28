"""Ingest every PDF in a folder with the same pipeline the API uses.

Usage (from the backend folder):
    python -m app.ingestion.ingest_folder data/synthetic/pdfs --synthetic --source synthetic:seed_v1
"""
import argparse
from pathlib import Path

from app.core.exceptions import DuplicateDocumentError, FileValidationError
from app.database.connection import SessionLocal
from app.ingestion.pipeline import ingest_document


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest all PDFs in a folder.")
    parser.add_argument("folder")
    parser.add_argument("--source", required=True, help="provenance text, e.g. synthetic:seed_v1")
    kind = parser.add_mutually_exclusive_group(required=True)  # you must state which one it is
    kind.add_argument("--synthetic", action="store_true", help="the documents are synthetic")
    kind.add_argument("--real", action="store_true", help="the documents are real public data")
    args = parser.parse_args()

    with SessionLocal() as db:
        for path in sorted(Path(args.folder).glob("*.pdf")):
            try:
                doc = ingest_document(
                    db, filename=path.name, content=path.read_bytes(),
                    is_synthetic=args.synthetic, data_source=args.source,
                )
                print(f"{path.name}: {doc.status} ({doc.page_count} pages, {doc.chunk_count} chunks)"
                      + (f" - {doc.error_message}" if doc.error_message else ""))
            except DuplicateDocumentError:
                print(f"{path.name}: skipped (already ingested)")
            except FileValidationError as exc:
                print(f"{path.name}: rejected ({exc})")


if __name__ == "__main__":
    main()