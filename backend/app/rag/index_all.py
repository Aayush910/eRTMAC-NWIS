"""Index documents from the command line.

Usage (from the backend folder):
    python -m app.rag.index_all              # index documents that are extracted but not yet indexed
    python -m app.rag.index_all --rebuild    # wipe the index and re-index every document
"""
import argparse
import time

from sqlalchemy import select

from app.core.exceptions import IndexingError
from app.database.connection import SessionLocal
from app.database.models import Document
from app.ingestion import embedding
from app.rag import vector_store
from app.services import indexing_service


def main() -> None:
    parser = argparse.ArgumentParser(description="Add document chunks to the vector index.")
    parser.add_argument("--rebuild", action="store_true", help="delete the index and re-index everything")
    args = parser.parse_args()

    statuses = ("extracted", "indexed") if args.rebuild else ("extracted",)
    with SessionLocal() as db:
        if args.rebuild:
            vector_store.reset_collection(embedding.get_embedder().model_name)
            print("Index wiped.")
        documents = [(d.id, d.original_filename) for d in db.scalars(
            select(Document).where(Document.status.in_(statuses)).order_by(Document.id))]
        print(f"{len(documents)} document(s) to index.")
        for document_id, name in documents:
            started = time.perf_counter()
            try:
                document = indexing_service.index_document(db, document_id)
                print(f"{name}: {document.chunk_count} chunks indexed in {time.perf_counter() - started:.1f}s")
            except IndexingError as exc:
                print(f"{name}: FAILED ({exc})")
    print(f"Vectors in the index: {vector_store.vector_count()}")


if __name__ == "__main__":
    main()