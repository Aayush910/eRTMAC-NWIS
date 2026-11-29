"""Shared test fixtures. Tests use a throwaway in-memory database and a throwaway
vector index, so they never touch your real data."""
import hashlib
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import settings
from app.database.connection import create_db_engine, get_db
from app.database.models import Base
from app.database.seed import seed_synthetic_data
from app.database.synthetic_reports import generate_reports
from app.ingestion import embedding
from app.ingestion.pipeline import ingest_document
from app.main import app
from app.rag import keyword_index
from app.services import indexing_service


class FakeEmbedder:
    """Deterministic stand-in for the real model: hashes words into 256 buckets.
    Texts that share words get similar vectors. Fast, offline, good enough to test plumbing."""
    model_name = "fake-hash-embedder"
    device_name = "cpu"

    def _vector(self, text: str) -> list[float]:
        vector = np.zeros(256)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % 256] += 1.0
        norm = np.linalg.norm(vector)
        return (vector / norm).tolist() if norm else vector.tolist()

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture(autouse=True)
def fake_embedder(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "chroma_dir", str(tmp_path / "chroma"))
    monkeypatch.setattr(settings, "auto_index_on_upload", False)
    monkeypatch.setattr(settings, "rag_min_score", 0.05)
    monkeypatch.setattr(settings, "rag_retrieval_mode", "hybrid")
    fake = FakeEmbedder()
    monkeypatch.setattr(embedding, "get_embedder", lambda: fake)
    keyword_index.reset_cache()   # the keyword index is shared, so every test starts clean
    yield fake
    keyword_index.reset_cache()


@pytest.fixture()
def engine():
    # StaticPool: every connection shares the same in-memory database.
    engine = create_db_engine("sqlite://", poolclass=StaticPool)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture()
def db(engine):
    with sessionmaker(bind=engine)() as session:
        yield session


@pytest.fixture()
def client(engine):
    TestSession = sessionmaker(bind=engine)
    with TestSession() as session:
        seed_synthetic_data(session)

    def override_get_db():
        session = TestSession()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture()
def indexed_reports(db, tmp_path, monkeypatch):
    """All 12 synthetic PDF reports, ingested and indexed. Returns the documents."""
    monkeypatch.setattr(settings, "raw_dir", str(tmp_path / "raw_indexed"))
    seed_synthetic_data(db)
    generate_reports(db, tmp_path / "pdfs_indexed")
    documents = []
    for path in sorted((tmp_path / "pdfs_indexed").glob("*.pdf")):
        document = ingest_document(db, filename=path.name, content=path.read_bytes(),
                                   is_synthetic=True, data_source="synthetic:seed_v1")
        indexing_service.index_document(db, document.id)
        documents.append(document)
    return documents