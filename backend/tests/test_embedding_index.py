import pytest
from sqlalchemy import select

from app.config import settings
from app.core.exceptions import EmbeddingMismatchError, NotIndexableError
from app.database.models import Incident
from app.database.seed import seed_synthetic_data
from app.database.synthetic_reports import generate_reports
from app.ingestion import embedding
from app.ingestion.pipeline import ingest_document
from app.rag import vector_store
from app.rag.retriever import retrieve
from app.services import document_services as document_service, indexing_service


@pytest.fixture()
def raw_dir(tmp_path, monkeypatch):
    path = tmp_path / "raw"
    monkeypatch.setattr(settings, "raw_dir", str(path))
    return path


@pytest.fixture()
def reports(db, raw_dir, tmp_path):
    """All 12 synthetic PDF reports: text extracted, not yet indexed."""
    seed_synthetic_data(db)
    generate_reports(db, tmp_path / "pdfs")
    docs = [
        ingest_document(db, filename=p.name, content=p.read_bytes(), is_synthetic=True, data_source="synthetic:seed_v1")
        for p in sorted((tmp_path / "pdfs").glob("*.pdf"))
    ]
    assert all(d.status == "extracted" for d in docs)
    return docs


def test_index_document_sets_status_and_vector_ids(db, reports):
    document = indexing_service.index_document(db, reports[0].id)
    assert document.status == "indexed"
    assert all(c.vector_id == f"c{c.id}" for c in document.chunks)
    assert vector_store.vector_count() == document.chunk_count


def test_reindex_does_not_duplicate_vectors(db, reports):
    document = reports[0]
    indexing_service.index_document(db, document.id)
    indexing_service.index_document(db, document.id)
    assert vector_store.vector_count() == document.chunk_count


def test_delete_document_removes_its_vectors(db, reports):
    first, second = reports[0], reports[1]
    indexing_service.index_document(db, first.id)
    indexing_service.index_document(db, second.id)
    total, first_count = vector_store.vector_count(), first.chunk_count
    assert document_service.delete_document(db, first.id)
    assert vector_store.vector_count() == total - first_count


def test_failed_document_cannot_be_indexed(db, reports):
    document = reports[0]
    document.status = "failed"
    db.commit()
    with pytest.raises(NotIndexableError):
        indexing_service.index_document(db, document.id)


def test_model_mismatch_is_detected(db, reports):
    indexing_service.index_document(db, reports[0].id)
    with pytest.raises(EmbeddingMismatchError):
        vector_store.query("some-other-model", [0.0] * 256, n_results=3)


def test_where_builder():
    assert vector_store.build_where() is None
    assert vector_store.build_where(well_code="NW-001") == {"well_code": "NW-001"}
    assert vector_store.build_where(well_code="NW-001", incident_type="Kick") == {
        "$and": [{"well_code": "NW-001"}, {"incident_type": "Kick"}]}


def test_embedding_text_contains_document_and_well(reports):
    chunk = reports[0].chunks[0]
    text = embedding.build_embedding_text(chunk, "x.pdf")
    assert "Document: x.pdf" in text
    assert f"Well: {chunk.well_code}" in text
    assert chunk.content in text


def test_retrieval_with_well_filter_finds_the_incident_page(db, reports):
    for document in reports:
        indexing_service.index_document(db, document.id)
    incident = db.scalars(select(Incident).where(Incident.incident_type == "Lost Circulation")).first()
    well_code = incident.well.well_code

    results = retrieve(db, "lost circulation fluid losses", well_code=well_code)
    assert results
    assert all(r.chunk.well_code == well_code for r in results)
    assert results[0].chunk.incident_type == "Lost Circulation"
    assert results[0].chunk.page_number == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_identical_text_is_collapsed_and_recorded(db, raw_dir):
    text = "Daily note for NW-003. A kick was detected at 900 m MD in the Harbor Sandstone."
    docs = [
        ingest_document(db, filename=name, content=(text + tail).encode(), is_synthetic=True, data_source="test")
        for name, tail in [("a.txt", "\n"), ("b.txt", "\n\n")]
    ]
    for document in docs:
        indexing_service.index_document(db, document.id)
    results = retrieve(db, "kick Harbor Sandstone")
    assert len(results) == 1
    names = {results[0].chunk.document.original_filename, *results[0].also_in}
    assert names == {"a.txt", "b.txt"}