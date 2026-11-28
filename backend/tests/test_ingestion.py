import pymupdf
import pytest
from sqlalchemy import select

from app.config import settings
from app.core.exceptions import DuplicateDocumentError, FileValidationError
from app.database.models import Well, WellDocument
from app.database.seed import seed_synthetic_data
from app.database.synthetic_reports import generate_reports
from app.ingestion.file_validator import validate_upload
from app.ingestion.metadata_extractor import extract_chunk_metadata
from app.ingestion.pipeline import ingest_document


@pytest.fixture()
def raw_dir(tmp_path, monkeypatch):
    """Send uploaded files to a temp folder, so tests never touch data/raw."""
    path = tmp_path / "raw"
    monkeypatch.setattr(settings, "raw_dir", str(path))
    return path


@pytest.fixture()
def pdf_dir(db, tmp_path):
    seed_synthetic_data(db)
    generate_reports(db, tmp_path / "pdfs")
    return tmp_path / "pdfs"


# ---------- validator ----------
def test_rejects_unsupported_extension():
    with pytest.raises(FileValidationError):
        validate_upload("program.exe", b"data")


def test_rejects_fake_pdf():
    with pytest.raises(FileValidationError):
        validate_upload("fake.pdf", b"this is not a pdf")


def test_rejects_empty_file():
    with pytest.raises(FileValidationError):
        validate_upload("empty.pdf", b"")


def test_rejects_oversized_file():
    with pytest.raises(FileValidationError):
        validate_upload("big.pdf", b"%PDF-" + b"x" * 100, max_bytes=10)


def test_path_traversal_name_is_neutralised():
    assert validate_upload("../../evil.pdf", b"%PDF-1.4").safe_name == "evil.pdf"


# ---------- metadata extraction ----------
def test_depth_range_and_reference():
    meta = extract_chunk_metadata("Interval: 1500 - 1800 m MD")
    assert (meta.depth_start, meta.depth_end, meta.depth_reference) == (1500, 1800, "MD")


def test_feet_are_converted_to_metres():
    meta = extract_chunk_metadata("Lost circulation at 1,000 ft TVD")
    assert meta.depth_start == 304.8
    assert meta.depth_reference == "TVD"


def test_missing_values_stay_none():
    meta = extract_chunk_metadata("Nothing technical is mentioned here.")
    assert meta.depth_start is None and meta.depth_end is None
    assert meta.well_codes == [] and meta.formations == [] and meta.incident_types == []


def test_incident_keywords():
    assert extract_chunk_metadata("Differential sticking occurred at 252 m MD").incident_types == ["Differential Sticking"]
    assert extract_chunk_metadata("A kick was detected at 900 m MD").incident_types == ["Kick"]


def test_other_incident_is_never_guessed():
    text = "A planned wiper trip was extended after a survey tool malfunction."
    assert extract_chunk_metadata(text).incident_types == []


def test_well_code_and_formation():
    meta = extract_chunk_metadata("NW-001 penetrated the Kestrel Sandstone.")
    assert meta.well_codes == ["NW-001"]
    assert meta.formations == ["Kestrel Sandstone"]


# ---------- pipeline ----------
def test_ingested_report_matches_database_ground_truth(db, raw_dir, pdf_dir):
    well = db.scalars(select(Well).where(Well.well_code == "NW-001")).one()
    doc = ingest_document(
        db, filename="NW-001_report.pdf", content=(pdf_dir / "NW-001_report.pdf").read_bytes(),
        is_synthetic=True, data_source="synthetic:seed_v1",
    )
    assert doc.status == "extracted", doc.error_message
    assert doc.page_count == 3
    assert doc.chunk_count == len(doc.chunks) > 0
    assert {c.page_number for c in doc.chunks} == {1, 2, 3}
    assert all(c.well_id == well.id for c in doc.chunks)       # well inherited from the page header
    assert all(c.is_synthetic for c in doc.chunks)

    page3 = [c for c in doc.chunks if c.page_number == 3]
    for incident in well.incidents:
        chunk = next(c for c in page3 if c.depth_start == incident.depth_start)
        expected = None if incident.incident_type == "Other" else incident.incident_type
        assert chunk.incident_type == expected
        assert chunk.formation_name == incident.formation.name
        assert chunk.depth_reference == "MD"
        assert incident.description in " ".join(chunk.content.split())

    links = db.scalars(select(WellDocument).where(WellDocument.document_id == doc.id)).all()
    assert [link.well_id for link in links] == [well.id]


def test_duplicate_upload_is_rejected(db, raw_dir, pdf_dir):
    content = (pdf_dir / "NW-002_report.pdf").read_bytes()
    kwargs = dict(filename="NW-002_report.pdf", content=content, is_synthetic=True, data_source="synthetic:seed_v1")
    ingest_document(db, **kwargs)
    with pytest.raises(DuplicateDocumentError):
        ingest_document(db, **kwargs)


def test_pdf_without_text_is_marked_failed(db, raw_dir):
    blank = pymupdf.open()
    blank.new_page()
    data = blank.tobytes()
    blank.close()
    doc = ingest_document(db, filename="scan.pdf", content=data, is_synthetic=True, data_source="test")
    assert doc.status == "failed"
    assert "OCR" in doc.error_message


def test_corrupted_pdf_fails_without_leaking_paths(db, raw_dir):
    doc = ingest_document(db, filename="broken.pdf", content=b"%PDF-1.4 garbage", is_synthetic=True, data_source="test")
    assert doc.status == "failed"
    assert str(raw_dir) not in (doc.error_message or "")


# ---------- API ----------
def test_upload_list_chunks_delete_flow(client, db, raw_dir, pdf_dir):
    content = (pdf_dir / "NW-003_report.pdf").read_bytes()
    files = {"file": ("NW-003_report.pdf", content, "application/pdf")}
    form = {"is_synthetic": "true", "data_source": "synthetic:seed_v1"}

    response = client.post("/documents/upload", files=files, data=form)
    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "extracted"
    assert "stored_filename" not in body

    assert len(client.get("/documents").json()) == 1
    chunks = client.get(f"/documents/{body['id']}/chunks").json()
    assert len(chunks) == body["chunk_count"] > 0

    assert client.post("/documents/upload", files=files, data=form).status_code == 409
    assert client.delete(f"/documents/{body['id']}").status_code == 204
    assert list(raw_dir.iterdir()) == []                      # stored file removed too
    assert client.get(f"/documents/{body['id']}").status_code == 404


def test_api_rejects_invalid_file(client, raw_dir):
    files = {"file": ("x.pdf", b"nope", "application/pdf")}
    response = client.post("/documents/upload", files=files, data={"is_synthetic": "true", "data_source": "t"})
    assert response.status_code == 400