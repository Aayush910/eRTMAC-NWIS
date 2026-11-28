import io

import pymupdf
import pytest
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy import select

from app.config import settings
from app.database.models import Well
from app.database.seed import seed_synthetic_data
from app.database.synthetic_pdf_variants import generate_table_reports, make_scanned_copy
from app.ingestion.ocr import is_ocr_available
from app.ingestion.file_validator import validate_upload
from app.ingestion.pipeline import ingest_document

needs_tesseract = pytest.mark.skipif(
    not is_ocr_available(), reason="Tesseract is not installed or not configured")


@pytest.fixture()
def raw_dir(tmp_path, monkeypatch):
    path = tmp_path / "raw"
    monkeypatch.setattr(settings, "raw_dir", str(path))
    return path


def ingest(db, filename, content):
    return ingest_document(db, filename=filename, content=content, is_synthetic=True, data_source="test")


def text_page_pixmap(lines):
    """Draw lines of text on a page and render it as a picture."""
    source = pymupdf.open()
    page = source.new_page()
    for i, line in enumerate(lines):
        page.insert_text((72, 100 + 24 * i), line, fontsize=14)
    return page.get_pixmap(dpi=200)


def make_scanned_pdf(lines) -> bytes:
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_image(page.rect, pixmap=text_page_pixmap(lines))  # picture only: no text layer
    return pdf.tobytes()


def make_mixed_pdf() -> bytes:
    pdf = pymupdf.open()
    first = pdf.new_page()
    first.insert_text((72, 100), "Daily drilling summary for NW-008. Operations were normal today.", fontsize=11)
    second = pdf.new_page()
    second.insert_image(second.rect, pixmap=text_page_pixmap(
        ["A kick was detected at 900 m MD in the Harbor Sandstone.", "The well was shut in and the influx circulated out."]))
    return pdf.tobytes()


def make_table_pdf() -> bytes:
    buffer = io.BytesIO()
    styles = getSampleStyleSheet()
    table = Table(
        [["Formation", "Top Depth (m MD)", "Base Depth (m MD)"],
         ["Kestrel Sandstone", "0", "366"],
         ["Marlow Shale", "366", "668"]],
        colWidths=[160, 130, 130])
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))

    def header(canvas, doc):
        canvas.setFont("Helvetica", 9)
        canvas.drawString(72, A4[1] - 40, "NW-004 | Synthetic Demo Well Report | FICTIONAL DATA")

    SimpleDocTemplate(buffer, pagesize=A4).build(
        [Paragraph("Formation tops are listed in the table below.", styles["BodyText"]), Spacer(1, 12), table],
        onFirstPage=header)
    return buffer.getvalue()


# ---------- tables ----------
def test_pdf_table_rows_become_chunks_without_duplicates(db, raw_dir):
    doc = ingest(db, "tables.pdf", make_table_pdf())
    assert doc.status == "extracted", doc.error_message
    assert doc.page_count == 1
    assert doc.extracted_metadata["tables_extracted"] == 1

    rows = [c for c in doc.chunks if c.source_type == "table"]
    prose = [c for c in doc.chunks if c.source_type == "text"]
    assert len(rows) == 2
    first = rows[0]
    assert (first.page_number, first.section_label, first.well_code) == (1, "Table 1", "NW-004")
    assert first.formation_name == "Kestrel Sandstone"
    assert (first.depth_start, first.depth_end, first.depth_reference) == (0, 366, "MD")
    assert all("Kestrel Sandstone" not in c.content for c in prose)  # table text was removed from prose


def test_generated_table_reports_match_database(db, raw_dir, tmp_path):
    seed_synthetic_data(db)
    paths = generate_table_reports(db, tmp_path / "tables", count=2)
    assert len(paths) == 2
    for path in paths:
        well = db.scalars(select(Well).where(Well.well_code == path.name.split("_")[0])).one()
        doc = ingest(db, path.name, path.read_bytes())
        assert doc.status == "extracted", doc.error_message
        rows = [c for c in doc.chunks if c.source_type == "table"]
        assert len(rows) == len(well.formations)
        for chunk, formation in zip(rows, well.formations):
            assert chunk.formation_name == formation.name
            assert (chunk.depth_start, chunk.depth_end) == (formation.top_depth, formation.base_depth)
            assert chunk.well_id == well.id


def test_generated_scanned_pdf_fits_upload_limit(tmp_path):
    source = tmp_path / "source.pdf"
    target = tmp_path / "scan.pdf"
    with pymupdf.open() as pdf:
        for page_number in range(3):
            page = pdf.new_page()
            for line_number in range(40):
                page.insert_text(
                    (50, 50 + line_number * 15),
                    f"Synthetic report line {page_number}-{line_number}: drilling operations stable.",
                    fontsize=9,
                )
        pdf.save(source)

    make_scanned_copy(source, target)

    assert target.stat().st_size <= settings.upload_max_bytes
    validate_upload(target.name, target.read_bytes())


# ---------- OCR: behaviour without Tesseract (always runs) ----------
def test_scanned_pdf_fails_clearly_when_ocr_is_disabled(db, raw_dir, monkeypatch):
    monkeypatch.setattr(settings, "ocr_enabled", False)
    doc = ingest(db, "scan.pdf", make_scanned_pdf(["Lost circulation occurred at 1500 m MD."]))
    assert doc.status == "failed"
    assert "OCR is disabled" in doc.error_message


def test_scanned_pdf_fails_clearly_when_tesseract_is_missing(db, raw_dir, monkeypatch):
    monkeypatch.setattr("app.ingestion.ocr.is_ocr_available", lambda: False)
    doc = ingest(db, "scan.pdf", make_scanned_pdf(["Lost circulation occurred at 1500 m MD."]))
    assert doc.status == "failed"
    assert "not installed" in doc.error_message
    assert str(raw_dir) not in doc.error_message


# ---------- OCR: needs Tesseract ----------
@needs_tesseract
def test_scanned_pdf_is_read_with_ocr(db, raw_dir):
    data = make_scanned_pdf(["Well NW-007 drilling report",
                             "Lost circulation occurred at 1500 m MD in the Kestrel Sandstone."])
    doc = ingest(db, "scan.pdf", data)
    assert doc.status == "extracted", doc.error_message
    assert doc.extracted_metadata["ocr_pages"] == [1]
    assert 0 < doc.extracted_metadata["ocr_confidence"]["1"] <= 100
    assert all(c.source_type == "ocr" and c.page_number == 1 for c in doc.chunks)
    assert any(c.incident_type == "Lost Circulation" for c in doc.chunks)


@needs_tesseract
def test_mixed_pdf_only_ocrs_the_scanned_page(db, raw_dir):
    doc = ingest(db, "mixed.pdf", make_mixed_pdf())
    assert doc.status == "extracted", doc.error_message
    assert doc.extracted_metadata["ocr_pages"] == [2]
    assert doc.extracted_metadata["pages_without_text"] == []
    assert {c.source_type for c in doc.chunks} == {"text", "ocr"}
    assert any(c.source_type == "ocr" and c.incident_type == "Kick" for c in doc.chunks)