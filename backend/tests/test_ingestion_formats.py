import io
import zipfile

import pytest
from docx import Document as WordDocument
from openpyxl import Workbook
from sqlalchemy import func, select

from app.config import settings
from app.core.exceptions import FileValidationError
from app.database.models import Formation, Incident, Well
from app.database.seed import seed_synthetic_data
from app.database.synthetic_files import generate_office_files
from app.ingestion.file_validator import validate_upload
from app.ingestion.pipeline import ingest_document


@pytest.fixture()
def raw_dir(tmp_path, monkeypatch):
    path = tmp_path / "raw"
    monkeypatch.setattr(settings, "raw_dir", str(path))
    return path


def ingest(db, filename, content):
    return ingest_document(db, filename=filename, content=content, is_synthetic=True, data_source="test")


# ---------- validator ----------
def test_rejects_docx_that_is_not_word():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("hello.txt", "x")
    with pytest.raises(FileValidationError):
        validate_upload("a.docx", buffer.getvalue())


def test_rejects_fake_xlsx():
    with pytest.raises(FileValidationError):
        validate_upload("a.xlsx", b"not a zip file")


def test_rejects_binary_data_named_txt():
    with pytest.raises(FileValidationError):
        validate_upload("a.txt", b"abc\x00def")


def test_rejects_old_doc_format():
    with pytest.raises(FileValidationError):
        validate_upload("a.doc", b"x")


def test_accepts_csv():
    assert validate_upload("a.csv", b"a,b\n1,2\n").extension == ".csv"


# ---------- TXT ----------
def test_txt_ingestion(db, raw_dir):
    text = ("Daily note for NW-003.\n\n"
            "Kick detected at 1,200 ft TVD in the Harbor Sandstone. Well was shut in.\n")
    doc = ingest(db, "note.txt", text.encode())
    assert doc.status == "extracted", doc.error_message
    assert doc.page_count is None
    chunk = doc.chunks[0]
    assert chunk.page_number is None
    assert chunk.well_code == "NW-003"
    assert chunk.incident_type == "Kick"
    assert chunk.formation_name == "Harbor Sandstone"
    assert chunk.depth_start == pytest.approx(365.76)  # feet converted to metres
    assert chunk.depth_reference == "TVD"


# ---------- CSV ----------
CSV_DATA = (
    "Well Code,Formation,Incident Type,Depth From (m MD),Depth To (m MD),Description\n"
    "NW-001,Kestrel Sandstone,Lost Circulation,1500,1800,Partial losses were observed.\n"
    "NW-002,Marlow Shale,Stuck Pipe,900,,Pipe stuck during tripping.\n"
).encode()


def test_csv_rows_become_separate_tagged_chunks(db, raw_dir):
    doc = ingest(db, "log.csv", CSV_DATA)
    assert doc.status == "extracted", doc.error_message
    assert doc.chunk_count == 2
    first, second = doc.chunks
    assert first.source_type == "table" and first.page_number is None
    assert (first.well_code, first.formation_name) == ("NW-001", "Kestrel Sandstone")
    assert (first.depth_start, first.depth_end, first.depth_reference) == (1500, 1800, "MD")
    assert first.incident_type == "Lost Circulation"
    assert (second.well_code, second.depth_start, second.incident_type) == ("NW-002", 900, "Stuck Pipe")


def test_csv_semicolon_delimiter(db, raw_dir):
    doc = ingest(db, "semi.csv", b"Well;Depth (m)\nNW-009;500\n")
    assert doc.status == "extracted", doc.error_message
    chunk = doc.chunks[0]
    assert (chunk.well_code, chunk.depth_start) == ("NW-009", 500)
    assert chunk.depth_reference is None  # the header did not say MD or TVD


def test_depth_without_unit_in_header_is_not_guessed(db, raw_dir):
    doc = ingest(db, "nounit.csv", b"Well Code,Depth\nNW-001,1500\n")
    assert doc.status == "extracted", doc.error_message
    assert doc.chunks[0].depth_start is None


# ---------- DOCX ----------
def make_docx() -> bytes:
    doc = WordDocument()
    doc.add_heading("Completion Notes NW-005", level=1)
    doc.add_paragraph("Lost circulation occurred at 700 m MD in the Ridgeback Limestone, with pit volume dropping.")
    table = doc.add_table(rows=2, cols=3)
    for cell, text in zip(table.rows[0].cells, ["Formation", "Top (m MD)", "Base (m MD)"]):
        cell.text = text
    for cell, text in zip(table.rows[1].cells, ["Marlow Shale", "366", "668"]):
        cell.text = text
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def test_docx_text_and_table(db, raw_dir):
    doc = ingest(db, "notes.docx", make_docx())
    assert doc.status == "extracted", doc.error_message
    assert doc.chunk_count == 2
    prose, table_row = doc.chunks
    assert prose.well_code == "NW-005"
    assert prose.incident_type == "Lost Circulation"
    assert prose.formation_name == "Ridgeback Limestone"
    assert (prose.depth_start, prose.depth_reference, prose.page_number) == (700, "MD", None)
    assert table_row.source_type == "table" and table_row.section_label == "Table 1"
    assert table_row.well_code == "NW-005"  # inherited: the document names exactly one well
    assert (table_row.depth_start, table_row.depth_end) == (366, 668)


# ---------- XLSX ----------
def make_xlsx() -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Formations"
    sheet.append(["Well Code", "Formation", "Top Depth (m MD)", "Base Depth (m MD)"])
    sheet.append(["NW-001", "Kestrel Sandstone", 0, 366])
    sheet.append(["NW-001", "Marlow Shale", 366, 668])
    notes = workbook.create_sheet("Notes")
    notes.append(["Well Code", "Remark"])
    notes.append(["NW-002", "A kick was detected at 900 m MD."])
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def test_xlsx_sheets_become_labeled_chunks(db, raw_dir):
    doc = ingest(db, "book.xlsx", make_xlsx())
    assert doc.status == "extracted", doc.error_message
    assert doc.chunk_count == 3
    assert [c.section_label for c in doc.chunks] == ["Sheet: Formations", "Sheet: Formations", "Sheet: Notes"]
    first, _, remark = doc.chunks
    assert (first.well_code, first.formation_name, first.depth_start, first.depth_end) == ("NW-001", "Kestrel Sandstone", 0, 366)
    assert (remark.well_code, remark.incident_type, remark.depth_start) == ("NW-002", "Kick", 900)


def test_corrupt_xlsx_fails_cleanly(db, raw_dir):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("xl/workbook.xml", "garbage")
    doc = ingest(db, "broken.xlsx", buffer.getvalue())
    assert doc.status == "failed"
    assert str(raw_dir) not in (doc.error_message or "")


# ---------- generated files ----------
def test_all_generated_files_ingest(db, raw_dir, tmp_path):
    seed_synthetic_data(db)
    paths = generate_office_files(db, tmp_path / "office")
    assert {p.suffix for p in paths} == {".csv", ".xlsx", ".docx", ".txt"}

    docs = {p.name: ingest(db, p.name, p.read_bytes()) for p in paths}
    for name, doc in docs.items():
        assert doc.status == "extracted", f"{name}: {doc.error_message}"

    incidents = db.scalar(select(func.count()).select_from(Incident))
    assert docs["synthetic_incident_log.csv"].chunk_count == incidents

    formations = db.scalar(select(func.count()).select_from(Formation))
    wells = db.scalar(select(func.count()).select_from(Well))
    assert docs["synthetic_formation_tops.xlsx"].chunk_count == formations + wells