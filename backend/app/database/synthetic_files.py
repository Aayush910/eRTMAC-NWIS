"""Generate synthetic CSV, XLSX, DOCX and TXT files from the synthetic wells in the database.

All content is fictional. Usage (from the backend folder):
    python -m app.database.synthetic_files
"""
import argparse
import csv
from pathlib import Path

from docx import Document as WordDocument
from openpyxl import Workbook
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database.connection import SessionLocal
from app.database.models import Well


def _num(value):
    """2022.0 -> 2022 ; None -> "" (so empty cells stay empty)."""
    if value is None:
        return ""
    return int(value) if float(value).is_integer() else value


def _load_wells(db: Session) -> list[Well]:
    return list(db.scalars(
        select(Well).where(Well.is_synthetic.is_(True)).order_by(Well.well_code)
        .options(selectinload(Well.formations), selectinload(Well.lithology_records), selectinload(Well.incidents))
    ).all())


def _write_incident_csv(wells: list[Well], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Well Code", "Formation", "Incident Type", "Depth From (m MD)",
                         "Depth To (m MD)", "Date", "Severity", "Description"])
        for well in wells:
            for incident in well.incidents:
                writer.writerow([
                    well.well_code, incident.formation.name if incident.formation else "",
                    incident.incident_type, _num(incident.depth_start), _num(incident.depth_end),
                    incident.incident_date or "", incident.severity or "", incident.description,
                ])


def _write_workbook(wells: list[Well], path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Wells"
    sheet.append(["Well Code", "Well Name", "Latitude", "Longitude", "Total Depth (m MD)", "Status"])
    for well in wells:
        sheet.append([well.well_code, well.name, well.latitude, well.longitude,
                      _num(well.total_depth), well.status or ""])

    sheet = workbook.create_sheet("Formations")
    sheet.append(["Well Code", "Formation", "Lithology", "Top Depth (m MD)", "Base Depth (m MD)", "Description"])
    for well in wells:
        lithology = {rec.formation_id: rec for rec in well.lithology_records}
        for formation in well.formations:
            rec = lithology.get(formation.id)
            sheet.append([well.well_code, formation.name, rec.lithology_type if rec else "",
                          _num(formation.top_depth), _num(formation.base_depth),
                          rec.description if rec and rec.description else ""])
    workbook.save(str(path))


def _write_docx(well: Well, path: Path) -> None:
    doc = WordDocument()
    doc.add_heading(f"Completion Notes: {well.well_code}", level=1)
    doc.add_paragraph("SYNTHETIC DEMO DOCUMENT. All data in this document is fictional "
                      "and was generated for software testing.")
    doc.add_paragraph(f"{well.name} reached a total depth of {_num(well.total_depth)} m MD "
                      f"and has the status {well.status}.")
    doc.add_heading("Formation tops", level=2)
    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    header = table.rows[0].cells
    header[0].text, header[1].text, header[2].text = "Formation", "Top (m MD)", "Base (m MD)"
    for formation in well.formations:
        cells = table.add_row().cells
        cells[0].text = formation.name
        cells[1].text = str(_num(formation.top_depth))
        cells[2].text = str(_num(formation.base_depth))
    doc.add_heading("Incidents", level=2)
    if not well.incidents:
        doc.add_paragraph("No drilling incidents are recorded for this well.")
    for incident in well.incidents:
        doc.add_paragraph(incident.description)
    doc.save(str(path))


def _write_notes(well: Well, path: Path) -> None:
    parts = [f"Daily drilling note for {well.well_code} (synthetic, fictional data)."]
    parts += [incident.description for incident in well.incidents]
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def generate_office_files(db: Session, output_dir) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    wells = _load_wells(db)
    paths: list[Path] = []

    path = output_dir / "synthetic_incident_log.csv"
    _write_incident_csv(wells, path)
    paths.append(path)

    path = output_dir / "synthetic_formation_tops.xlsx"
    _write_workbook(wells, path)
    paths.append(path)

    for well in wells:
        path = output_dir / f"{well.well_code}_completion_notes.docx"
        _write_docx(well, path)
        paths.append(path)
        if well.incidents:
            path = output_dir / f"{well.well_code}_field_notes.txt"
            _write_notes(well, path)
            paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic CSV/XLSX/DOCX/TXT files.")
    parser.add_argument("--output", default="data/synthetic/office")
    args = parser.parse_args()
    with SessionLocal() as db:
        paths = generate_office_files(db, Path(args.output))
    print(f"Wrote {len(paths)} files to {args.output}")


if __name__ == "__main__":
    main()