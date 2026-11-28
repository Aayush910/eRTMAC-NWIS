"""Generate synthetic PDF well reports from the synthetic wells in the database.

Every PDF is built from database records, so we know the correct answer for each
page. That "ground truth" is saved to JSON and used later to evaluate retrieval.

Usage (from the backend folder):
    python -m app.database.synthetic_reports
"""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database.connection import SessionLocal
from app.database.models import Well

# Fixed layout: page 1 summary, page 2 geology, page 3 incidents.
PAGES = {"summary": 1, "formations": 2, "incidents": 3}


def _fmt(value) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.1f}"


def _page_decorator(well_code: str):
    """Header with the well code, footer with the page number (real reports have both)."""
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 9)
        canvas.drawString(72, A4[1] - 40, f"{well_code} | Synthetic Demo Well Report | FICTIONAL DATA")
        canvas.drawString(72, 30, f"Page {doc.page}")
        canvas.restoreState()
    return draw


def _lines(items: list[str]) -> str:
    """Join lines inside ONE paragraph, so PDF extraction sees one block."""
    return "<br/>".join(escape(item) for item in items)


def build_report(well: Well, output_path: Path) -> dict:
    styles = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10, leading=14, spaceAfter=16)
    story = []

    # Page 1: summary
    story.append(Paragraph(escape(f"Well Report: {well.well_code}"), styles["Title"]))
    story.append(Paragraph(
        "SYNTHETIC DEMO DOCUMENT. All data in this report is fictional and was generated for software testing.", body))
    story.append(Paragraph("General Information", styles["Heading2"]))
    story.append(Paragraph(_lines([
        f"Well code: {well.well_code}",
        f"Well name: {well.name}",
        f"Field: {well.field_name}",
        f"Latitude: {well.latitude}",
        f"Longitude: {well.longitude}",
        f"Coordinate system: {well.coordinate_crs}",
        f"Status: {well.status}",
        f"Spud date: {well.spud_date}",
        f"Total depth: {_fmt(well.total_depth)} {well.depth_unit} {well.depth_reference}",
    ]), body))
    story.append(PageBreak())

    # Page 2: formations and lithology
    story.append(Paragraph("Formations and Lithology", styles["Heading2"]))
    lithology_by_formation = {rec.formation_id: rec for rec in well.lithology_records}
    for formation in well.formations:
        lith = lithology_by_formation.get(formation.id)
        story.append(Paragraph(_lines([
            f"Formation: {formation.name}",
            f"Lithology: {lith.lithology_type if lith else 'not recorded'}",
            f"Interval: {_fmt(formation.top_depth)} - {_fmt(formation.base_depth)} "
            f"{formation.depth_unit} {formation.depth_reference}",
            f"Description: {lith.description if lith and lith.description else 'not recorded'}",
        ]), body))
    story.append(PageBreak())

    # Page 3: incidents
    story.append(Paragraph("Drilling Incidents", styles["Heading2"]))
    incident_truth = []
    if not well.incidents:
        story.append(Paragraph("No drilling incidents are recorded for this well.", body))
    for number, incident in enumerate(well.incidents, start=1):
        if incident.depth_start is None:
            depth_text = "not recorded"
        elif incident.depth_end is not None:
            depth_text = (f"{_fmt(incident.depth_start)} - {_fmt(incident.depth_end)} "
                          f"{incident.depth_unit} {incident.depth_reference}")
        else:
            depth_text = f"{_fmt(incident.depth_start)} {incident.depth_unit} {incident.depth_reference}"
        formation_name = incident.formation.name if incident.formation else "not recorded"
        story.append(Paragraph(_lines([
            f"Incident {number}: {incident.incident_type}",
            f"Depth: {depth_text}",
            f"Formation: {formation_name}",
            f"Date: {incident.incident_date or 'not recorded'}",
            f"Severity: {incident.severity or 'not recorded'}",
            incident.description,
        ]), body))
        incident_truth.append({
            "incident_id": incident.id,
            "incident_type": incident.incident_type,
            "formation": incident.formation.name if incident.formation else None,
            "depth_start": incident.depth_start,
            "depth_end": incident.depth_end,
            "page": PAGES["incidents"],
        })

    decorate = _page_decorator(well.well_code)
    SimpleDocTemplate(
        str(output_path), pagesize=A4,
        leftMargin=72, rightMargin=72, topMargin=72, bottomMargin=72,
        title=f"Synthetic well report {well.well_code}", author="eRTMAC-NWIS synthetic generator",
    ).build(story, onFirstPage=decorate, onLaterPages=decorate)

    return {
        "filename": output_path.name,
        "well_code": well.well_code,
        "is_synthetic": True,
        "pages": PAGES,
        "total_depth": well.total_depth,
        "formations": [
            {"name": f.name, "top_depth": f.top_depth, "base_depth": f.base_depth} for f in well.formations
        ],
        "incidents": incident_truth,
    }


def generate_reports(db: Session, output_dir: Path) -> list[dict]:
    """Write one PDF per synthetic well. Returns the ground-truth records."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    wells = db.scalars(
        select(Well)
        .where(Well.is_synthetic.is_(True))
        .order_by(Well.well_code)
        .options(selectinload(Well.formations), selectinload(Well.lithology_records), selectinload(Well.incidents))
    ).all()
    return [build_report(well, output_dir / f"{well.well_code}_report.pdf") for well in wells]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic PDF well reports.")
    parser.add_argument("--output", default="data/synthetic/pdfs", help="folder for the PDFs")
    args = parser.parse_args()

    with SessionLocal() as db:
        manifest = generate_reports(db, Path(args.output))

    truth_path = Path(args.output).parent / "ground_truth.json"
    truth_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(manifest)} PDFs to {args.output}")
    print(f"Ground truth saved to {truth_path}")


if __name__ == "__main__":
    main()