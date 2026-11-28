"""Create synthetic PDFs that exercise OCR and table extraction. All content is fictional.

- scanned copies: the first N synthetic reports rebuilt as image-only PDFs (no text layer)
- table reports: a "formation tops" PDF with a real ruled table for the first N wells

Usage (from the backend folder):
    python -m app.database.synthetic_pdf_variants
"""
import argparse
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database.connection import SessionLocal
from app.database.models import Well
from app.database.synthetic_reports import _fmt, _page_decorator


def make_scanned_copy(source: Path, target: Path, dpi: int = 200) -> None:
    """Turn every page of a text PDF into a picture, like a scanner would."""
    with pymupdf.open(str(source)) as original, pymupdf.open() as scanned:
        for page in original:
            pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
            new_page = scanned.new_page(width=page.rect.width, height=page.rect.height)
            new_page.insert_image(new_page.rect, pixmap=pixmap)
        scanned.save(str(target))


def generate_scanned_copies(pdf_dir: Path, output_dir: Path, count: int = 3) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for source in sorted(Path(pdf_dir).glob("*.pdf"))[:count]:
        target = output_dir / f"{source.stem}_scanned.pdf"
        make_scanned_copy(source, target)
        paths.append(target)
    return paths


def make_table_report(well: Well, target: Path) -> None:
    styles = getSampleStyleSheet()
    lithology = {rec.formation_id: rec.lithology_type for rec in well.lithology_records}
    rows = [["Formation", "Lithology", "Top Depth (m MD)", "Base Depth (m MD)"]]
    for formation in well.formations:
        rows.append([formation.name, lithology.get(formation.id, ""),
                     _fmt(formation.top_depth), _fmt(formation.base_depth)])
    table = Table(rows, colWidths=[140, 90, 110, 110])
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),   # visible ruling lines: needed for detection
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
    ]))
    story = [
        Paragraph(escape(f"Formation Tops: {well.well_code}"), styles["Title"]),
        Paragraph("SYNTHETIC DEMO DOCUMENT. All data in this report is fictional.", styles["BodyText"]),
        Spacer(1, 16),
        table,
    ]
    decorate = _page_decorator(well.well_code)
    SimpleDocTemplate(str(target), pagesize=A4, title=f"Formation tops {well.well_code}").build(
        story, onFirstPage=decorate, onLaterPages=decorate)


def generate_table_reports(db: Session, output_dir: Path, count: int = 3) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    wells = db.scalars(
        select(Well).where(Well.is_synthetic.is_(True)).order_by(Well.well_code).limit(count)
        .options(selectinload(Well.formations), selectinload(Well.lithology_records))
    ).all()
    paths = []
    for well in wells:
        target = output_dir / f"{well.well_code}_formation_table.pdf"
        make_table_report(well, target)
        paths.append(target)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scanned and table-based synthetic PDFs.")
    parser.add_argument("--pdf-dir", default="data/synthetic/pdfs")
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()

    scanned = generate_scanned_copies(Path(args.pdf_dir), Path("data/synthetic/scanned"), args.count)
    with SessionLocal() as db:
        tables = generate_table_reports(db, Path("data/synthetic/tables"), args.count)
    print(f"Wrote {len(scanned)} scanned PDFs to data/synthetic/scanned")
    print(f"Wrote {len(tables)} table PDFs to data/synthetic/tables")


if __name__ == "__main__":
    main()