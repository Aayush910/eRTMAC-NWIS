"""Find ruled tables in PDF pages with pdfplumber.

Only tables with visible ruling lines are detected. Borderless tables stay as plain text.
"""
from dataclasses import dataclass

import pdfplumber


@dataclass
class PdfTable:
    bbox: tuple          # (x0, top, x1, bottom) in PDF points, origin at the top-left
    header: list         # first row
    rows: list[list]     # remaining rows


def extract_pdf_tables(path) -> dict[int, list[PdfTable]]:
    """Returns {page_number: [tables]} for pages that contain at least one usable table."""
    found: dict[int, list[PdfTable]] = {}
    with pdfplumber.open(str(path)) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            tables = []
            for table in page.find_tables():
                rows = [[(cell or "") for cell in row] for row in table.extract()]
                rows = [row for row in rows if any(cell.strip() for cell in row)]
                if len(rows) >= 2 and len(rows[0]) >= 2:  # header + data, at least two columns
                    tables.append(PdfTable(bbox=tuple(table.bbox), header=rows[0], rows=rows[1:]))
            if tables:
                found[number] = tables
    return found