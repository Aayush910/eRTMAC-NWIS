"""Read text out of PDF files with PyMuPDF, page by page.

Ruled tables are found with pdfplumber and returned as separate "table" units,
and their text is removed from the page's normal text so it is not duplicated.
"""
import logging

import pymupdf

from app.core.exceptions import IngestionError
from app.ingestion.document_content import MIN_TEXT_CHARS, PageContent
from app.ingestion.table_extractor import extract_pdf_tables
from app.ingestion.table_text import table_to_page
from app.utils.text_utils import clean_text

logger = logging.getLogger(__name__)

MARGIN_FRACTION = 0.07  # top/bottom 7% of the page counts as header/footer
TABLE_PADDING = 2.0     # points of tolerance around a table's border


def _inside_any_table(x0, y0, x1, y1, tables) -> bool:
    """True when the centre of a text block lies inside a detected table."""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return any(
        t.bbox[0] - TABLE_PADDING <= cx <= t.bbox[2] + TABLE_PADDING
        and t.bbox[1] - TABLE_PADDING <= cy <= t.bbox[3] + TABLE_PADDING
        for t in tables
    )


def load_pdf(path, extract_tables: bool = True) -> list[PageContent]:
    """Returns one PageContent per page, each followed by its table units (if any)."""
    units: list[PageContent] = []
    with pymupdf.open(str(path)) as doc:
        if doc.needs_pass:
            raise IngestionError("The PDF is password protected.")

        tables_by_page = {}
        if extract_tables:
            try:
                tables_by_page = extract_pdf_tables(path)
            except Exception:  # table detection must never block text extraction
                logger.warning("Table extraction failed; continuing with text only", exc_info=True)

        for index, page in enumerate(doc, start=1):
            height = page.rect.height
            tables = tables_by_page.get(index, [])
            content = PageContent(page_number=index)
            body_chars = 0
            # Each block: (x0, y0, x1, y1, text, block_no, block_type); type 0 = text, 1 = image
            for x0, y0, x1, y1, text, _block_no, block_type in page.get_text("blocks", sort=True):
                if block_type != 0:
                    continue
                cleaned = clean_text(text)
                if not cleaned:
                    continue
                if y1 <= height * MARGIN_FRACTION or y0 >= height * (1 - MARGIN_FRACTION):
                    content.margin_blocks.append(cleaned)
                    continue
                body_chars += len(cleaned)  # counted BEFORE table text is removed
                if tables and _inside_any_table(x0, y0, x1, y1, tables):
                    continue
                content.blocks.append(cleaned)
            content.looks_scanned = body_chars < MIN_TEXT_CHARS
            units.append(content)

            for number, table in enumerate(tables, start=1):
                unit = table_to_page(table.header, table.rows, label=f"Table {number}", first_row_number=2)
                unit.page_number = index
                unit.margin_blocks = list(content.margin_blocks)  # so the page header's well code is inherited
                units.append(unit)
    return units