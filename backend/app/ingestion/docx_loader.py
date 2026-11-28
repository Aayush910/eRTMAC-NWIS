"""Read Word (.docx) files: paragraphs become text, tables become one chunk per row."""
from docx import Document as WordDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.core.exceptions import IngestionError
from app.ingestion.document_content import PageContent
from app.ingestion.table_text import table_to_page
from app.utils.text_utils import clean_text


def _iter_body(doc):
    """Yield paragraphs and tables in the order they appear in the document."""
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc)


def load_docx(path) -> list[PageContent]:
    try:
        doc = WordDocument(str(path))
    except Exception as exc:
        raise IngestionError("The Word file could not be read.") from exc

    # Header / footer text (often holds the well name) is kept for well-code detection only.
    margin: list[str] = []
    for section in doc.sections:
        for part in (section.header, section.footer):
            margin.extend(t for p in part.paragraphs if (t := clean_text(p.text)))
    margin = list(dict.fromkeys(margin))

    pages: list[PageContent] = []
    prose = PageContent(page_number=None)
    table_number = 0
    for item in _iter_body(doc):
        if isinstance(item, Paragraph):
            text = clean_text(item.text)
            if text:
                prose.blocks.append(text)
            continue
        table_number += 1
        if prose.blocks:  # close the text collected so far, keep document order
            pages.append(prose)
            prose = PageContent(page_number=None)
        rows = [[cell.text for cell in row.cells] for row in item.rows]
        rows = [row for row in rows if any(cell.strip() for cell in row)]
        if len(rows) >= 2:  # first row = header, so we need at least one data row
            pages.append(table_to_page(rows[0], rows[1:], label=f"Table {table_number}"))
    if prose.blocks:
        pages.append(prose)

    if pages:
        pages[0].margin_blocks = margin
    return pages