"""Read text out of PDF files with PyMuPDF, page by page."""
from dataclasses import dataclass, field

import pymupdf

from app.core.exceptions import IngestionError
from app.utils.text_utils import clean_text

MARGIN_FRACTION = 0.07  # top/bottom 7% of the page counts as header/footer
MIN_TEXT_CHARS = 20     # a page with less body text is treated as having none (maybe scanned)


@dataclass
class PageContent:
    page_number: int  # starts at 1, as printed in the PDF viewer
    blocks: list[str] = field(default_factory=list)         # body text, one string per block
    margin_blocks: list[str] = field(default_factory=list)  # header / footer text

    @property
    def full_text(self) -> str:
        return "\n".join(self.margin_blocks + self.blocks)

    @property
    def has_text(self) -> bool:
        return len("".join(self.blocks).strip()) >= MIN_TEXT_CHARS


def load_pdf(path) -> list[PageContent]:
    pages: list[PageContent] = []
    with pymupdf.open(str(path)) as doc:
        if doc.needs_pass:
            raise IngestionError("The PDF is password protected.")
        for index, page in enumerate(doc, start=1):
            height = page.rect.height
            content = PageContent(page_number=index)
            # Each block: (x0, y0, x1, y1, text, block_no, block_type); type 0 = text, 1 = image
            for x0, y0, x1, y1, text, _block_no, block_type in page.get_text("blocks", sort=True):
                if block_type != 0:
                    continue
                cleaned = clean_text(text)
                if not cleaned:
                    continue
                in_margin = y1 <= height * MARGIN_FRACTION or y0 >= height * (1 - MARGIN_FRACTION)
                (content.margin_blocks if in_margin else content.blocks).append(cleaned)
            pages.append(content)
    return pages