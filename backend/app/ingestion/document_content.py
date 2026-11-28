"""Shared containers that every loader (PDF, DOCX, CSV...) returns."""
from dataclasses import dataclass, field
from typing import Optional

MIN_TEXT_CHARS = 20  # less body text than this counts as "no text" (maybe a scanned page)


@dataclass
class PageContent:
    """One content unit: a PDF page, a spreadsheet sheet, a table, or a whole document."""
    page_number: Optional[int]                               # None when the format has no real pages
    blocks: list[str] = field(default_factory=list)          # body text, one string per block
    margin_blocks: list[str] = field(default_factory=list)   # header / footer text
    label: Optional[str] = None                              # "Sheet: Formations", "Table 1"
    merge_blocks: bool = True                                # False: every block becomes its own chunk
    source_type: str = "text"                                # "text", "table" or "ocr"
    looks_scanned: bool = False                              # PDF page with (almost) no text layer
    ocr_confidence: Optional[float] = None                   # mean OCR confidence, 0-100

    @property
    def full_text(self) -> str:
        return "\n".join(self.margin_blocks + self.blocks)

    @property
    def has_text(self) -> bool:
        return len("".join(self.blocks).strip()) >= MIN_TEXT_CHARS


@dataclass
class LoadedDocument:
    pages: list[PageContent]
    method: str                          # recorded in extracted_metadata
    page_count: Optional[int] = None     # only PDFs have real pages
    inherit_scope: str = "unit"          # "unit": a chunk may inherit its unit's single well code
                                         # "document": it may inherit the whole document's single code
    extra_metadata: dict = field(default_factory=dict)  # merged into Document.extracted_metadata