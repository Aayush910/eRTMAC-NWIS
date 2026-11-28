"""Turn table rows (CSV, Excel sheets, Word tables) into one self-describing text line per row.

The column header supplies the unit:  "Depth From (m MD)"  +  1500  ->  "Depth From: 1500 m MD"
A column without a unit in its header never gets one (we never guess units).
"""
import re
from dataclasses import dataclass
from typing import Any, Optional

from app.ingestion.document_content import PageContent

# Unit spellings -> the spelling our metadata extractor understands.
_UNIT_CANON = {"m": "m", "metre": "m", "metres": "m", "meter": "m", "meters": "m",
               "ft": "ft", "foot": "ft", "feet": "ft"}
_PAREN_RE = re.compile(r"^(?P<name>.*?)\s*\((?P<inner>[^()]*)\)\s*$")
_REF_RE = re.compile(r"\b(MD|TVD)\b")
_NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


@dataclass(frozen=True)
class Column:
    name: str
    unit: Optional[str]       # "m" or "ft", or None
    reference: Optional[str]  # "MD", "TVD", or None


def parse_header(header: str) -> Column:
    header = " ".join(header.split())
    name, unit, reference = header, None, None
    match = _PAREN_RE.match(header)
    if match:
        tokens = match.group("inner").replace(",", " ").split()
        units = [_UNIT_CANON[t.lower()] for t in tokens if t.lower() in _UNIT_CANON]
        refs = [t.upper() for t in tokens if t.upper() in ("MD", "TVD")]
        if units:
            unit = units[0]
            name = match.group("name") or header
            reference = refs[0] if refs else None
    if unit and reference is None:  # "TVD (m)": the reference is part of the name
        found = _REF_RE.search(name)
        reference = found.group(1) if found else None
    return Column(name, unit, reference)


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN
        return ""
    text = " ".join(str(value).split())
    if text.endswith(" 00:00:00"):  # Excel dates arrive with a midnight timestamp
        text = text[: -len(" 00:00:00")]
    return text


def format_cell(column: Column, value: Any) -> Optional[str]:
    text = _to_text(value)
    if not text:
        return None
    if column.unit and _NUMBER_RE.match(text.replace(",", "")):
        reference = f" {column.reference}" if column.reference else ""
        return f"{column.name}: {text} {column.unit}{reference}"
    return f"{column.name}: {text}"


def table_to_page(header: list, rows: list[list], *, label: Optional[str], first_row_number: int = 2) -> PageContent:
    """header = column names; rows = data rows. Row numbers match what the user sees in Excel."""
    width = max([len(header)] + [len(row) for row in rows])
    names = [_to_text(h) for h in header] + [""] * (width - len(header))
    columns = [
        Column(f"Column {i + 1}", None, None) if (not name or name.startswith("Unnamed:")) else parse_header(name)
        for i, name in enumerate(names)
    ]
    blocks = []
    for offset, row in enumerate(rows):
        cells = [text for column, value in zip(columns, row) if (text := format_cell(column, value))]
        if cells:
            blocks.append(f"Row {first_row_number + offset}: " + "; ".join(cells))
    return PageContent(page_number=None, blocks=blocks, label=label, merge_blocks=False, source_type="table")