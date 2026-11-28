"""Read .xlsx workbooks: every sheet is read like a CSV (first row = header)."""
import zipfile

import pandas as pd

from app.core.exceptions import IngestionError
from app.ingestion.document_content import PageContent
from app.ingestion.table_text import table_to_page

MAX_ROWS = 50_000


def load_xlsx(path) -> list[PageContent]:
    try:
        sheets = pd.read_excel(
            path, sheet_name=None, dtype=str, keep_default_na=False, engine="openpyxl",
        )
    except (ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise IngestionError("The Excel file could not be read.") from exc

    if sum(len(frame) for frame in sheets.values()) > MAX_ROWS:
        raise IngestionError(f"The workbook has more than {MAX_ROWS:,} rows.")

    pages = []
    for name, frame in sheets.items():
        if frame.empty:
            continue
        pages.append(table_to_page(
            list(frame.columns), frame.values.tolist(),
            label=f"Sheet: {name}"[:200], first_row_number=2,
        ))
    return pages