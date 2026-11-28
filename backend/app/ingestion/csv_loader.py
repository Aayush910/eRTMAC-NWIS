"""Read CSV files: the first row is the header, every other row becomes one chunk."""
import io
from pathlib import Path

import pandas as pd

from app.core.exceptions import IngestionError
from app.ingestion.document_content import PageContent
from app.ingestion.table_text import table_to_page
from app.utils.text_utils import decode_text

MAX_ROWS = 50_000


def _detect_delimiter(text: str) -> str:
    """Pick the most frequent separator in the header line (comma, semicolon, tab or pipe)."""
    first_line = text.splitlines()[0] if text else ""
    counts = {d: first_line.count(d) for d in (",", ";", "\t", "|")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def load_csv(path) -> list[PageContent]:
    text = decode_text(Path(path).read_bytes())
    try:
        frame = pd.read_csv(
            io.StringIO(text), sep=_detect_delimiter(text),
            dtype=str, keep_default_na=False,  # keep every cell exactly as written
        )
    except pd.errors.EmptyDataError as exc:
        raise IngestionError("The CSV file contains no data.") from exc
    except pd.errors.ParserError as exc:
        raise IngestionError("The CSV file is malformed (rows with inconsistent columns).") from exc

    if len(frame) > MAX_ROWS:
        raise IngestionError(f"The CSV file has more than {MAX_ROWS:,} rows.")
    return [table_to_page(list(frame.columns), frame.values.tolist(), label=None, first_row_number=2)]