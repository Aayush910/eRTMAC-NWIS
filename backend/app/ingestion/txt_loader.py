"""Read plain text files."""
import re
from pathlib import Path

from app.ingestion.document_content import PageContent
from app.utils.text_utils import clean_text, decode_text


def load_txt(path) -> list[PageContent]:
    text = decode_text(Path(path).read_bytes())
    blocks = [clean_text(part) for part in re.split(r"\n\s*\n", text)]  # paragraphs = blank-line separated
    return [PageContent(page_number=None, blocks=[b for b in blocks if b])]