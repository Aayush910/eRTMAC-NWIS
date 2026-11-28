"""Text cleaning for extracted PDF text."""
import re
import unicodedata

_HYPHEN_BREAK = re.compile(r"(?<=[a-z])-\n(?=[a-z])")  # "pres-\nsure" -> "pressure"
_SPACES = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalise extracted text without changing its meaning."""
    text = unicodedata.normalize("NFKC", text)  # e.g. the "fi" ligature becomes "fi"
    text = text.replace("\x00", "")
    text = _HYPHEN_BREAK.sub("", text)
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()