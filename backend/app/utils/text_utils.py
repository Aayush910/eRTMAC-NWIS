"""Text cleaning for extracted text."""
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


def decode_text(raw: bytes) -> str:
    """Decode a text file: UTF-8 first (with or without BOM), else Latin-1 (never fails)."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")