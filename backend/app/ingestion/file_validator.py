"""Check an upload before we trust it."""
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from app.config import settings
from app.core.exceptions import FileValidationError
from app.utils.file_utils import safe_filename

MAX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024  # zip-bomb protection for docx / xlsx


def _check_pdf(content: bytes) -> bool:
    return content.startswith(b"%PDF-")


def _zip_with(required_member: str) -> Callable[[bytes], bool]:
    """docx and xlsx are zip files; they must contain a specific internal file."""
    def check(content: bytes) -> bool:
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                if required_member not in archive.namelist():
                    return False
                if sum(item.file_size for item in archive.infolist()) > MAX_UNCOMPRESSED_BYTES:
                    raise FileValidationError("The file expands to an unreasonable size.")
                return True
        except zipfile.BadZipFile:
            return False
    return check


def _check_text(content: bytes) -> bool:
    return b"\x00" not in content[:8192]  # real text files contain no NUL bytes


CHECKERS: dict[str, Callable[[bytes], bool]] = {
    ".pdf": _check_pdf,
    ".docx": _zip_with("word/document.xml"),
    ".xlsx": _zip_with("xl/workbook.xml"),
    ".csv": _check_text,
    ".txt": _check_text,
}
SUPPORTED_EXTENSIONS = tuple(CHECKERS)


@dataclass(frozen=True)
class ValidatedFile:
    safe_name: str
    extension: str


def validate_upload(filename: str, content: bytes, max_bytes: Optional[int] = None) -> ValidatedFile:
    limit = max_bytes if max_bytes is not None else settings.upload_max_bytes

    if not filename:
        raise FileValidationError("The file has no name.")

    safe = safe_filename(filename)
    extension = Path(safe).suffix.lower()
    if extension not in CHECKERS:
        raise FileValidationError(
            f"Unsupported file type '{extension or 'none'}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}."
        )

    if len(content) == 0:
        raise FileValidationError("The file is empty.")
    if len(content) > limit:
        raise FileValidationError(f"The file is larger than the {limit / 1_048_576:.1f} MB limit.")

    # The extension alone can lie: check the real content too.
    if not CHECKERS[extension](content):
        raise FileValidationError(f"The file content does not look like a genuine {extension} file.")

    return ValidatedFile(safe_name=safe, extension=extension)