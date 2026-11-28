"""Check an upload before we trust it."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from app.config import settings
from app.core.exceptions import FileValidationError
from app.utils.file_utils import safe_filename

# extension -> the first bytes a genuine file of that type starts with.
# (More types are added in Stage 4B.)
SUPPORTED_TYPES: dict[str, bytes] = {".pdf": b"%PDF-"}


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
    if extension not in SUPPORTED_TYPES:
        supported = ", ".join(sorted(SUPPORTED_TYPES))
        raise FileValidationError(f"Unsupported file type '{extension or 'none'}'. Supported: {supported}.")

    if len(content) == 0:
        raise FileValidationError("The file is empty.")
    if len(content) > limit:
        raise FileValidationError(f"The file is larger than the {limit / 1_048_576:.1f} MB limit.")

    # The extension alone can lie: check the real content signature too.
    if not content.startswith(SUPPORTED_TYPES[extension]):
        raise FileValidationError(f"The file content does not look like a genuine {extension} file.")

    return ValidatedFile(safe_name=safe, extension=extension)