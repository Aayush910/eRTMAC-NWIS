"""File helpers: hashing and safe file names."""
import hashlib
import re
from pathlib import Path

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def sha256_bytes(data: bytes) -> str:
    """Fingerprint of the file content. Same content always gives the same hash."""
    return hashlib.sha256(data).hexdigest()


def safe_filename(filename: str, max_length: int = 100) -> str:
    """Make a user-supplied name safe to store.

    - drops any folder part ("../../evil.pdf" -> "evil.pdf"), which blocks path traversal
    - replaces unusual characters with "_"
    """
    name = Path(filename.replace("\\", "/")).name
    name = _UNSAFE.sub("_", name).lstrip("._")
    if len(name) > max_length:
        suffix = Path(name).suffix
        name = name[: max_length - len(suffix)] + suffix
    return name or "file"