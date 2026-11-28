"""OCR for scanned PDF pages using Tesseract (through pytesseract).

Only pages WITHOUT a text layer are OCR'd. OCR output can contain errors, so chunks
from these pages are marked source_type="ocr" and each page's confidence is recorded.
"""
import io
import logging
from typing import Optional

import pymupdf
import pytesseract
from PIL import Image
from pytesseract import Output

from app.config import settings
from app.ingestion.document_content import PageContent
from app.utils.text_utils import clean_text

logger = logging.getLogger(__name__)

MARGIN_FRACTION = 0.07
OCR_TIMEOUT_SECONDS = 120


def _configure() -> None:
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd


def is_ocr_available() -> bool:
    """True when the Tesseract program can be started."""
    _configure()
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def ocr_image(image: Image.Image) -> tuple[list[str], list[str], Optional[float]]:
    """Read one page image. Returns (body paragraphs, header/footer paragraphs, mean confidence 0-100)."""
    data = pytesseract.image_to_data(
        image, lang=settings.ocr_language, output_type=Output.DICT, timeout=OCR_TIMEOUT_SECONDS)

    paragraphs: dict[tuple[int, int], dict] = {}
    confidences: list[float] = []
    for i, raw in enumerate(data["text"]):
        word = raw.strip()
        confidence = float(data["conf"][i])
        if not word or confidence < 0:  # conf -1 marks layout rows without words
            continue
        confidences.append(confidence)
        top, bottom = data["top"][i], data["top"][i] + data["height"][i]
        para = paragraphs.setdefault((data["block_num"][i], data["par_num"][i]),
                                     {"lines": {}, "top": top, "bottom": bottom})
        para["lines"].setdefault(data["line_num"][i], []).append(word)
        para["top"] = min(para["top"], top)
        para["bottom"] = max(para["bottom"], bottom)

    body: list[str] = []
    margin: list[str] = []
    for para in paragraphs.values():
        text = clean_text("\n".join(" ".join(words) for words in para["lines"].values()))
        if not text:
            continue
        in_margin = (para["bottom"] <= image.height * MARGIN_FRACTION
                     or para["top"] >= image.height * (1 - MARGIN_FRACTION))
        (margin if in_margin else body).append(text)

    mean = sum(confidences) / len(confidences) if confidences else None
    return body, margin, mean


def ocr_scanned_pages(path, pages: list[PageContent]) -> dict:
    """OCR every page flagged looks_scanned, updating the PageContent objects in place.
    Returns extra metadata for the document (empty when nothing needed OCR)."""
    scanned = [page for page in pages if page.looks_scanned]
    if not scanned:
        return {}
    if not settings.ocr_enabled:
        return {"ocr_note": "OCR is disabled in the settings."}
    if not is_ocr_available():
        return {"ocr_note": "OCR was skipped because Tesseract is not installed or not configured."}

    meta: dict = {}
    if len(scanned) > settings.ocr_max_pages:
        meta["ocr_note"] = f"OCR was limited to the first {settings.ocr_max_pages} scanned pages."
        scanned = scanned[: settings.ocr_max_pages]

    ocr_pages: list[int] = []
    failed_pages: list[int] = []
    confidence_by_page: dict[str, float] = {}
    with pymupdf.open(str(path)) as doc:
        for unit in scanned:
            try:
                pixmap = doc[unit.page_number - 1].get_pixmap(dpi=settings.ocr_dpi)
                image = Image.open(io.BytesIO(pixmap.tobytes("png")))
                body, margin, confidence = ocr_image(image)
            except Exception:
                logger.warning("OCR failed on page %s", unit.page_number, exc_info=True)
                failed_pages.append(unit.page_number)
                continue
            if not body:
                continue  # nothing readable: the page stays empty
            unit.blocks = body
            unit.margin_blocks = list(dict.fromkeys(unit.margin_blocks + margin))
            unit.source_type = "ocr"
            unit.ocr_confidence = confidence
            ocr_pages.append(unit.page_number)
            if confidence is not None:
                confidence_by_page[str(unit.page_number)] = round(confidence, 1)

    if ocr_pages:
        meta["ocr_pages"] = ocr_pages
        meta["ocr_confidence"] = confidence_by_page
        meta["ocr_low_confidence_pages"] = sorted(
            int(page) for page, conf in confidence_by_page.items() if conf < settings.ocr_low_confidence)
    if failed_pages:
        meta["ocr_failed_pages"] = failed_pages
    return meta