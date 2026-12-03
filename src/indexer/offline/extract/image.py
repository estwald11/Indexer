"""Images (single scans, multi-page TIFF): OCR per frame. Without Tesseract they are catalogued only."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageSequence

from ..settings import get_settings
from . import ExtractResult, PageText
from . import ocr as _ocr


def _register_heif() -> bool:
    try:
        import pillow_heif
    except ImportError:
        return False
    pillow_heif.register_heif_opener()
    return True


def extract_image(path: Path) -> ExtractResult:
    s = get_settings()
    result = ExtractResult(method="image_ocr")
    if path.suffix.lower() in (".heic", ".heif", ".avif") and not _register_heif():
        from . import tools

        return ExtractResult(method="image_skip", needs="heic", warning=tools.missing_text("heic"))
    with Image.open(path) as im:
        exif = getattr(im, "getexif", lambda: {})()
        if exif:
            dt = exif.get(306) or exif.get(36867)
            if dt:
                result.meta["exif_datetime"] = str(dt)
        result.meta["size"] = list(im.size)
        if min(im.size) < 100 or im.width * im.height < s.ocr_min_image_side_px ** 2:
            # logos, signatures, mail icons: no useful text, one Tesseract process each
            result.method = "image_skip"
            return result
        if not _ocr.available():
            result.method = "image_skip"
            result.needs = "tesseract"
            result.warning = "immagine non letta (Tesseract OCR non installato)"
            return result
        for idx, frame in enumerate(ImageSequence.Iterator(im)):
            if idx >= s.ocr_max_pages:
                result.warning = f"OCR interrotto dopo {s.ocr_max_pages} pagine"
                break
            text, conf = _ocr.ocr_image(frame.copy())
            result.pages.append(PageText(idx + 1, text, ocr=True, ocr_conf=conf))
    return result
