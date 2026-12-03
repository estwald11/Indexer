"""Local OCR with Tesseract, optional. If Tesseract is not installed, scanned pages stay without text and the
document carries a warning: the index is still built, and says what it could not read."""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
from pathlib import Path

from PIL import Image

from ..settings import get_settings

# Tesseract uses 4 OpenMP threads per process: with several workers in parallel one each is better
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    "/usr/bin/tesseract",
    "/usr/local/bin/tesseract",
    "/opt/homebrew/bin/tesseract",
]


@functools.cache
def tesseract_cmd() -> str | None:
    s = get_settings()
    if not s.ocr:
        return None
    if s.tesseract_cmd:
        return s.tesseract_cmd if Path(s.tesseract_cmd).exists() else None
    found = shutil.which("tesseract")
    if found:
        return found
    return next((c for c in _CANDIDATES if Path(c).exists()), None)


@functools.cache
def languages() -> str:
    """The configured languages that Tesseract actually has, joined by '+'. Empty if none (or no Tesseract)."""
    cmd = tesseract_cmd()
    if not cmd:
        return ""
    try:
        _use_tessdata_dir()
        r = subprocess.run([cmd, "--list-langs"], capture_output=True, text=True, timeout=30,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        have = {x.strip() for x in (r.stdout or "").splitlines()[1:] if x.strip()}
    except Exception:
        return ""
    wanted = [x for x in get_settings().ocr_langs.split("+") if x in have]
    if not wanted and "eng" in have:
        wanted = ["eng"]
    return "+".join(wanted)


def _use_tessdata_dir() -> None:
    """A tessdata folder of one's own (languages added without admin rights): through TESSDATA_PREFIX, which
    Tesseract reads itself -- a --tessdata-dir option would break on paths with spaces through pytesseract."""
    d = get_settings().tessdata_dir
    if d and Path(d).is_dir():
        os.environ["TESSDATA_PREFIX"] = d


def available() -> bool:
    return bool(tesseract_cmd() and languages())


def ocr_data(img: Image.Image) -> tuple[dict, tuple[int, int]]:
    """Tesseract's words with their boxes (image_to_data) and the size of the image they refer to. The same
    settings as the index: the sources view finds on the page the words the index read."""
    import pytesseract
    from pytesseract import Output

    cmd = tesseract_cmd()
    langs = languages()
    if not cmd or not langs:
        raise RuntimeError("Tesseract non disponibile")
    pytesseract.pytesseract.tesseract_cmd = cmd
    _use_tessdata_dir()
    s = get_settings()
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    longest = max(img.size)
    if longest > s.ocr_max_side_px:
        scale = s.ocr_max_side_px / longest
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
    return pytesseract.image_to_data(img, lang=langs, output_type=Output.DICT, config="--psm 3"), img.size


def ocr_image(img: Image.Image) -> tuple[str, float | None]:
    """(text, mean confidence 0-100) of an image."""
    data, _ = ocr_data(img)

    lines: dict[tuple[int, int, int], list[str]] = {}
    confs: list[float] = []
    for i, word in enumerate(data["text"]):
        if not word or not word.strip():
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if conf >= 0:
            confs.append(conf)
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
    text = "\n".join(" ".join(w) for _, w in sorted(lines.items())).strip()
    return text, (round(sum(confs) / len(confs), 1) if confs else None)
