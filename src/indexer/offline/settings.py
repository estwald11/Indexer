"""Settings of the offline index, read from the environment (``INDEXER_*``) with plug-and-play defaults.

Every default is the value archivio-core (the Project Browser engine) runs in production; the comments say where a
number comes from when it was measured there.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, replace


def _env(name: str, default):
    raw = os.environ.get("INDEXER_" + name.upper())
    if raw is None or raw == "":
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "si", "sì", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass(frozen=True)
class Settings:
    # --- segmentation -----------------------------------------------------------------------------------------------
    chunk_chars: int = 800            # ~200 tokens: inside the useful window of the embedding model
    chunk_overlap: int = 120
    context_mode: str = "lean"        # lean | full | none  (see chunking.context_header)

    # --- OCR (Tesseract, optional) ----------------------------------------------------------------------------------
    ocr: bool = True                  # used only if Tesseract is found
    ocr_langs: str = "ita+deu+eng"    # reduced at runtime to the languages Tesseract actually has
    ocr_dpi: int = 250
    ocr_max_pages: int = 400
    ocr_max_side_px: int = 3500
    ocr_min_text_chars: int = 25      # a PDF page with less text than this is treated as a scan
    ocr_min_image_side_px: int = 300  # smaller images (logos, mail signatures) are not OCR'd
    tesseract_cmd: str = ""           # empty = autodetect
    soffice_cmd: str = ""             # LibreOffice for .doc/.ppt/.rtf/.odt; empty = autodetect

    # --- dense vectors (optional) -----------------------------------------------------------------------------------
    vectors: bool = False
    embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embed_onnx_file: str = "onnx/model.onnx"
    embed_max_tokens: int = 256
    embed_batch: int = 32
    embed_threads: int = 4
    embed_provider: str = "cpu"       # cpu | cuda | dml
    embed_max_chunks_per_doc: int = 600  # beyond this, chunks stay findable by words only

    # --- build ------------------------------------------------------------------------------------------------------
    workers: int = 0                  # 0 = cpu count - 1
    max_file_mb: int = 512            # bigger files are catalogued, not read

    # --- search -----------------------------------------------------------------------------------------------------
    rrf_k: int = 60
    candidates: int = 40
    per_doc_limit: int = 3

    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides) -> Settings:
        base = cls()
        vals = {f.name: _env(f.name, getattr(base, f.name)) for f in fields(cls) if f.name != "extra"}
        vals.update({k: v for k, v in overrides.items() if v is not None})
        return replace(base, **vals)


_current: Settings | None = None


def get_settings() -> Settings:
    global _current
    if _current is None:
        _current = Settings.from_env()
    return _current


def set_settings(s: Settings) -> None:
    global _current
    _current = s
