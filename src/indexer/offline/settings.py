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
    tessdata_dir: str = ""            # a tessdata folder of one's own (languages added without admin rights)

    # --- other formats: external programs, all optional and autodetected (see extract/tools.py) -------------------
    oda_cmd: str = ""                 # ODA File Converter: DWG -> DXF (free, opendesign.com)
    dwg2dxf_cmd: str = ""             # LibreDWG dwg2dxf: DWG -> DXF
    acad_cmd: str = ""                # AutoCAD accoreconsole: DWG -> DXF, if AutoCAD is installed
    archive_cmd: str = ""             # bsdtar or 7-Zip for .7z .rar .cab .iso; empty = autodetect
    audio: bool = True                # speech to text of audio and video, if faster-whisper is installed
    whisper_model: str = "small"      # tiny | base | small | medium | large-v3: bigger reads better, slower
    whisper_lang: str = ""            # empty = detected per file
    max_children_depth: int = 3       # attachments of attachments, archives in archives, signed files in mails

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

    # --- AI during indexing (optional, off by default: the only part that sends text out of the PC) -----------------
    # Names and defaults as in archivio-core (ARCHIVIO_RESOLVER_* / ARCHIVIO_SINTESI_*), so the two stay comparable.
    rimandi: bool = False             # resolver: passages whose meaning is written elsewhere, read out in full
    sintesi: bool = False             # record card of each document: summary, type, date, verified facts
    resolver_via: str = "claude_code"  # claude_code (subscription of `claude`, no API key) | api (ANTHROPIC_API_KEY)
    resolver_model: str = "claude-opus-5-5"
    resolver_effort: str = "medium"   # read and rewrite, then verified on the sources: high costs more, changes little
    resolver_istruzioni: str = ""     # domain hints appended to the prompt (archivio-core ships its department's)
    resolver_relazioni: str = "container"  # documents read alongside: container (an attachment's mail), sibling, attachment
    resolver_tipi: str = "pdf,mail,office,text"
    resolver_escludi_ext: str = ".csv,.tsv,.log,.xml,.json"
    resolver_passaggi: int = 32       # passages per call
    resolver_max_document_chars: int = 800_000
    resolver_max_related_chars: int = 8000
    resolver_max_related: int = 4
    resolver_min_grounded: float = 0.9  # share of a reading's words that must be in its sources
    resolver_concorrenza: int = 2     # documents in parallel (concurrent `claude -p` processes or API calls)
    resolver_timeout_s: int = 900
    resolver_fallbacks: str = "default"  # API only: server-side fallback when the model refuses; "none" to turn off
    resolver_attesa_max_h: float = 12.0  # usage limit reached: wait for its reset up to this long, then stop
    sintesi_model: str = ""           # empty = resolver_model
    sintesi_effort: str = "low"
    sintesi_max_chars: int = 40_000   # longer documents: their beginning and end
    sintesi_min_chars: int = 300      # shorter: nothing to summarise (a receipt, a signature)
    sintesi_tipi: str = "pdf,mail,office,text"
    sintesi_istruzioni: str = ""
    claude_cli: str = ""              # path of `claude`; empty = found in PATH (npm shim resolved to the real exe)
    claude_oauth_token: str = ""      # long-lived token of `claude setup-token`, if login on this PC is not wanted
    anthropic_api_key: str = ""       # resolver_via=api only; ANTHROPIC_API_KEY works too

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
