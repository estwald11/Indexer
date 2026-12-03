"""Audio and video: speech to text with faster-whisper (local model, downloaded once), optional.

A page is five minutes of recording; every line starts with its time ("[12:30]"), so a citation leads to the
moment. Without faster-whisper the file is catalogued and says what is missing; the first build that has it reads
the file. Transcription runs on the CPU and takes a fraction of the recording's length: media files are read last.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from ..settings import get_settings
from . import ExtractResult, PageText
from . import tools as _tools

PAGE_SECONDS = 300
MAX_SECONDS = 6 * 3600


@functools.cache
def _model(name: str):
    from faster_whisper import WhisperModel

    threads = max(1, min(8, (os.cpu_count() or 2) // 2))
    return WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=threads)


def _ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def extract_media(path: Path) -> ExtractResult:
    s = get_settings()
    if not (s.audio and _tools.has_module("faster_whisper")):
        return ExtractResult(method="media", kind="media", needs="audio", warning=_tools.missing_text("audio"))
    model = _model(s.whisper_model)
    segments, info = model.transcribe(str(path), language=s.whisper_lang or None, vad_filter=True, beam_size=5)
    res = ExtractResult(method=f"whisper-{s.whisper_model}", kind="media")
    res.meta["duration_s"] = round(getattr(info, "duration", 0) or 0)
    res.meta["language"] = getattr(info, "language", None)
    pages: dict[int, list[str]] = {}
    for seg in segments:
        if seg.start > MAX_SECONDS:
            res.warning = f"trascrizione fermata dopo {MAX_SECONDS // 3600} ore"
            break
        text = (seg.text or "").strip()
        if text:
            pages.setdefault(int(seg.start // PAGE_SECONDS) + 1, []).append(f"[{_ts(seg.start)}] {text}")
    for no in sorted(pages):
        res.pages.append(PageText(no, "\n".join(pages[no])))
    if not res.pages:
        res.warning = res.warning or "nessun parlato riconosciuto"
    return res
