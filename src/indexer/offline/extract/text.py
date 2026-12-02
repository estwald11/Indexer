"""File di testo, Markdown, CSV, JSON, XML, HTML."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from . import ExtractResult, PageText

MAX_TEXT_BYTES = 5 * 1024 * 1024


class _HTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in ("p", "br", "div", "tr", "li", "h1", "h2", "h3", "h4", "table"):
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    p = _HTMLText()
    try:
        p.feed(html)
    except Exception:
        return re.sub(r"<[^>]+>", " ", html)
    text = "".join(p.parts)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def decode_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    import chardet

    guess = chardet.detect(raw[:200_000]).get("encoding") or "cp1252"
    return raw.decode(guess, errors="replace")


def extract_text(path: Path) -> ExtractResult:
    raw = path.read_bytes()
    warning = None
    if len(raw) > MAX_TEXT_BYTES:
        raw = raw[:MAX_TEXT_BYTES]
        warning = f"testo troncato a {MAX_TEXT_BYTES // (1024 * 1024)} MB"
    text = decode_bytes(raw)
    ext = path.suffix.lower()
    if ext in (".html", ".htm"):
        text = html_to_text(text)
    res = ExtractResult(method="text", warning=warning)
    if ext == ".md":
        m = re.search(r"^#\s+(.+)$", text, flags=re.M)
        res.title = m.group(1).strip() if m else None
    res.pages.append(PageText(1, text.strip()))
    return res
