"""Mail salvate: Outlook .msg (extract-msg) e .eml (stdlib). Gli allegati diventano file figli."""

from __future__ import annotations

import email
from email import policy
from pathlib import Path

from . import ChildFile, ExtractResult, PageText
from .text import html_to_text

MAX_ATTACHMENT_BYTES = 200 * 1024 * 1024


def extract_mail(path: Path) -> ExtractResult:
    if path.suffix.lower() == ".msg":
        return _msg(path)
    return _eml(path)


def _header_block(sender: str, to: str, cc: str, date: str, subject: str) -> str:
    lines = [f"Da: {sender}", f"A: {to}"]
    if cc:
        lines.append(f"Cc: {cc}")
    lines += [f"Data: {date}", f"Oggetto: {subject}", ""]
    return "\n".join(lines)


def _msg(path: Path) -> ExtractResult:
    import extract_msg

    msg = extract_msg.openMsg(str(path))
    try:
        body = (msg.body or "").strip()
        if not body and getattr(msg, "htmlBody", None):
            raw = msg.htmlBody
            body = html_to_text(raw.decode("utf-8", "ignore") if isinstance(raw, bytes) else str(raw))
        sender, to, cc = msg.sender or "", msg.to or "", msg.cc or ""
        date = str(msg.date or "")
        subject = msg.subject or ""
        res = ExtractResult(method="msg", title=subject or None)
        res.meta = {"from": sender, "to": to, "cc": cc, "date": date, "subject": subject}
        res.pages.append(PageText(1, _header_block(sender, to, cc, date, subject) + body))
        names: list[str] = []
        for att in msg.attachments:
            name = att.longFilename or att.shortFilename or "allegato"
            data = att.data if isinstance(att.data, (bytes, bytearray)) else None
            if data is not None and len(data) > MAX_ATTACHMENT_BYTES:
                data = None
            names.append(name)
            res.children.append(ChildFile(name=name, data=bytes(data) if data else None, ext=Path(name).suffix.lower()))
        if names:
            res.meta["attachments"] = names
        return res
    finally:
        msg.close()


def _eml(path: Path) -> ExtractResult:
    with open(path, "rb") as f:
        m = email.message_from_binary_file(f, policy=policy.default)
    sender, to, cc = str(m.get("From", "")), str(m.get("To", "")), str(m.get("Cc", ""))
    date, subject = str(m.get("Date", "")), str(m.get("Subject", ""))
    body_part = m.get_body(preferencelist=("plain", "html"))
    body = ""
    if body_part is not None:
        content = body_part.get_content()
        body = html_to_text(content) if body_part.get_content_type() == "text/html" else str(content)
    res = ExtractResult(method="eml", title=subject or None)
    res.meta = {"from": sender, "to": to, "cc": cc, "date": date, "subject": subject}
    res.pages.append(PageText(1, _header_block(sender, to, cc, date, subject) + body.strip()))
    names: list[str] = []
    for part in m.iter_attachments():
        name = part.get_filename() or "allegato"
        payload = part.get_payload(decode=True)
        if payload is not None and len(payload) > MAX_ATTACHMENT_BYTES:
            payload = None
        names.append(name)
        res.children.append(ChildFile(name=name, data=payload, ext=Path(name).suffix.lower()))
    if names:
        res.meta["attachments"] = names
    return res
