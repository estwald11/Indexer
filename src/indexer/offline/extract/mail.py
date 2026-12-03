"""Mail salvate: Outlook .msg (extract-msg), .eml e .emlx (stdlib). Gli allegati diventano file figli.

Le caselle intere -- .mbox (Thunderbird, esportazioni Gmail) e gli archivi Outlook .pst/.ost (con libpff-python) --
diventano una mail figlia per messaggio, letta come le altre, allegati compresi."""

from __future__ import annotations

import email
from email import policy
from pathlib import Path

from . import ChildFile, ExtractResult, PageText
from .text import html_to_text

MAX_ATTACHMENT_BYTES = 200 * 1024 * 1024


MAX_MESSAGES = 20_000


def extract_mail(path: Path) -> ExtractResult:
    ext = path.suffix.lower()
    if ext == ".msg":
        return _msg(path)
    if ext in (".mbox", ".mbx"):
        return _mbox(path)
    if ext in (".pst", ".ost"):
        return _pst(path)
    if ext == ".emlx":  # Apple Mail: the byte count on the first line, then the message, then a plist
        raw = path.read_bytes()
        first, _, rest = raw.partition(b"\n")
        n = int(first.strip()) if first.strip().isdigit() else len(rest)
        return _eml_bytes(rest[:n])
    return _eml(path)


def _child_name(i: int, subject: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in (subject or "senza oggetto"))[:60].strip()
    return f"{i:05d} {safe or 'senza oggetto'}.eml"


def _index_page(res: ExtractResult, lines: list[str]) -> None:
    res.pages.append(PageText(1, "Messaggi:\n" + "\n".join(lines)))


def _mbox(path: Path) -> ExtractResult:
    import mailbox

    res = ExtractResult(method="mbox")
    box = mailbox.mbox(str(path), create=False)
    lines: list[str] = []
    try:
        for i, msg in enumerate(box, 1):
            if i > MAX_MESSAGES:
                res.warning = f"casella troncata a {MAX_MESSAGES} messaggi"
                break
            subject = str(msg.get("Subject", "") or "")
            data = msg.as_bytes()
            lines.append(f"{msg.get('Date', '')} | {msg.get('From', '')} | {subject}")
            res.children.append(ChildFile(name=_child_name(i, subject),
                                          data=data if len(data) <= MAX_ATTACHMENT_BYTES else None, ext=".eml"))
    finally:
        box.close()
    res.meta["messages"] = len(lines)
    _index_page(res, lines)
    return res


def _pst(path: Path) -> ExtractResult:
    try:
        import pypff
    except ImportError:
        from . import tools

        return ExtractResult(method="pst", needs="pst", warning=tools.missing_text("pst"))
    from email.message import EmailMessage

    res = ExtractResult(method="pst")
    lines: list[str] = []
    f = pypff.file()
    f.open(str(path))
    try:
        def walk(folder, where: str):
            for j in range(folder.number_of_sub_messages):
                if len(res.children) >= MAX_MESSAGES:
                    res.warning = f"archivio troncato a {MAX_MESSAGES} messaggi"
                    return
                try:
                    m = folder.get_sub_message(j)
                    em = EmailMessage()
                    subject = m.subject or ""
                    headers = m.transport_headers or ""
                    sender = m.sender_name or ""
                    date = ""
                    for h in headers.splitlines():
                        k, _, v = h.partition(":")
                        if k.lower() in ("from", "to", "cc", "date") and v.strip() and k.title() not in em:
                            em[k.title()] = v.strip()
                            if k.lower() == "date":
                                date = v.strip()
                    if "From" not in em and sender:
                        em["From"] = sender
                    em["Subject"] = subject
                    body = m.plain_text_body or b""
                    if not body and m.html_body:
                        body = html_to_text(m.html_body.decode("utf-8", "ignore")).encode("utf-8")
                    em.set_content(body.decode("utf-8", "replace") if isinstance(body, bytes) else str(body))
                    for k in range(m.number_of_attachments):
                        try:
                            att = m.get_attachment(k)
                            size = att.get_size()
                            data = att.read_buffer(size) if 0 < size <= MAX_ATTACHMENT_BYTES else b""
                            name = getattr(att, "name", None) or f"allegato_{k + 1}"
                            if data:
                                em.add_attachment(data, maintype="application", subtype="octet-stream", filename=name)
                        except Exception:
                            continue
                    n = len(res.children) + 1
                    lines.append(f"{where} | {date} | {sender} | {subject}")
                    res.children.append(ChildFile(name=f"{where}/{_child_name(n, subject)}", data=em.as_bytes(),
                                                  ext=".eml"))
                except Exception:
                    continue
            for j in range(folder.number_of_sub_folders):
                sub = folder.get_sub_folder(j)
                walk(sub, f"{where}/{sub.name or 'cartella'}".strip("/"))

        walk(f.get_root_folder(), "")
    finally:
        f.close()
    res.meta["messages"] = len(lines)
    _index_page(res, lines)
    return res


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
    return _eml_bytes(path.read_bytes())


def _eml_bytes(raw: bytes) -> ExtractResult:
    m = email.message_from_bytes(raw, policy=policy.default)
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
