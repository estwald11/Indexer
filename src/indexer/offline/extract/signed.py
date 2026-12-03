"""Digitally signed files (CAdES, the Italian .p7m) and their time-stamped wrappers (.m7m, .tsd).

The signed document is inside: it is taken out (through any number of nested signatures), read as what it is -- a
PDF, an XML invoice, a Word file -- and indexed under the name of the signed file, with the same pages. One more
page at the end says who signed and when.
"""

from __future__ import annotations

import base64
import binascii
import email
import re
import tempfile
from email import policy
from pathlib import Path

from . import ExtractResult, PageText, UnsupportedFormat

MAX_NESTING = 5


def _der(raw: bytes) -> bytes:
    """DER from DER, PEM or bare base64 (some signing tools save the .p7m as text)."""
    head = raw[:64].lstrip()
    if head.startswith(b"-----BEGIN"):
        body = re.sub(rb"-----[^-]+-----", b"", raw)
        return base64.b64decode(re.sub(rb"\s+", b"", body))
    if head[:1] != b"\x30":
        try:
            return base64.b64decode(re.sub(rb"\s+", b"", raw), validate=True)
        except (binascii.Error, ValueError):
            pass
    return raw


def _signers(signed_data) -> list[str]:
    out: list[str] = []
    certs = {}
    for c in signed_data["certificates"] or []:
        try:
            cert = c.chosen
            certs[(cert.issuer.dump(), cert.serial_number)] = cert
        except Exception:
            continue
    for si in signed_data["signer_infos"]:
        who = None
        try:
            sid = si["sid"].chosen
            cert = certs.get((sid["issuer"].dump(), sid["serial_number"].native))
            if cert is not None:
                subj = cert.subject.native
                who = subj.get("common_name") or cert.subject.human_friendly
                extra = [subj.get(k) for k in ("serial_number", "organization_name") if subj.get(k)]
                if extra:
                    who += " (" + ", ".join(str(x) for x in extra) + ")"
        except Exception:
            pass
        when = None
        try:
            for attr in si["signed_attrs"] or []:
                if attr["type"].native == "signing_time":
                    when = attr["values"][0].native.isoformat()
        except Exception:
            pass
        out.append(f"Firmato da: {who or 'firmatario non leggibile'}" + (f", il {when}" if when else ""))
    return out


def unwrap_cms(raw: bytes) -> tuple[bytes, list[str]]:
    """The content of a (possibly nested) CMS SignedData, and the signatures met on the way."""
    from asn1crypto import cms

    signatures: list[str] = []
    data = _der(raw)
    for _ in range(MAX_NESTING):
        try:
            info = cms.ContentInfo.load(data)
            if info["content_type"].native != "signed_data":
                break
            sd = info["content"]
            signatures += _signers(sd)
            inner = sd["encap_content_info"]["content"]
            if inner.native is None:
                raise UnsupportedFormat("firma separata: il documento firmato non è nel file")
            data = inner.native if isinstance(inner.native, bytes) else inner.contents
        except UnsupportedFormat:
            raise
        except Exception:
            if not signatures:
                raise UnsupportedFormat("non è un file firmato CAdES leggibile") from None
            break
        if data[:1] != b"\x30" and not data[:64].lstrip().startswith(b"-----BEGIN"):
            break
    return data, signatures


def _from_tsd(raw: bytes) -> bytes:
    """RFC 5544 TimeStampedData: the first OCTET STRING of the content is the time-stamped file."""
    from asn1crypto import core

    seq = core.load(raw)
    body = seq[1]
    inner = core.load(body.contents) if body.contents else body
    for item in inner:
        if isinstance(item, core.OctetString):
            return item.native
    raise UnsupportedFormat("marca temporale senza documento")


def _from_m7m(path: Path) -> tuple[bytes, str | None]:
    with open(path, "rb") as f:
        msg = email.message_from_binary_file(f, policy=policy.default)
    for part in msg.walk():
        name = part.get_filename() or ""
        ctype = part.get_content_type()
        if name.lower().endswith(".p7m") or "pkcs7-mime" in ctype:
            return part.get_payload(decode=True), name or None
    raise UnsupportedFormat("nessun .p7m nel file .m7m")


def _inner_name(name: str) -> str:
    base = name
    for _ in range(MAX_NESTING):
        low = base.lower()
        if low.endswith((".p7m", ".m7m", ".tsd")):
            base = base[:-4]
        else:
            break
    return base


def _kind_of_bytes(name: str, data: bytes) -> str:
    from ..catalog import kind_of
    from .generic import sniff_kind

    kind = kind_of(Path(name).suffix)
    if kind in ("other", "signed"):
        kind = sniff_kind(data[:8192]) or "other"
    return kind


def signed_content(path: Path) -> tuple[bytes, list[str], str]:
    """(the signed document, the signatures, its name without the signature extensions)."""
    ext = path.suffix.lower()
    raw = path.read_bytes()
    name = path.name
    if ext == ".m7m":
        raw, inner = _from_m7m(path)
        name = inner or name
    elif ext == ".tsd":
        raw = _from_tsd(_der(raw))
    content, signatures = unwrap_cms(raw)
    return content, signatures, _inner_name(name)


def extract_signed(path: Path) -> ExtractResult:
    from . import extract_file

    ext = path.suffix.lower()
    content, signatures, inner_name = signed_content(path)
    kind = _kind_of_bytes(inner_name, content)
    suffix = Path(inner_name).suffix if Path(inner_name).suffix else ""
    with tempfile.TemporaryDirectory(prefix="indexer_p7m_") as work:
        target = Path(work) / ("documento" + suffix)
        target.write_bytes(content)
        res = extract_file(target, kind)
    res.method = f"{ext[1:]}->{res.method}"
    res.kind = res.kind or kind
    if signatures:
        last = max((p.page_no for p in res.pages), default=0)
        res.pages.append(PageText(last + 1, "## Firme digitali\n" + "\n".join(signatures)))
        res.meta["firme"] = signatures
    return res
