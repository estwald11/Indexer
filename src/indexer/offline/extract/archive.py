"""Archivi zip: i membri diventano file figli (un livello; zip dentro zip restano catalogo)."""

from __future__ import annotations

import zipfile
from pathlib import Path, PurePosixPath

from . import ChildFile, ExtractResult, PageText

MAX_MEMBER_BYTES = 200 * 1024 * 1024
MAX_MEMBERS = 2000


def extract_zip(path: Path) -> ExtractResult:
    res = ExtractResult(method="zip")
    names: list[str] = []
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if "__MACOSX/" in name or PurePosixPath(name).name.startswith("._"):
                continue
            if len(res.children) >= MAX_MEMBERS:
                res.warning = f"archivio troncato a {MAX_MEMBERS} membri"
                break
            ext = PurePosixPath(name).suffix.lower()
            data: bytes | None = None
            if info.file_size <= MAX_MEMBER_BYTES and ext != ".zip":
                try:
                    data = zf.read(info)
                except Exception:
                    data = None
            names.append(name)
            res.children.append(ChildFile(name=name, data=data, ext=ext))
    res.meta["members"] = len(names)
    res.pages.append(PageText(1, "Contenuto archivio:\n" + "\n".join(names)))
    return res
