"""Archives: their members become child files, read like any other file (archives in archives too, down to
``max_children_depth``).

- zip: zipfile. tar, tar.gz, tgz, tar.bz2, tar.xz: tarfile. A lone .gz/.bz2/.xz: the one file inside.
- 7z, rar, lzh, arj and anything else: unpacked by bsdtar (``tar.exe`` of Windows 10/11, ``tar`` of macOS) or 7-Zip,
  when one is installed. Without, the archive is catalogued and says what is missing.
"""

from __future__ import annotations

import bz2
import gzip
import lzma
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from . import ChildFile, ExtractResult, PageText
from . import tools as _tools

MAX_MEMBER_BYTES = 200 * 1024 * 1024
MAX_MEMBERS = 2000
MAX_TOTAL_BYTES = 1 * 1024 * 1024 * 1024
UNPACK_TIMEOUT_S = 900


def _skip(name: str) -> bool:
    return "__MACOSX/" in name or PurePosixPath(name).name.startswith("._")


def _finish(res: ExtractResult, names: list[str]) -> ExtractResult:
    res.meta["members"] = len(names)
    res.pages.append(PageText(1, "Contenuto archivio:\n" + "\n".join(names)))
    return res


def extract_archive(path: Path) -> ExtractResult:
    ext = path.suffix.lower()
    if zipfile.is_zipfile(path):
        return extract_zip(path)
    if ext in (".tar", ".tgz", ".tbz2", ".txz", ".gz", ".bz2", ".xz") and _is_tar(path):
        return _tar(path)
    if ext in (".gz", ".bz2", ".xz"):
        return _single(path)
    return _external(path)


def extract_zip(path: Path) -> ExtractResult:
    res = ExtractResult(method="zip")
    names: list[str] = []
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if _skip(name):
                continue
            if len(res.children) >= MAX_MEMBERS:
                res.warning = f"archivio troncato a {MAX_MEMBERS} membri"
                break
            ext = PurePosixPath(name).suffix.lower()
            data: bytes | None = None
            if info.file_size <= MAX_MEMBER_BYTES:
                try:
                    data = zf.read(info)
                except Exception:  # encrypted member, unsupported compression
                    data = None
            names.append(name)
            res.children.append(ChildFile(name=name, data=data, ext=ext))
    return _finish(res, names)


def _is_tar(path: Path) -> bool:
    try:
        return tarfile.is_tarfile(path)
    except Exception:
        return False


def _tar(path: Path) -> ExtractResult:
    res = ExtractResult(method="tar")
    names: list[str] = []
    with tarfile.open(path) as tf:
        for m in tf:
            if not m.isfile() or _skip(m.name):
                continue
            if len(res.children) >= MAX_MEMBERS:
                res.warning = f"archivio troncato a {MAX_MEMBERS} membri"
                break
            data = None
            if m.size <= MAX_MEMBER_BYTES:
                f = tf.extractfile(m)
                data = f.read() if f is not None else None
            names.append(m.name)
            res.children.append(ChildFile(name=m.name, data=data, ext=PurePosixPath(m.name).suffix.lower()))
    return _finish(res, names)


def _single(path: Path) -> ExtractResult:
    opener = {".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open}[path.suffix.lower()]
    with opener(path, "rb") as f:
        data = f.read(MAX_MEMBER_BYTES + 1)
    name = path.stem or "contenuto"
    res = ExtractResult(method=path.suffix.lower()[1:])
    res.children.append(ChildFile(name=name, data=data if len(data) <= MAX_MEMBER_BYTES else None,
                                  ext=PurePosixPath(name).suffix.lower()))
    return _finish(res, [name])


def _external(path: Path) -> ExtractResult:
    tool = _tools.archiver()
    if tool is None:
        return ExtractResult(method="archive", needs="archivi", warning=_tools.missing_text("archivi"))
    kind, exe = tool
    work = Path(tempfile.mkdtemp(prefix="indexer_arc_"))
    try:
        src = work / ("archivio" + path.suffix.lower())  # short name: long paths and accents trouble the tools
        shutil.copyfile(str(path), str(src))
        out = work / "out"
        out.mkdir()
        if kind == "bsdtar":
            cmd = [exe, "-xf", str(src), "-C", str(out)]
        else:
            cmd = [exe, "x", "-y", "-p-", f"-o{out}", str(src)]  # -p-: never prompt for a password
        try:
            subprocess.run(cmd, capture_output=True, timeout=UNPACK_TIMEOUT_S, check=False,
                           creationflags=_tools.NO_WINDOW)
        except subprocess.TimeoutExpired:
            return ExtractResult(method=kind, warning=f"estrazione oltre {UNPACK_TIMEOUT_S} s")
        res = ExtractResult(method=f"archive ({kind})")
        names: list[str] = []
        total = 0
        for root, _dirs, files in os.walk(out):
            for fn in sorted(files):
                full = Path(root) / fn
                name = full.relative_to(out).as_posix()
                if _skip(name):
                    continue
                if len(res.children) >= MAX_MEMBERS:
                    res.warning = f"archivio troncato a {MAX_MEMBERS} membri"
                    break
                size = full.stat().st_size
                data = None
                if size <= MAX_MEMBER_BYTES and total + size <= MAX_TOTAL_BYTES:
                    data = full.read_bytes()
                    total += size
                names.append(name)
                res.children.append(ChildFile(name=name, data=data, ext=full.suffix.lower()))
        if not names:
            res.warning = "archivio vuoto, protetto da password o non leggibile"
        return _finish(res, names)
    finally:
        shutil.rmtree(work, ignore_errors=True)
