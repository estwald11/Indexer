"""indexer.offline -- a data folder in, one self-contained index file out.

The production ingestion and retrieval path of archivio-core (the engine of Project Browser), packaged without a
database server: extraction (PDF with OCR, Office old and new, mail with attachments, zip, text), the chunker with a
context line on every chunk, tables kept whole and numbered items one per chunk, identical copies indexed once, and a
query side that routes structured questions to the metadata and everything else to hybrid search.

    python -m indexer.offline indicizza <folder>            -> indici/<folder>.indice.sqlite
    python -m indexer.offline cerca <index> "question"
    python -m indexer.offline mcp <index>                   -> MCP server for an agent

or, on Windows, ``indicizza.bat`` with a folder picker.

It sits beside the frame (``indexer.core`` / ``indexer.impls``) rather than inside it: the frame is where a choice
is measured, this is where the measured choices are shipped. See ``docs/OFFLINE.md``.
"""

from .search import Index

__all__ = ["Index"]
