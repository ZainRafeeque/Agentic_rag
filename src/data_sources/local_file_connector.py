"""
LocalFileConnector — extracts content from local PDF, DOCX, TXT, CSV files.

Walks a directory (recursive optional) or accepts a list of file paths,
dispatches by extension to the appropriate parser, and yields Document
objects with file-level metadata.

Heavy parsers (pypdf, python-docx) are imported lazily so the connector
class itself can be loaded without those dependencies installed.
"""

import csv
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List

from src.data_sources.base import BaseConnector, Document


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv"}


class LocalFileConnector(BaseConnector):
    """
    Reads files from disk and yields one or more Documents per file.

    Config keys:
      paths       (list[str], optional) — explicit file paths to ingest
      directory   (str, optional)       — directory to walk
      recursive   (bool, optional)      — walk subdirectories (default True)
      extensions  (list[str], optional) — restrict to these extensions
                                          (default: all SUPPORTED_EXTENSIONS)
    """

    source_type = "local_file"

    def validate_config(self) -> None:
        if not self.config.get("paths") and not self.config.get("directory"):
            raise ValueError(
                "LocalFileConnector requires either 'paths' or 'directory' in config"
            )

    def _resolve_paths(self) -> List[Path]:
        paths: List[Path] = []

        for raw in self.config.get("paths") or []:
            p = Path(raw)
            if p.is_file():
                paths.append(p)

        directory = self.config.get("directory")
        if directory:
            d = Path(directory)
            if not d.exists():
                raise FileNotFoundError(f"Directory not found: {d}")
            recursive = self.config.get("recursive", True)
            iterator = d.rglob("*") if recursive else d.glob("*")
            for p in iterator:
                if p.is_file():
                    paths.append(p)

        configured_exts = self.config.get("extensions")
        if configured_exts:
            allowed = {
                e.lower() if e.startswith(".") else f".{e.lower()}"
                for e in configured_exts
            } & SUPPORTED_EXTENSIONS
        else:
            allowed = SUPPORTED_EXTENSIONS

        return [p for p in paths if p.suffix.lower() in allowed]

    def extract(self) -> Iterator[Document]:
        for path in self._resolve_paths():
            try:
                yield from self._extract_one(path)
            except Exception as exc:
                print(
                    f"[LocalFileConnector] Skipping {path}: {exc}",
                    file=sys.stderr,
                )

    def _extract_one(self, path: Path) -> Iterator[Document]:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            yield from self._read_pdf(path)
        elif suffix == ".docx":
            yield from self._read_docx(path)
        elif suffix == ".txt":
            yield from self._read_txt(path)
        elif suffix == ".csv":
            yield from self._read_csv(path)

    def _meta(self, path: Path, **extra: Any) -> Dict[str, Any]:
        meta = {
            "source_type": self.source_type,
            "source": str(path),
            "filename": path.name,
        }
        meta.update(extra)
        return meta

    def _read_txt(self, path: Path) -> Iterator[Document]:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            yield Document(
                content=text,
                metadata=self._meta(path, file_type="txt"),
                source_id=f"txt::{path}",
            )

    def _read_pdf(self, path: Path) -> Iterator[Document]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError(
                "pypdf is required for PDF ingestion. "
                "Install with: pip install pypdf"
            ) from exc

        reader = PdfReader(str(path))
        total = len(reader.pages)
        for i, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            yield Document(
                content=text,
                metadata=self._meta(path, file_type="pdf", page=i, total_pages=total),
                source_id=f"pdf::{path}::p{i}",
            )

    def _read_docx(self, path: Path) -> Iterator[Document]:
        try:
            from docx import Document as DocxDocument
        except ImportError as exc:
            raise ImportError(
                "python-docx is required for DOCX ingestion. "
                "Install with: pip install python-docx"
            ) from exc

        doc = DocxDocument(str(path))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if text.strip():
            yield Document(
                content=text,
                metadata=self._meta(path, file_type="docx"),
                source_id=f"docx::{path}",
            )

    def _read_csv(self, path: Path) -> Iterator[Document]:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for i, row in enumerate(reader, start=1):
                content = "\n".join(
                    f"{k}: {v}" for k, v in row.items() if v not in (None, "")
                )
                if not content.strip():
                    continue
                yield Document(
                    content=content,
                    metadata=self._meta(path, file_type="csv", row=i),
                    source_id=f"csv::{path}::r{i}",
                )
