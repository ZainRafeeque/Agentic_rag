"""
IngestionAgent — orchestrates the extract → chunk → embed → store pipeline.

Given any BaseConnector (local files, Postgres, REST, Google Drive, etc.):
  1. Pulls Document objects from the connector
  2. Splits each document into sentence-boundary chunks
  3. Hands chunks to VectorDB, which embeds via sentence-transformers
     and stores them in ChromaDB
  4. Returns an IngestionReport summarising the run
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, TYPE_CHECKING

from src.data_sources.base import BaseConnector, Document

if TYPE_CHECKING:
    from src.data_sources.vector_db import VectorDB


@dataclass
class IngestionReport:
    """Summary of one ingestion run."""

    source_type: str
    documents_read: int = 0
    chunks_written: int = 0
    documents_skipped: int = 0
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_type": self.source_type,
            "documents_read": self.documents_read,
            "chunks_written": self.chunks_written,
            "documents_skipped": self.documents_skipped,
            "errors": list(self.errors),
        }


class IngestionAgent:
    """
    Coordinates ingestion of documents from any connector into the vector DB.

    Args:
        vector_db:       a VectorDB instance (created with defaults if None)
        chunk_size:      max characters per chunk (default 800)
        chunk_overlap:   characters carried over between chunks (default 100)
        batch_size:      chunks per VectorDB.add_documents call (default 64)
    """

    def __init__(
        self,
        vector_db: "Optional[VectorDB]" = None,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        batch_size: int = 64,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size)")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if vector_db is None:
            # Lazy import so callers passing their own VectorDB / mock
            # don't trigger chromadb import at module load time.
            from src.data_sources.vector_db import VectorDB

            vector_db = VectorDB()

        self.vector_db = vector_db
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.batch_size = batch_size

    def ingest(self, connector: BaseConnector) -> IngestionReport:
        """Run the full pipeline for a single connector."""
        report = IngestionReport(source_type=connector.source_type)

        batch_texts: List[str] = []
        batch_metas: List[Dict[str, Any]] = []
        batch_ids: List[str] = []

        for doc in self._safe_iter(connector, report):
            report.documents_read += 1
            try:
                chunks = self._chunk(doc.content)
            except Exception as exc:
                report.documents_skipped += 1
                report.errors.append(
                    f"chunking failed for {doc.source_id}: {exc}"
                )
                continue

            if not chunks:
                report.documents_skipped += 1
                continue

            for i, chunk in enumerate(chunks):
                batch_texts.append(chunk)
                meta = dict(doc.metadata)
                meta["chunk_index"] = i
                meta["chunk_total"] = len(chunks)
                batch_metas.append(meta)
                batch_ids.append(self._chunk_id(doc, i))

                if len(batch_texts) >= self.batch_size:
                    self._flush(batch_texts, batch_metas, batch_ids, report)
                    batch_texts, batch_metas, batch_ids = [], [], []

        if batch_texts:
            self._flush(batch_texts, batch_metas, batch_ids, report)

        print(
            f"[IngestionAgent] {connector.source_type}: "
            f"read={report.documents_read} "
            f"chunks={report.chunks_written} "
            f"skipped={report.documents_skipped} "
            f"errors={len(report.errors)}"
        )
        return report

    def ingest_many(
        self, connectors: Iterable[BaseConnector]
    ) -> List[IngestionReport]:
        """Run ingest() across many connectors, returning per-connector reports."""
        return [self.ingest(c) for c in connectors]

    @staticmethod
    def _safe_iter(
        connector: BaseConnector, report: IngestionReport
    ) -> Iterator[Document]:
        try:
            yield from connector.extract()
        except Exception as exc:
            report.errors.append(f"extract failed: {exc}")

    def _chunk(self, text: str) -> List[str]:
        """Sentence-aware chunker that respects chunk_size and overlap."""
        text = (text or "").strip()
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()
        ]
        chunks: List[str] = []
        current = ""

        for sentence in sentences:
            # Hard-split sentences longer than chunk_size
            while len(sentence) > self.chunk_size:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(sentence[: self.chunk_size])
                step = max(1, self.chunk_size - self.chunk_overlap)
                sentence = sentence[step:]
            if not sentence:
                continue

            candidate = (
                f"{current} {sentence}".strip() if current else sentence
            )
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                chunks.append(current)
                if self.chunk_overlap:
                    tail = current[-self.chunk_overlap :]
                    current = f"{tail} {sentence}".strip()
                else:
                    current = sentence

        if current:
            chunks.append(current)
        return chunks

    @staticmethod
    def _chunk_id(doc: Document, chunk_index: int) -> str:
        base = doc.source_id or f"doc_{abs(hash(doc.content[:64]))}"
        return f"{base}::c{chunk_index}"

    def _flush(
        self,
        texts: List[str],
        metas: List[Dict[str, Any]],
        ids: List[str],
        report: IngestionReport,
    ) -> None:
        ok = self.vector_db.add_documents(texts, metadatas=metas, ids=ids)
        if ok:
            report.chunks_written += len(texts)
        else:
            report.errors.append(
                f"vector_db.add_documents returned False for batch of {len(texts)}"
            )
