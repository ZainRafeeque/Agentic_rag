"""Tests for IngestionAgent — uses a mock VectorDB so chromadb is not required."""

import os
import sys
from typing import Iterator
from unittest.mock import MagicMock

# Make `src` importable
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.agents.ingestion_agent import IngestionAgent  # noqa: E402
from src.data_sources.base import BaseConnector, Document  # noqa: E402


class FakeConnector(BaseConnector):
    """In-memory connector for testing. Does not validate config."""

    source_type = "fake"

    def validate_config(self) -> None:
        return None

    def extract(self) -> Iterator[Document]:
        long_text = (
            "Glass annealing is a heat-treatment process that relieves "
            "internal stresses introduced during manufacturing. "
        ) * 10
        yield Document(
            content=long_text,
            metadata={"source_type": "fake", "source": "test"},
            source_id="fake::1",
        )
        yield Document(
            content="Tempered glass is heat-strengthened and four times stronger.",
            metadata={"source_type": "fake", "source": "test"},
            source_id="fake::2",
        )


class ExplodingConnector(BaseConnector):
    source_type = "boom"

    def validate_config(self) -> None:
        return None

    def extract(self) -> Iterator[Document]:
        yield Document(content="ok one", metadata={"source_type": "boom"}, source_id="b::1")
        raise RuntimeError("synthetic source failure")


def _agent(chunk_size=100, chunk_overlap=20, batch_size=5):
    fake_db = MagicMock()
    fake_db.add_documents.return_value = True
    return IngestionAgent(
        vector_db=fake_db,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        batch_size=batch_size,
    ), fake_db


def test_ingestion_chunks_and_writes():
    agent, fake_db = _agent()
    report = agent.ingest(FakeConnector({}))

    assert report.documents_read == 2
    assert report.chunks_written > 0
    assert report.documents_skipped == 0
    assert fake_db.add_documents.called
    print(
        f"  [OK] IngestionAgent: read={report.documents_read} "
        f"chunks={report.chunks_written}"
    )


def test_chunking_short_doc_one_chunk():
    agent, _ = _agent(chunk_size=1000, chunk_overlap=50)
    chunks = agent._chunk("Short doc.")
    assert chunks == ["Short doc."]
    print("  [OK] Short documents become a single chunk")


def test_chunking_empty():
    agent, _ = _agent()
    assert agent._chunk("") == []
    assert agent._chunk("   ") == []
    print("  [OK] Empty / whitespace text yields no chunks")


def test_chunking_respects_size():
    agent, _ = _agent(chunk_size=120, chunk_overlap=20)
    text = (
        "Sentence one. Sentence two is a bit longer than the first. "
        "Sentence three keeps going. Sentence four wraps it up."
    ) * 4
    chunks = agent._chunk(text)
    assert len(chunks) >= 2
    for c in chunks:
        assert len(c) <= 120, f"chunk exceeds size: {len(c)}"
    print(f"  [OK] Chunker respects chunk_size (produced {len(chunks)} chunks)")


def test_invalid_chunk_config():
    fake_db = MagicMock()
    for kwargs in (
        {"chunk_size": 0},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"chunk_size": 100, "chunk_overlap": -1},
        {"batch_size": 0},
    ):
        try:
            IngestionAgent(vector_db=fake_db, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} should have raised ValueError")
    print("  [OK] Invalid config raises ValueError")


def test_extract_failure_recorded():
    agent, _ = _agent()
    report = agent.ingest(ExplodingConnector({}))
    assert report.documents_read == 1
    assert any("synthetic source failure" in e for e in report.errors)
    print("  [OK] Extract-time exceptions are recorded in report.errors")


def test_chunk_ids_are_unique():
    agent, fake_db = _agent(chunk_size=80, chunk_overlap=10, batch_size=64)
    agent.ingest(FakeConnector({}))
    all_ids = []
    for call in fake_db.add_documents.call_args_list:
        all_ids.extend(call.kwargs.get("ids") or call.args[2])
    assert len(all_ids) == len(set(all_ids)), "chunk IDs must be unique"
    print(f"  [OK] Chunk IDs are unique ({len(all_ids)} chunks)")


if __name__ == "__main__":
    print("=" * 60)
    print("Testing IngestionAgent")
    print("=" * 60)

    tests = [
        test_ingestion_chunks_and_writes,
        test_chunking_short_doc_one_chunk,
        test_chunking_empty,
        test_chunking_respects_size,
        test_invalid_chunk_config,
        test_extract_failure_recorded,
        test_chunk_ids_are_unique,
    ]

    failures = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            print(f"  [FAIL] {t.__name__}: {e}")
            failures += 1
        except Exception as e:
            print(f"  [FAIL] {t.__name__} raised {type(e).__name__}: {e}")
            failures += 1

    print("=" * 60)
    if failures:
        print(f"FAILED: {failures} of {len(tests)} test(s) failed")
        sys.exit(1)
    print(f"All {len(tests)} tests passed")
