"""Tests for ConnectorFactory and LocalFileConnector."""

import csv
import os
import sys
import tempfile
from pathlib import Path

# Make `src` importable
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.data_sources.base import Document  # noqa: E402
from src.data_sources.connector_factory import ConnectorFactory  # noqa: E402
from src.data_sources.local_file_connector import LocalFileConnector  # noqa: E402


def test_factory_lists_builtins():
    sources = ConnectorFactory.list_sources()
    for required in ("local_file", "postgres", "mysql", "rest", "google_drive"):
        assert required in sources, f"missing: {required}"
    print(f"  [OK] Factory exposes {len(sources)} connectors: {sources}")


def test_factory_unknown_source_raises():
    try:
        ConnectorFactory.create("nope", {})
    except ValueError as exc:
        assert "Unknown source_type" in str(exc)
        print("  [OK] Unknown source_type raises ValueError")
        return
    raise AssertionError("ConnectorFactory.create('nope') should have raised")


def test_local_file_txt():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "hello.txt"
        p.write_text(
            "Glass annealing relaxes internal stresses.", encoding="utf-8"
        )
        connector = ConnectorFactory.create("local_file", {"directory": d})
        docs = list(connector.extract())
    assert len(docs) == 1, f"expected 1 doc, got {len(docs)}"
    assert "annealing" in docs[0].content
    assert docs[0].metadata["file_type"] == "txt"
    assert docs[0].metadata["source_type"] == "local_file"
    print("  [OK] LocalFileConnector reads TXT")


def test_local_file_csv_one_doc_per_row():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "rows.csv"
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["product", "thickness"])
            w.writeheader()
            w.writerow({"product": "tempered", "thickness": "10mm"})
            w.writerow({"product": "laminated", "thickness": "8mm"})
        connector = ConnectorFactory.create("local_file", {"directory": d})
        docs = list(connector.extract())
    assert len(docs) == 2, f"expected 2 rows, got {len(docs)}"
    assert "tempered" in docs[0].content
    assert docs[0].metadata["file_type"] == "csv"
    assert docs[0].metadata["row"] == 1
    print("  [OK] LocalFileConnector reads CSV (one Document per row)")


def test_local_file_extension_filter():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "a.txt").write_text("keep me", encoding="utf-8")
        (Path(d) / "b.csv").write_text("col\nval", encoding="utf-8")
        connector = LocalFileConnector(
            {"directory": d, "extensions": [".txt"]}
        )
        docs = list(connector.extract())
    assert len(docs) == 1
    assert docs[0].metadata["file_type"] == "txt"
    print("  [OK] LocalFileConnector filters by extensions")


def test_local_file_requires_path():
    try:
        LocalFileConnector({})
    except ValueError as exc:
        assert "paths" in str(exc) or "directory" in str(exc)
        print("  [OK] LocalFileConnector validates config")
        return
    raise AssertionError("LocalFileConnector({}) should have raised ValueError")


def test_document_validation():
    try:
        Document(content="")
    except ValueError:
        print("  [OK] Document rejects empty content")
        return
    raise AssertionError("Document(content='') should have raised")


def test_factory_register_custom_connector():
    from src.data_sources.base import BaseConnector

    class DummyConnector(BaseConnector):
        source_type = "dummy"

        def extract(self):
            yield Document(content="hello", metadata={"source_type": "dummy"})

    ConnectorFactory.register("dummy", DummyConnector)
    connector = ConnectorFactory.create("dummy", {})
    docs = connector.extract_all()
    assert len(docs) == 1
    print("  [OK] Custom connector registers and instantiates")


if __name__ == "__main__":
    print("=" * 60)
    print("Testing ConnectorFactory + LocalFileConnector")
    print("=" * 60)

    tests = [
        test_factory_lists_builtins,
        test_factory_unknown_source_raises,
        test_local_file_txt,
        test_local_file_csv_one_doc_per_row,
        test_local_file_extension_filter,
        test_local_file_requires_path,
        test_document_validation,
        test_factory_register_custom_connector,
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
