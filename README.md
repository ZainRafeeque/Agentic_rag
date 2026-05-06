# Agentic RAG System

A multi-agent retrieval-augmented generation system that ingests data from many
sources (local files, SQL databases, REST APIs, Google Drive), embeds it into
a ChromaDB vector store, and answers queries via a 4-agent pipeline:
**Router → Planner → Executor → Synthesizer**.

---

## Architecture

```
┌──────────────┐
│  user query  │
└──────┬───────┘
       ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│    Router    │───▶│   Planner    │───▶│   Executor   │───▶│ Synthesizer  │
│              │    │              │    │              │    │              │
│ intent       │    │ query        │    │ runs each    │    │ composes     │
│ classify  +  │    │ decomposition│    │ step against │    │ final answer │
│ source pick  │    │ (rule + LLM) │    │ tools        │    │ from results │
└──────────────┘    └──────────────┘    └──────┬───────┘    └──────────────┘
                                               │
                                               ▼
                                       ┌──────────────┐
                                       │  Retriever   │
                                       │  + VectorDB  │
                                       │  (ChromaDB)  │
                                       └──────▲───────┘
                                              │
                  ┌───────────────────────────┴───────────────────────────┐
                  │                  IngestionAgent                       │
                  │  extract → chunk (sentence-aware) → embed → store     │
                  └───────────────────────────┬───────────────────────────┘
                                              │
              ┌─────────────┬─────────────────┼─────────────────┬─────────────┐
              ▼             ▼                 ▼                 ▼             ▼
       ┌────────────┐ ┌────────────┐ ┌────────────────┐ ┌────────────┐ ┌──────────┐
       │ LocalFile  │ │  Postgres  │ │     MySQL      │ │    REST    │ │  Google  │
       │ Connector  │ │  Connector │ │   Connector    │ │  Connector │ │  Drive   │
       │ pdf/docx/  │ │            │ │                │ │  JSON APIs │ │          │
       │  txt/csv   │ │            │ │                │ │            │ │          │
       └────────────┘ └────────────┘ └────────────────┘ └────────────┘ └──────────┘
                              ConnectorFactory  (source_type → class)
```

## Quick start

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The base RAG runtime needs `chromadb`, `sentence-transformers`, `ollama`,
`fastapi`, `uvicorn`, `python-dotenv`. The remaining packages are only loaded
when you actually use the matching connector.

## Ingestion — multi-source

Every connector subclasses `BaseConnector` and yields `Document` objects.
The `ConnectorFactory` resolves a `source_type` string to its class so config
can drive what gets ingested:

```python
from src.data_sources import ConnectorFactory
from src.agents.ingestion_agent import IngestionAgent

agent = IngestionAgent()                          # uses default VectorDB

# 1. Local files (recursive walk over PDFs / DOCX / TXT / CSV)
agent.ingest(ConnectorFactory.create("local_file", {
    "directory": "./data/documents",
    "recursive": True,
}))

# 2. A Postgres query
agent.ingest(ConnectorFactory.create("postgres", {
    "host": "localhost", "database": "products", "user": "...", "password": "...",
    "query": "SELECT id, name, description FROM products",
    "id_column": "id",
    "content_columns": ["name", "description"],
}))

# 3. A MySQL query
agent.ingest(ConnectorFactory.create("mysql", {
    "host": "localhost", "database": "kb", "user": "...", "password": "...",
    "query": "SELECT id, title, body FROM articles",
    "id_column": "id",
}))

# 4. A REST API
agent.ingest(ConnectorFactory.create("rest", {
    "url": "https://api.example.com/v1/articles",
    "headers": {"Authorization": "Bearer ..."},
    "records_path": "data.items",
    "id_field": "id",
    "content_fields": ["title", "body"],
}))

# 5. A Google Drive folder
agent.ingest(ConnectorFactory.create("google_drive", {
    "credentials_path": "/path/to/service-account.json",
    "folder_id": "1AbC...XyZ",
    "recursive": True,
}))
```

`IngestionAgent` returns an `IngestionReport` per call:

```python
report = agent.ingest(connector)
print(report.to_dict())
# {'source_type': 'local_file',
#  'documents_read': 42,
#  'chunks_written': 318,
#  'documents_skipped': 1,
#  'errors': []}
```

### Writing a custom connector

```python
from src.data_sources import BaseConnector, ConnectorFactory, Document

class S3Connector(BaseConnector):
    source_type = "s3"

    def validate_config(self):
        if not self.config.get("bucket"):
            raise ValueError("S3Connector requires 'bucket'")

    def extract(self):
        # ... pull objects from S3 ...
        yield Document(
            content="...",
            metadata={"source_type": self.source_type, "source": "s3://..."},
            source_id="s3::object-key",
        )

ConnectorFactory.register("s3", S3Connector)
```

## Project layout

```
Agentic_rag/
├── src/
│   ├── agents/
│   │   ├── router_agent.py        # intent classification + source routing
│   │   ├── planner_agent.py       # query decomposition (rule + LLM)
│   │   ├── executor_agent.py      # runs plan steps via tools
│   │   ├── synthesizer_agent.py   # composes the final answer
│   │   └── ingestion_agent.py     # extract → chunk → embed → store
│   ├── data_sources/
│   │   ├── base.py                # BaseConnector + Document
│   │   ├── connector_factory.py   # registry / factory
│   │   ├── local_file_connector.py
│   │   ├── postgres_connector.py
│   │   ├── mysql_connector.py
│   │   ├── rest_connector.py
│   │   ├── google_drive_connector.py
│   │   └── vector_db.py           # ChromaDB wrapper
│   ├── rag/
│   │   ├── retriever.py           # preprocessing + relevance filter
│   │   └── rag_engine.py          # main orchestrator
│   ├── llm/
│   │   └── ollama_llm.py          # local LLM wrapper
│   └── api/                       # FastAPI app
├── tests/
│   ├── test_connectors.py
│   └── test_ingestion.py
├── data/documents/                # local docs to ingest
├── requirements.txt
└── README.md
```

## Tests

```bash
python tests/test_connectors.py   # ConnectorFactory + LocalFileConnector
python tests/test_ingestion.py    # IngestionAgent (mocks VectorDB; no chromadb required)
```

The connector tests run without any DB / cloud credentials. The ingestion test
mocks the vector store so it doesn't require chromadb either — only the ingest
agent's chunking + batching logic is exercised.

## Notes

- **Heavy parsers are lazy-imported.** `pypdf`, `python-docx`, `psycopg2`,
  `pymysql`, `requests`, and the Google client are only imported when the
  matching connector method actually runs, so a missing dep produces a clear
  `ImportError` from the connector that needs it (rather than failing at
  package load).
- **Chunking is sentence-aware** with a configurable `chunk_size` (default
  800 chars) and `chunk_overlap` (default 100 chars). Sentences longer than
  `chunk_size` are hard-split.
- **Vector store IDs** are `{document.source_id}::c{chunk_index}`, so
  re-running ingestion against the same source upserts deterministically.
