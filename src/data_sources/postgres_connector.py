"""
PostgresConnector — extracts rows from a PostgreSQL database as Documents.

Each row becomes one Document. content is a "key: value" rendering of the
selected columns; metadata records source + row index. Useful for indexing
structured tables (products, articles, tickets) into the vector DB
alongside unstructured documents from other connectors.

Config keys:
  dsn              (str, optional)        — postgresql://user:pass@host:port/db
                                            (or supply host/port/database/user/password)
  host             (str, optional)        — DB host
  port             (int, optional)        — DB port (default 5432)
  database         (str, optional)        — DB name
  user             (str, optional)        — DB user
  password         (str, optional)        — DB password
  query            (str, required)        — SELECT statement to run
  content_columns  (list[str], optional)  — columns to concatenate into Document.content
                                            (default: all returned columns)
  id_column        (str, optional)        — column whose value becomes Document.source_id
"""

from typing import Any, Iterator, List, Optional

from src.data_sources.base import BaseConnector, Document


class PostgresConnector(BaseConnector):
    source_type = "postgres"

    def validate_config(self) -> None:
        if not self.config.get("query"):
            raise ValueError("PostgresConnector requires 'query' in config")
        if not self.config.get("dsn"):
            if not self.config.get("host") or not self.config.get("database"):
                raise ValueError(
                    "PostgresConnector requires either 'dsn' or "
                    "both 'host' and 'database' in config"
                )

    def _connect(self):
        try:
            import psycopg2
            import psycopg2.extras
        except ImportError as exc:
            raise ImportError(
                "psycopg2-binary is required for PostgresConnector. "
                "Install with: pip install psycopg2-binary"
            ) from exc

        dsn = self.config.get("dsn")
        if dsn:
            conn = psycopg2.connect(dsn)
        else:
            conn = psycopg2.connect(
                host=self.config["host"],
                port=int(self.config.get("port", 5432)),
                dbname=self.config["database"],
                user=self.config.get("user"),
                password=self.config.get("password"),
            )
        return conn, psycopg2.extras

    def extract(self) -> Iterator[Document]:
        conn, extras = self._connect()
        try:
            with conn.cursor(cursor_factory=extras.RealDictCursor) as cur:
                cur.execute(self.config["query"])
                content_cols: Optional[List[str]] = self.config.get("content_columns")
                id_col: Optional[str] = self.config.get("id_column")

                for i, row in enumerate(cur, start=1):
                    cols = content_cols or list(row.keys())
                    content = "\n".join(
                        f"{k}: {row[k]}"
                        for k in cols
                        if row.get(k) not in (None, "")
                    )
                    if not content.strip():
                        continue

                    sid = (
                        str(row[id_col])
                        if id_col and row.get(id_col) is not None
                        else f"pg::{i}"
                    )
                    yield Document(
                        content=content,
                        metadata={
                            "source_type": self.source_type,
                            "source": "postgres",
                            "database": self.config.get("database", "<dsn>"),
                            "row_index": i,
                            "columns": list(row.keys()),
                        },
                        source_id=sid,
                    )
        finally:
            conn.close()
