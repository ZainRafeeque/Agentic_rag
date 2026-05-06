"""
MySQLConnector — extracts rows from a MySQL database as Documents.

Each row becomes one Document. content is a "key: value" rendering of the
selected columns; metadata records source + row index.

Config keys:
  host             (str, required)        — DB host
  port             (int, optional)        — DB port (default 3306)
  database         (str, required)        — DB name
  user             (str, optional)        — DB user
  password         (str, optional)        — DB password
  query            (str, required)        — SELECT statement to run
  content_columns  (list[str], optional)  — columns to concatenate into Document.content
                                            (default: all returned columns)
  id_column        (str, optional)        — column whose value becomes Document.source_id
"""

from typing import Iterator, List, Optional

from src.data_sources.base import BaseConnector, Document


class MySQLConnector(BaseConnector):
    source_type = "mysql"

    def validate_config(self) -> None:
        for required in ("host", "database", "query"):
            if not self.config.get(required):
                raise ValueError(f"MySQLConnector requires '{required}' in config")

    def _connect(self):
        try:
            import pymysql
            import pymysql.cursors
        except ImportError as exc:
            raise ImportError(
                "pymysql is required for MySQLConnector. "
                "Install with: pip install pymysql"
            ) from exc

        return pymysql.connect(
            host=self.config["host"],
            port=int(self.config.get("port", 3306)),
            database=self.config["database"],
            user=self.config.get("user"),
            password=self.config.get("password"),
            cursorclass=pymysql.cursors.DictCursor,
            charset="utf8mb4",
        )

    def extract(self) -> Iterator[Document]:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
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
                        else f"mysql::{i}"
                    )
                    yield Document(
                        content=content,
                        metadata={
                            "source_type": self.source_type,
                            "source": "mysql",
                            "database": self.config["database"],
                            "row_index": i,
                            "columns": list(row.keys()),
                        },
                        source_id=sid,
                    )
        finally:
            conn.close()
