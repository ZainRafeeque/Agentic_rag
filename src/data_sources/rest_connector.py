"""
RESTConnector — fetches JSON from a REST API and converts records to Documents.

Useful for indexing knowledge from internal services, CMS APIs, public
catalogues, etc. The connector navigates to a list inside the JSON response
(via dot-path) and emits one Document per record.

Config keys:
  url             (str, required)        — endpoint URL
  method          (str, optional)        — HTTP method (default 'GET')
  headers         (dict, optional)       — request headers (e.g., for auth)
  params          (dict, optional)       — query string params
  json            (dict, optional)       — JSON body for POST / PUT
  records_path    (str, optional)        — dot-path to the list of records inside
                                           the response (e.g., 'data.items').
                                           Default: response root
  content_fields  (list[str], optional)  — fields to concatenate into Document.content
                                           (default: all fields in the record)
  id_field        (str, optional)        — field whose value becomes Document.source_id
  timeout         (int, optional)        — request timeout in seconds (default 30)
"""

from typing import Any, Iterator, List, Optional

from src.data_sources.base import BaseConnector, Document


class RESTConnector(BaseConnector):
    source_type = "rest"

    def validate_config(self) -> None:
        if not self.config.get("url"):
            raise ValueError("RESTConnector requires 'url' in config")

    def extract(self) -> Iterator[Document]:
        try:
            import requests
        except ImportError as exc:
            raise ImportError(
                "requests is required for RESTConnector. "
                "Install with: pip install requests"
            ) from exc

        method = self.config.get("method", "GET").upper()
        response = requests.request(
            method=method,
            url=self.config["url"],
            headers=self.config.get("headers") or {},
            params=self.config.get("params") or {},
            json=self.config.get("json"),
            timeout=int(self.config.get("timeout", 30)),
        )
        response.raise_for_status()
        payload = response.json()

        records = self._navigate(payload, self.config.get("records_path"))
        if isinstance(records, dict):
            records = [records]
        if not isinstance(records, list):
            raise ValueError(
                f"Expected list or dict at records_path "
                f"'{self.config.get('records_path')}', got {type(records).__name__}"
            )

        content_fields: Optional[List[str]] = self.config.get("content_fields")
        id_field: Optional[str] = self.config.get("id_field")

        for i, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                continue
            fields = content_fields or list(record.keys())
            content = "\n".join(
                f"{k}: {record[k]}"
                for k in fields
                if record.get(k) not in (None, "")
            )
            if not content.strip():
                continue

            raw_sid = record.get(id_field) if id_field else None
            sid = str(raw_sid) if raw_sid is not None else f"rest::{i}"
            yield Document(
                content=content,
                metadata={
                    "source_type": self.source_type,
                    "source": self.config["url"],
                    "method": method,
                    "record_index": i,
                },
                source_id=sid,
            )

    @staticmethod
    def _navigate(payload: Any, path: Optional[str]) -> Any:
        if not path:
            return payload
        node = payload
        for key in path.split("."):
            if isinstance(node, dict):
                node = node.get(key)
            else:
                return None
        return node
