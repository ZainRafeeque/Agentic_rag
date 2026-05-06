"""
GoogleDriveConnector — fetches files from a Google Drive folder as Documents.

Uses a Google service account so the connector can run headlessly. Lists
files in the configured folder, downloads each, and dispatches by MIME type:

  - Google Docs / plain text / CSV   →  exported / read directly as text
  - PDF / DOCX                       →  parsed via LocalFileConnector

Service-account auth (recommended for batch ingestion):
  1. Create a service account in Google Cloud Console
  2. Enable the Drive API for the project
  3. Share the target Drive folder with the service account's email
  4. Download the JSON key and point credentials_path at it

Config keys:
  credentials_path  (str, required)        — path to service account JSON key
  folder_id         (str, required)        — Drive folder ID (from the URL)
  recursive         (bool, optional)       — walk subfolders (default False)
  mime_types        (list[str], optional)  — restrict to these MIME types
"""

import io
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.data_sources.base import BaseConnector, Document


GDOC_MIME = "application/vnd.google-apps.document"
GFOLDER_MIME = "application/vnd.google-apps.folder"
PDF_MIME = "application/pdf"
DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
TEXT_MIME = "text/plain"
CSV_MIME = "text/csv"


class GoogleDriveConnector(BaseConnector):
    source_type = "google_drive"

    def validate_config(self) -> None:
        if not self.config.get("credentials_path"):
            raise ValueError(
                "GoogleDriveConnector requires 'credentials_path' in config"
            )
        if not self.config.get("folder_id"):
            raise ValueError(
                "GoogleDriveConnector requires 'folder_id' in config"
            )
        if not Path(self.config["credentials_path"]).exists():
            raise FileNotFoundError(
                f"credentials_path not found: {self.config['credentials_path']}"
            )

    def _drive_service(self):
        try:
            from google.oauth2 import service_account
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise ImportError(
                "google-api-python-client and google-auth are required. "
                "Install with: pip install google-api-python-client google-auth"
            ) from exc

        scopes = ["https://www.googleapis.com/auth/drive.readonly"]
        creds = service_account.Credentials.from_service_account_file(
            self.config["credentials_path"], scopes=scopes
        )
        return build("drive", "v3", credentials=creds, cache_discovery=False)

    def _list_files(
        self, service, folder_id: str, recursive: bool
    ) -> Iterator[Dict[str, Any]]:
        page_token = None
        while True:
            response = (
                service.files()
                .list(
                    q=f"'{folder_id}' in parents and trashed = false",
                    fields=(
                        "nextPageToken, "
                        "files(id, name, mimeType, parents, modifiedTime, size)"
                    ),
                    pageToken=page_token,
                    pageSize=100,
                )
                .execute()
            )

            for f in response.get("files", []):
                if f["mimeType"] == GFOLDER_MIME:
                    if recursive:
                        yield from self._list_files(
                            service, f["id"], recursive=True
                        )
                else:
                    yield f

            page_token = response.get("nextPageToken")
            if not page_token:
                break

    @staticmethod
    def _download_text(service, file_id: str, mime_type: str) -> str:
        from googleapiclient.http import MediaIoBaseDownload

        if mime_type == GDOC_MIME:
            request = service.files().export_media(
                fileId=file_id, mimeType="text/plain"
            )
        else:
            request = service.files().get_media(fileId=file_id)

        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buf.getvalue().decode("utf-8", errors="replace")

    @staticmethod
    def _download_binary(service, file_id: str) -> bytes:
        from googleapiclient.http import MediaIoBaseDownload

        request = service.files().get_media(fileId=file_id)
        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buf.getvalue()

    def extract(self) -> Iterator[Document]:
        service = self._drive_service()
        recursive = bool(self.config.get("recursive", False))
        allowed: Optional[List[str]] = self.config.get("mime_types")

        for f in self._list_files(
            service, self.config["folder_id"], recursive
        ):
            if allowed and f["mimeType"] not in allowed:
                continue
            try:
                yield from self._extract_file(service, f)
            except Exception as exc:
                print(
                    f"[GoogleDriveConnector] Skipping {f.get('name')}: {exc}"
                )

    def _extract_file(self, service, f: Dict[str, Any]) -> Iterator[Document]:
        mime = f["mimeType"]
        meta = {
            "source_type": self.source_type,
            "source": "google_drive",
            "file_id": f["id"],
            "filename": f["name"],
            "mime_type": mime,
            "modified_time": f.get("modifiedTime"),
        }

        if mime in (GDOC_MIME, TEXT_MIME, CSV_MIME):
            text = self._download_text(service, f["id"], mime).strip()
            if text:
                yield Document(
                    content=text,
                    metadata=meta,
                    source_id=f"gdrive::{f['id']}",
                )
            return

        if mime in (PDF_MIME, DOCX_MIME):
            data = self._download_binary(service, f["id"])
            ext = ".pdf" if mime == PDF_MIME else ".docx"
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(data)
                tmp_path = Path(tmp.name)
            try:
                from src.data_sources.local_file_connector import (
                    LocalFileConnector,
                )

                local = LocalFileConnector({"paths": [str(tmp_path)]})
                for doc in local.extract():
                    merged = dict(doc.metadata)
                    merged.update(meta)
                    merged["filename"] = f["name"]
                    yield Document(
                        content=doc.content,
                        metadata=merged,
                        source_id=f"gdrive::{f['id']}::{doc.source_id}",
                    )
            finally:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
