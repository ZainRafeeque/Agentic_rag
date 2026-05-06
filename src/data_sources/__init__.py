"""
Data source connectors.

Public API:
  Document, BaseConnector       — write your own connector by subclassing
  ConnectorFactory              — register / create connectors by source_type
  LocalFileConnector            — PDF, DOCX, TXT, CSV from disk
  PostgresConnector             — rows from a PostgreSQL query
  MySQLConnector                — rows from a MySQL query
  RESTConnector                 — records from a JSON REST endpoint
  GoogleDriveConnector          — files from a Drive folder (service account)

Importing this package registers all built-in connectors with
ConnectorFactory so subsequent ConnectorFactory.create(source_type, config)
calls resolve them.
"""

from src.data_sources.base import BaseConnector, Document
from src.data_sources.connector_factory import ConnectorFactory
from src.data_sources.google_drive_connector import GoogleDriveConnector
from src.data_sources.local_file_connector import LocalFileConnector
from src.data_sources.mysql_connector import MySQLConnector
from src.data_sources.postgres_connector import PostgresConnector
from src.data_sources.rest_connector import RESTConnector

__all__ = [
    "BaseConnector",
    "ConnectorFactory",
    "Document",
    "GoogleDriveConnector",
    "LocalFileConnector",
    "MySQLConnector",
    "PostgresConnector",
    "RESTConnector",
]
