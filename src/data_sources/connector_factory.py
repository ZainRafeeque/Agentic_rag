"""
ConnectorFactory — central registry for data source connectors.

Maps source_type strings to concrete connector classes so callers can
instantiate connectors from config without importing each class:

    from src.data_sources import ConnectorFactory
    connector = ConnectorFactory.create("local_file", {"directory": "./data"})

External code can register custom connectors via ConnectorFactory.register(...).
"""

from typing import Any, Dict, List, Type

from src.data_sources.base import BaseConnector


class ConnectorFactory:
    """Factory + registry for data source connectors."""

    _registry: Dict[str, Type[BaseConnector]] = {}

    @classmethod
    def register(cls, source_type: str, connector_cls: Type[BaseConnector]) -> None:
        if not isinstance(source_type, str) or not source_type:
            raise ValueError("source_type must be a non-empty string")
        if not isinstance(connector_cls, type) or not issubclass(connector_cls, BaseConnector):
            raise TypeError(
                f"{connector_cls!r} must be a subclass of BaseConnector"
            )
        cls._registry[source_type] = connector_cls

    @classmethod
    def create(cls, source_type: str, config: Dict[str, Any]) -> BaseConnector:
        if source_type not in cls._registry:
            raise ValueError(
                f"Unknown source_type '{source_type}'. "
                f"Registered: {sorted(cls._registry)}"
            )
        return cls._registry[source_type](config)

    @classmethod
    def list_sources(cls) -> List[str]:
        return sorted(cls._registry)


def _register_builtin_connectors() -> None:
    """Register the connectors shipped in this package."""
    from src.data_sources.local_file_connector import LocalFileConnector
    from src.data_sources.postgres_connector import PostgresConnector
    from src.data_sources.mysql_connector import MySQLConnector
    from src.data_sources.rest_connector import RESTConnector
    from src.data_sources.google_drive_connector import GoogleDriveConnector

    ConnectorFactory.register("local_file", LocalFileConnector)
    ConnectorFactory.register("postgres", PostgresConnector)
    ConnectorFactory.register("mysql", MySQLConnector)
    ConnectorFactory.register("rest", RESTConnector)
    ConnectorFactory.register("google_drive", GoogleDriveConnector)


_register_builtin_connectors()
