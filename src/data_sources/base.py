"""
Base types for data source connectors.

Defines the Document data structure and the BaseConnector abstract class.
Every connector subclasses BaseConnector and yields Document objects with
a consistent shape so the IngestionAgent can chunk + embed + store them.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional


@dataclass
class Document:
    """A single document extracted from a data source."""
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    source_id: Optional[str] = None  # stable id used to dedupe / upsert

    def __post_init__(self):
        if not isinstance(self.content, str):
            raise TypeError("Document.content must be a string")
        if not self.content.strip():
            raise ValueError("Document.content cannot be empty")


class BaseConnector(ABC):
    """
    Abstract base class for all data source connectors.

    Each connector knows how to talk to one type of source (local files,
    Postgres, REST API, etc.) and yields Document objects so the
    IngestionAgent can chunk + embed + store them in the vector DB.
    """

    source_type: str = "base"  # override in subclasses

    def __init__(self, config: Dict[str, Any]):
        self.config = config or {}
        self.validate_config()

    def validate_config(self) -> None:
        """Validate connector config — raise ValueError if invalid."""
        return None

    @abstractmethod
    def extract(self) -> Iterator[Document]:
        """
        Yield Document objects from the configured source.

        Implementations should:
          - Be iterators (use yield) so large sources don't load fully into RAM
          - Set Document.metadata['source_type'] to self.source_type
          - Set Document.metadata['source'] to a human-readable identifier
        """
        ...

    def extract_all(self) -> List[Document]:
        """Materialize all documents into a list (convenience)."""
        return list(self.extract())
