"""
Base Chunker

Abstract base class for all text chunking strategies.
Defines the interface that all chunkers must implement.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any
from dataclasses import dataclass


@dataclass
class Chunk:
    """
    Represents a chunk of text with metadata
    
    Attributes:
        content: The text content of the chunk
        metadata: Dictionary containing metadata about the chunk
        chunk_id: Unique identifier for this chunk
        start_index: Starting character index in original text
        end_index: Ending character index in original text
    """
    content: str
    metadata: Dict[str, Any]
    chunk_id: str = ""
    start_index: int = 0
    end_index: int = 0
    
    def __repr__(self):
        return f"Chunk(id={self.chunk_id}, length={len(self.content)}, start={self.start_index})"


class BaseChunker(ABC):
    """
    Abstract base class for text chunking strategies
    
    All chunker implementations must inherit from this class
    and implement the chunk() method.
    """
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """
        Initialize chunker with size and overlap parameters
        
        Args:
            chunk_size: Target size for each chunk (in characters or tokens)
            chunk_overlap: Number of characters/tokens to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    @abstractmethod
    def chunk(self, text: str, metadata: Dict[str, Any] = None) -> List[Chunk]:
        """
        Split text into chunks
        
        Args:
            text: The text to be chunked
            metadata: Optional metadata to attach to each chunk
        
        Returns:
            List of Chunk objects
        """
        pass
    
    def _create_chunk_id(self, source_id: str, chunk_index: int) -> str:
        """
        Create a unique chunk ID
        
        Args:
            source_id: Identifier of the source document
            chunk_index: Index of this chunk in the sequence
        
        Returns:
            Unique chunk ID string
        """
        return f"{source_id}_chunk_{chunk_index}"
    
    def _merge_metadata(self, base_metadata: Dict[str, Any], chunk_metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge base metadata with chunk-specific metadata
        
        Args:
            base_metadata: Metadata from the source document
            chunk_metadata: Metadata specific to this chunk
        
        Returns:
            Merged metadata dictionary
        """
        merged = base_metadata.copy() if base_metadata else {}
        if chunk_metadata:
            merged.update(chunk_metadata)
        return merged




# ============================================================================
# FACTORY PATTERN FOR CREATING CHUNKERS
# ============================================================================

class ChunkerFactory:
    """
    Factory class for creating chunker instances.
    
    Usage:
        # Register a chunker
        ChunkerFactory.register("sentence", SentenceChunker)
        
        # Create a chunker
        config = {"type": "sentence", "chunk_size": 500}
        chunker = ChunkerFactory.create(config)
    """
    
    _registry = {}
    
    @classmethod
    def register(cls, chunker_type, chunker_class):
        """Register a chunker type."""
        cls._registry[chunker_type] = chunker_class
        print(f"Registered chunker: {chunker_type}")
    
    @classmethod
    def create(cls, config):
        """Create a chunker from config."""
        chunker_type = config.get("type")
        chunk_size = config.get("chunk_size", 1000)
        chunk_overlap = config.get("chunk_overlap", 200)
        
        if chunker_type not in cls._registry:
            raise ValueError(f"Unknown chunker type: {chunker_type}")
        
        return cls._registry[chunker_type](
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
