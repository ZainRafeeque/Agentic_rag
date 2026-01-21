"""
Sentence Chunker

Intelligent chunking strategy that respects sentence boundaries.
Ensures chunks don't break in the middle of sentences.
"""

import re
import logging
from typing import List, Dict, Any

from ingestion.chunking.base_chunker import BaseChunker, Chunk

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SentenceChunker(BaseChunker):
    """
    Chunker that splits text at sentence boundaries
    
    This chunker:
    - Respects sentence boundaries (doesn't break mid-sentence)
    - Maintains context with overlap
    - Preserves paragraph structure when possible
    """
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """
        Initialize sentence chunker
        
        Args:
            chunk_size: Target size for each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
        """
        super().__init__(chunk_size, chunk_overlap)
        
        # Sentence boundary pattern (improved)
        self.sentence_pattern = re.compile(
            r'(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])\n+|(?<=\n)\n+'
        )
    
    def chunk(self, text: str, metadata: Dict[str, Any] = None) -> List[Chunk]:
        """
        Split text into chunks at sentence boundaries
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to chunks
        
        Returns:
            List of Chunk objects
        """
        if not text or not text.strip():
            logger.warning("Empty text provided for chunking")
            return []
        
        # Clean text
        text = text.strip()
        
        # Split into sentences
        sentences = self._split_sentences(text)
        
        if not sentences:
            logger.warning("No sentences found in text")
            return []
        
        # Create chunks
        chunks = self._create_chunks(sentences, metadata or {})
        
        logger.info(f"Created {len(chunks)} chunks from {len(sentences)} sentences")
        return chunks
    
    def _split_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences
        
        Args:
            text: Text to split
        
        Returns:
            List of sentences
        """
        # Split by sentence boundaries
        sentences = self.sentence_pattern.split(text)
        
        # Clean and filter
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def _create_chunks(self, sentences: List[str], metadata: Dict[str, Any]) -> List[Chunk]:
        """
        Create chunks from sentences
        
        Args:
            sentences: List of sentences
            metadata: Metadata to attach to chunks
        
        Returns:
            List of Chunk objects
        """
        chunks = []
        current_chunk = []
        current_size = 0
        chunk_index = 0
        char_position = 0
        
        source_id = metadata.get('source_id', 'unknown')
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            # Check if adding this sentence would exceed chunk size
            if current_size + sentence_size > self.chunk_size and current_chunk:
                # Create chunk from current sentences
                chunk = self._build_chunk(
                    current_chunk,
                    chunk_index,
                    source_id,
                    metadata,
                    char_position - current_size
                )
                chunks.append(chunk)
                
                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_chunk)
                current_chunk = [overlap_text] if overlap_text else []
                current_size = len(overlap_text) if overlap_text else 0
                chunk_index += 1
            
            # Add sentence to current chunk
            current_chunk.append(sentence)
            current_size += sentence_size + 1  # +1 for space
            char_position += sentence_size + 1
        
        # Add final chunk
        if current_chunk:
            chunk = self._build_chunk(
                current_chunk,
                chunk_index,
                source_id,
                metadata,
                char_position - current_size
            )
            chunks.append(chunk)
        
        return chunks
    
    def _build_chunk(
        self,
        sentences: List[str],
        chunk_index: int,
        source_id: str,
        metadata: Dict[str, Any],
        start_index: int
    ) -> Chunk:
        """
        Build a Chunk object from sentences
        
        Args:
            sentences: List of sentences for this chunk
            chunk_index: Index of this chunk
            source_id: Source document ID
            metadata: Metadata to attach
            start_index: Starting character position
        
        Returns:
            Chunk object
        """
        content = ' '.join(sentences)
        chunk_id = self._create_chunk_id(source_id, chunk_index)
        
        chunk_metadata = self._merge_metadata(metadata, {
            'chunk_index': chunk_index,
            'sentence_count': len(sentences),
            'chunk_size': len(content)
        })
        
        return Chunk(
            content=content,
            metadata=chunk_metadata,
            chunk_id=chunk_id,
            start_index=start_index,
            end_index=start_index + len(content)
        )
    
    def _get_overlap_text(self, sentences: List[str]) -> str:
        """
        Get overlap text from end of current chunk
        
        Args:
            sentences: List of sentences in current chunk
        
        Returns:
            Overlap text
        """
        if not sentences:
            return ""
        
        # Take last few sentences for overlap
        overlap_text = ""
        for sentence in reversed(sentences):
            if len(overlap_text) + len(sentence) <= self.chunk_overlap:
                overlap_text = sentence + " " + overlap_text
            else:
                break
        
        return overlap_text.strip()


# Example usage
if __name__ == "__main__":
    print("Sentence Chunker - Example Usage")
    print("=" * 50)
    print()
    
    # Example text
    text = """
    Tempered glass is a type of safety glass processed by controlled thermal or chemical treatments.
    These treatments increase its strength compared with normal glass.
    Tempering puts the outer surfaces into compression and the interior into tension.
    Such stresses cause the glass, when broken, to crumble into small granular chunks.
    The granular chunks are less likely to cause injury than the sharp, jagged shards of normal glass.
    """
    
    # Create chunker
    chunker = SentenceChunker(chunk_size=150, chunk_overlap=30)
    
    # Create chunks
    metadata = {
        'source_id': 'tempered_glass_doc',
        'source_type': 'document',
        'title': 'Tempered Glass Information'
    }
    
    chunks = chunker.chunk(text, metadata)
    
    # Display results
    print(f"Created {len(chunks)} chunks:")
    print()
    
    for i, chunk in enumerate(chunks, 1):
        print(f"Chunk {i}:")
        print(f"  ID: {chunk.chunk_id}")
        print(f"  Size: {len(chunk.content)} characters")
        print(f"  Position: {chunk.start_index}-{chunk.end_index}")
        print(f"  Content: {chunk.content[:100]}...")
        print(f"  Metadata: {chunk.metadata}")
        print()
