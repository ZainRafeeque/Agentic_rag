"""
Ingestion Agent

Main orchestrator for data ingestion pipeline.
Handles data extraction, chunking, embedding, and storage.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorizationStrategy(Enum):
    """Vectorization strategies"""
    PRE_VECTORIZE = "pre-vectorize"  # Vectorize all data immediately
    ON_DEMAND = "on-demand"          # Vectorize only when queried
    HYBRID = "hybrid"                # Mix of both


@dataclass
class IngestionResult:
    """Result of an ingestion operation"""
    success: bool
    source_id: str
    chunks_created: int
    vectors_created: int
    duration: float
    error: Optional[str] = None
    
    def __repr__(self):
        status = "✅ SUCCESS" if self.success else "❌ FAILED"
        if self.success:
            return f"IngestionResult({status}, source={self.source_id}, chunks={self.chunks_created}, vectors={self.vectors_created}, duration={self.duration:.1f}s)"
        else:
            return f"IngestionResult({status}, source={self.source_id}, error={self.error})"


class IngestionAgent:
    """
    Main agent for data ingestion
    
    Orchestrates the complete ingestion pipeline:
    1. Extract data from source
    2. Chunk text into manageable pieces
    3. Generate embeddings
    4. Store in vector database
    """
    
    def __init__(
        self,
        vector_db,
        embedder,
        chunker,
        batch_size: int = 100
    ):
        """
        Initialize ingestion agent
        
        Args:
            vector_db: Vector database instance (ChromaDB collection)
            embedder: Embedding function
            chunker: Text chunker instance
            batch_size: Batch size for embedding and storage
        """
        self.vector_db = vector_db
        self.embedder = embedder
        self.chunker = chunker
        self.batch_size = batch_size
        
        logger.info("🤖 Ingestion Agent initialized")
    
    def ingest_from_connector(
        self,
        connector,
        source_config: Dict[str, Any],
        strategy: VectorizationStrategy = VectorizationStrategy.PRE_VECTORIZE
    ) -> IngestionResult:
        """
        Ingest data from a connector
        
        Args:
            connector: Data source connector
            source_config: Source configuration
            strategy: Vectorization strategy
        
        Returns:
            IngestionResult
        """
        start_time = time.time()
        source_id = source_config.get('id', 'unknown')
        
        logger.info(f"📥 Starting ingestion from {source_id} (strategy: {strategy.value})")
        
        try:
            # Extract data
            data = connector.extract(source_config)
            
            if not data:
                logger.warning(f"⚠️  No data extracted from {source_id}")
                return IngestionResult(
                    success=True,
                    source_id=source_id,
                    chunks_created=0,
                    vectors_created=0,
                    duration=time.time() - start_time,
                    error="No data extracted"
                )
            
            logger.info(f"📊 Extracted {len(data)} items from {source_id}")
            
            # Process based on strategy
            if strategy == VectorizationStrategy.PRE_VECTORIZE:
                result = self._pre_vectorize(data, source_id)
            elif strategy == VectorizationStrategy.ON_DEMAND:
                result = self._on_demand(data, source_id)
            elif strategy == VectorizationStrategy.HYBRID:
                result = self._hybrid(data, source_id)
            else:
                raise ValueError(f"Unknown strategy: {strategy}")
            
            duration = time.time() - start_time
            logger.info(f"✅ Ingestion complete: {result['chunks']} chunks, {result['vectors']} vectors in {duration:.1f}s")
            
            return IngestionResult(
                success=True,
                source_id=source_id,
                chunks_created=result['chunks'],
                vectors_created=result['vectors'],
                duration=duration
            )
            
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"❌ Ingestion failed: {str(e)}")
            return IngestionResult(
                success=False,
                source_id=source_id,
                chunks_created=0,
                vectors_created=0,
                duration=duration,
                error=str(e)
            )
    
    def _pre_vectorize(self, data: List[Dict[str, Any]], source_id: str) -> Dict[str, int]:
        """
        Pre-vectorize strategy: Vectorize all data immediately
        
        Args:
            data: List of data items
            source_id: Source identifier
        
        Returns:
            Dictionary with counts
        """
        logger.info(f"🔄 Pre-vectorizing {len(data)} items...")
        
        all_chunks = []
        
        # Chunk all data
        for item in data:
            content = self._extract_content(item)
            if not content:
                continue
            
            metadata = self._build_metadata(item, source_id)
            chunks = self.chunker.chunk(content, metadata)
            all_chunks.extend(chunks)
        
        logger.info(f"✂️  Created {len(all_chunks)} chunks")
        
        # Embed and store in batches
        vectors_created = 0
        for i in range(0, len(all_chunks), self.batch_size):
            batch = all_chunks[i:i + self.batch_size]
            vectors_created += self._embed_and_store(batch)
        
        return {
            'chunks': len(all_chunks),
            'vectors': vectors_created
        }
    
    def _on_demand(self, data: List[Dict[str, Any]], source_id: str) -> Dict[str, int]:
        """
        On-demand strategy: Store metadata only, vectorize when queried
        
        Args:
            data: List of data items
            source_id: Source identifier
        
        Returns:
            Dictionary with counts
        """
        logger.info(f"💾 Storing metadata for {len(data)} items (on-demand vectorization)...")
        
        # For on-demand, we just store the raw data with metadata
        # Actual vectorization happens during query time
        # This is a simplified implementation
        
        return {
            'chunks': 0,
            'vectors': 0
        }
    
    def _hybrid(self, data: List[Dict[str, Any]], source_id: str) -> Dict[str, int]:
        """
        Hybrid strategy: Pre-vectorize summaries, on-demand for details
        
        Args:
            data: List of data items
            source_id: Source identifier
        
        Returns:
            Dictionary with counts
        """
        logger.info(f"🔀 Hybrid strategy for {len(data)} items...")
        
        # For hybrid, we could:
        # 1. Pre-vectorize summaries/titles
        # 2. Store full content for on-demand retrieval
        # This is a simplified implementation that just does pre-vectorize
        
        return self._pre_vectorize(data, source_id)
    
    def _extract_content(self, item: Dict[str, Any]) -> str:
        """
        Extract text content from data item
        
        Args:
            item: Data item
        
        Returns:
            Text content
        """
        # Try common content fields
        for field in ['content', 'text', 'description', 'body']:
            if field in item and item[field]:
                return str(item[field])
        
        # Fallback: concatenate all string fields
        content_parts = []
        for key, value in item.items():
            if isinstance(value, str) and value and not key.startswith('_'):
                content_parts.append(f"{key}: {value}")
        
        return '\n'.join(content_parts)
    
    def _build_metadata(self, item: Dict[str, Any], source_id: str) -> Dict[str, Any]:
        """
        Build metadata for chunk
        
        Args:
            item: Data item
            source_id: Source identifier
        
        Returns:
            Metadata dictionary
        """
        metadata = {
            'source_id': source_id,
            'item_id': item.get('id', 'unknown')
        }
        
        # Add common metadata fields
        for field in ['title', 'file_name', 'file_type', 'table', 'url']:
            if field in item:
                metadata[field] = item[field]
        
        return metadata
    
    def _embed_and_store(self, chunks: List) -> int:
        """
        Embed chunks and store in vector database
        
        Args:
            chunks: List of Chunk objects
        
        Returns:
            Number of vectors created
        """
        if not chunks:
            return 0
        
        try:
            # Extract texts
            texts = [chunk.content for chunk in chunks]
            
            # Generate embeddings
            logger.info(f"🧮 Embedding {len(texts)} chunks...")
            embeddings = self.embedder.embed_batch(texts)
            
            # Prepare data for storage
            ids = [chunk.chunk_id for chunk in chunks]
            metadatas = [chunk.metadata for chunk in chunks]
            
            # Store in vector database
            logger.info(f"💾 Storing {len(ids)} vectors...")
            self.vector_db.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=texts
            )
            
            return len(ids)
            
        except Exception as e:
            logger.error(f"❌ Embedding/storage failed: {str(e)}")
            return 0


# Example usage
if __name__ == "__main__":
    print("Ingestion Agent - Example Usage")
    print("=" * 50)
    print()
    
    # This is a simplified example
    # In real usage, you'd use your actual vector DB and embedder
    
    print("The Ingestion Agent orchestrates:")
    print("  1. Data extraction from connectors")
    print("  2. Text chunking")
    print("  3. Embedding generation")
    print("  4. Vector storage")
    print()
    print("See test_phase3_complete.py for full integration example")
