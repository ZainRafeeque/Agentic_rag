"""
Retriever Component for Agentic RAG System
Handles intelligent document retrieval with preprocessing, ranking, and filtering.
"""

from typing import List, Dict, Any, Optional
import re
from src.data_sources.vector_db import VectorDB


class Retriever:
    """
    Smart retriever that enhances search with preprocessing and ranking.
    Acts as an intelligent layer between agents and the vector database.
    """
    
    def __init__(
        self,
        vector_db: Optional[VectorDB] = None,
        top_k: int = 5,
        relevance_threshold: float = 0.7
    ):
        """
        Initialize the Retriever.
        
        Args:
            vector_db: Vector database instance (creates new if None)
            top_k: Number of top results to return
            relevance_threshold: Maximum distance for relevant results (0-1)
        """
        self.vector_db = vector_db or VectorDB()
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Main retrieval method with intelligent preprocessing.
        
        Args:
            query: User's search query
            top_k: Override default number of results
            filters: Metadata filters (e.g., {"type": "research_paper"})
        
        Returns:
            Dictionary with documents, distances, metadatas, and query info
        """
        # Step 1: Preprocess query
        processed_query = self.preprocess_query(query)
        
        # Step 2: Search vector DB
        k = top_k or self.top_k
        results = self.vector_db.search(
            query=processed_query,
            n_results=k * 2  # Get more results for filtering
        )
        
        # Step 3: Filter by relevance
        filtered_results = self.filter_by_relevance(results)
        
        # Step 4: Apply metadata filters if provided
        if filters:
            filtered_results = self.apply_metadata_filters(filtered_results, filters)
        
        # Step 5: Limit to top_k
        final_results = self.limit_results(filtered_results, k)
        
        # Step 6: Add retrieval metadata
        final_results['original_query'] = query
        final_results['processed_query'] = processed_query
        final_results['total_retrieved'] = len(final_results['documents'])
        
        return final_results
    
    def preprocess_query(self, query: str) -> str:
        """
        Clean and enhance the query for better retrieval.
        
        Args:
            query: Raw user query
        
        Returns:
            Processed query string
        """
        # Remove extra whitespace
        query = ' '.join(query.split())
        
        # Remove special characters (keep letters, numbers, spaces)
        query = re.sub(r'[^\w\s]', '', query)
        
        # Convert to lowercase for consistency
        query = query.lower()
        
        # Expand common abbreviations (domain-specific)
        abbreviations = {
            'temp': 'tempered',
            'lam': 'laminated',
            'mfg': 'manufacturing',
            'specs': 'specifications',
            'mm': 'millimeter',
            'sqm': 'square meter'
        }
        
        words = query.split()
        expanded_words = [abbreviations.get(word, word) for word in words]
        query = ' '.join(expanded_words)
        
        return query
    
    def filter_by_relevance(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Filter results based on relevance threshold.
        
        Args:
            results: Raw search results from vector DB
        
        Returns:
            Filtered results with only relevant documents
        """
        if not results['documents']:
            return results
        
        filtered_docs = []
        filtered_distances = []
        filtered_metadatas = []
        filtered_ids = []
        
        for doc, dist, meta, doc_id in zip(
            results['documents'],
            results['distances'],
            results['metadatas'],
            results['ids']
        ):
            # Lower distance = more relevant
            if dist <= self.relevance_threshold:
                filtered_docs.append(doc)
                filtered_distances.append(dist)
                filtered_metadatas.append(meta)
                filtered_ids.append(doc_id)
        
        return {
            'documents': filtered_docs,
            'distances': filtered_distances,
            'metadatas': filtered_metadatas,
            'ids': filtered_ids
        }
    
    def apply_metadata_filters(
        self,
        results: Dict[str, Any],
        filters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Filter results by metadata criteria.
        
        Args:
            results: Search results
            filters: Metadata filters (e.g., {"type": "research", "year": 2023})
        
        Returns:
            Filtered results matching metadata criteria
        """
        if not results['documents']:
            return results
        
        filtered_docs = []
        filtered_distances = []
        filtered_metadatas = []
        filtered_ids = []
        
        for doc, dist, meta, doc_id in zip(
            results['documents'],
            results['distances'],
            results['metadatas'],
            results['ids']
        ):
            # Check if metadata matches all filter criteria
            matches = all(
                meta.get(key) == value
                for key, value in filters.items()
            )
            
            if matches:
                filtered_docs.append(doc)
                filtered_distances.append(dist)
                filtered_metadatas.append(meta)
                filtered_ids.append(doc_id)
        
        return {
            'documents': filtered_docs,
            'distances': filtered_distances,
            'metadatas': filtered_metadatas,
            'ids': filtered_ids
        }
    
    def limit_results(
        self,
        results: Dict[str, Any],
        top_k: int
    ) -> Dict[str, Any]:
        """
        Limit results to top_k items.
        
        Args:
            results: Search results
            top_k: Maximum number of results to return
        
        Returns:
            Limited results
        """
        return {
            'documents': results['documents'][:top_k],
            'distances': results['distances'][:top_k],
            'metadatas': results['metadatas'][:top_k],
            'ids': results['ids'][:top_k]
        }
    
    def retrieve_with_context(
        self,
        query: str,
        conversation_history: Optional[List[str]] = None,
        top_k: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Retrieve with conversation context for multi-turn conversations.
        
        Args:
            query: Current user query
            conversation_history: Previous messages in conversation
            top_k: Number of results to return
        
        Returns:
            Retrieval results with context-aware query
        """
        # Enhance query with conversation context
        if conversation_history:
            # Take last 3 messages for context
            recent_context = conversation_history[-3:]
            context_str = ' '.join(recent_context)
            
            # Combine context with current query
            enhanced_query = f"{context_str} {query}"
        else:
            enhanced_query = query
        
        # Retrieve with enhanced query
        return self.retrieve(enhanced_query, top_k=top_k)
    
    def get_diverse_results(
        self,
        query: str,
        top_k: Optional[int] = None,
        diversity_threshold: float = 0.3
    ) -> Dict[str, Any]:
        """
        Retrieve diverse results to avoid redundancy.
        
        Args:
            query: Search query
            top_k: Number of results
            diversity_threshold: Minimum distance between results
        
        Returns:
            Diverse set of results
        """
        # Get more results than needed
        k = top_k or self.top_k
        results = self.retrieve(query, top_k=k * 3)
        
        if not results['documents']:
            return results
        
        # Select diverse results
        diverse_docs = [results['documents'][0]]  # Always include top result
        diverse_distances = [results['distances'][0]]
        diverse_metadatas = [results['metadatas'][0]]
        diverse_ids = [results['ids'][0]]
        
        for i in range(1, len(results['documents'])):
            # Check if this document is sufficiently different
            is_diverse = True
            for selected_doc in diverse_docs:
                # Simple diversity check: compare document content
                similarity = self._calculate_similarity(
                    results['documents'][i],
                    selected_doc
                )
                if similarity > (1 - diversity_threshold):
                    is_diverse = False
                    break
            
            if is_diverse:
                diverse_docs.append(results['documents'][i])
                diverse_distances.append(results['distances'][i])
                diverse_metadatas.append(results['metadatas'][i])
                diverse_ids.append(results['ids'][i])
            
            # Stop when we have enough diverse results
            if len(diverse_docs) >= k:
                break
        
        return {
            'documents': diverse_docs,
            'distances': diverse_distances,
            'metadatas': diverse_metadatas,
            'ids': diverse_ids,
            'original_query': query,
            'total_retrieved': len(diverse_docs)
        }
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate simple similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
        
        Returns:
            Similarity score (0-1)
        """
        # Simple word overlap similarity
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union)
    
    def format_context_for_llm(self, results: Dict[str, Any]) -> str:
        """
        Format retrieved documents as context for LLM.
        
        Args:
            results: Retrieval results
        
        Returns:
            Formatted context string
        """
        if not results['documents']:
            return "No relevant documents found."
        
        context_parts = []
        context_parts.append("=== Retrieved Context ===\n")
        
        for i, (doc, dist, meta) in enumerate(zip(
            results['documents'],
            results['distances'],
            results['metadatas']
        ), 1):
            relevance = (1 - dist) * 100  # Convert distance to relevance %
            source = meta.get('filename', meta.get('source', 'unknown'))
            
            context_parts.append(f"\n[Document {i}]")
            context_parts.append(f"Source: {source}")
            context_parts.append(f"Relevance: {relevance:.1f}%")
            context_parts.append(f"Content: {doc}")
            context_parts.append("-" * 60)
        
        return '\n'.join(context_parts)


# Test the Retriever
if __name__ == "__main__":
    print("=" * 60)
    print("Testing Retriever Component")
    print("=" * 60)
    
    # Initialize
    retriever = Retriever(top_k=3, relevance_threshold=0.7)
    
    print("\n1. Testing basic retrieval...")
    query = "What types of safety glass are available?"
    print(f"   Query: '{query}'")
    
    results = retriever.retrieve(query)
    print(f"   Retrieved: {results['total_retrieved']} documents")
    print(f"   Original query: {results['original_query']}")
    print(f"   Processed query: {results['processed_query']}")
    
    if results['documents']:
        print("\n   Top results:")
        for i, (doc, dist, meta) in enumerate(zip(
            results['documents'],
            results['distances'],
            results['metadatas']
        ), 1):
            relevance = (1 - dist) * 100
            source = meta.get('filename', meta.get('source', 'unknown'))
            print(f"\n   [{i}] Relevance: {relevance:.1f}%")
            print(f"       Source: {source}")
            print(f"       Content: {doc[:100]}...")
    
    # Test query preprocessing
    print("\n" + "=" * 60)
    print("2. Testing query preprocessing...")
    test_queries = [
        "whats the price of temp glass???",
        "Tell me about lam glass specs",
        "How is glass mfg done?"
    ]
    
    for query in test_queries:
        processed = retriever.preprocess_query(query)
        print(f"\n   Original:  '{query}'")
        print(f"   Processed: '{processed}'")
    
    # Test context formatting
    print("\n" + "=" * 60)
    print("3. Testing context formatting for LLM...")
    query = "tempered glass properties"
    results = retriever.retrieve(query, top_k=2)
    context = retriever.format_context_for_llm(results)
    print(context)
    
    # Test diverse results
    print("\n" + "=" * 60)
    print("4. Testing diverse results...")
    query = "glass types"
    diverse_results = retriever.get_diverse_results(query, top_k=3)
    print(f"   Retrieved {diverse_results['total_retrieved']} diverse documents")
    
    print("\n" + "=" * 60)
    print("Retriever test complete!")
    print("=" * 60)
