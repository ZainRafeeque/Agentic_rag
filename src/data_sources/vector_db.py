"""
Vector Database Handler using ChromaDB
Handles document storage, embedding, and similarity search.
"""

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from typing import List, Dict, Any, Optional
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class VectorDB:
    """
    Vector database handler for document storage and retrieval.
    Uses ChromaDB for vector storage with automatic embeddings.
    """
    
    def __init__(
        self,
        collection_name: str = None,
        persist_directory: str = None,
        embedding_model: str = None
    ):
        """
        Initialize the Vector Database.
        
        Args:
            collection_name: Name of the collection (default from .env)
            persist_directory: Directory to store the database (default from .env)
            embedding_model: Model for generating embeddings (default from .env)
        """
        # Load configuration
        self.collection_name = collection_name or os.getenv("CHROMA_COLLECTION", "rag_documents")
        self.persist_directory = persist_directory or os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
        self.embedding_model_name = embedding_model or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        
        # Create persist directory if it doesn't exist
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Create embedding function
        print(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=self.embedding_model_name
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata={"description": "RAG document collection"}
        )
        
        print(f"Vector DB initialized: {self.collection_name}")
        print(f"Persist directory: {self.persist_directory}")
        print(f"Current documents: {self.collection.count()}")
    
    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> bool:
        """
        Add documents to the vector database.
        
        Args:
            documents: List of text documents to add
            metadatas: Optional list of metadata dicts for each document
            ids: Optional list of unique IDs for each document
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Generate IDs if not provided
            if ids is None:
                ids = [f"doc_{i}_{hash(doc)}" for i, doc in enumerate(documents)]
            
            print(f"Adding {len(documents)} documents...")
            
            # Add to collection (ChromaDB generates embeddings automatically)
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            
            print(f"✓ Added {len(documents)} documents to vector DB")
            return True
            
        except Exception as e:
            print(f"Error adding documents: {str(e)}")
            return False
    
    def search(
        self,
        query: str,
        n_results: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Search for similar documents using semantic similarity.
        
        Args:
            query: Search query text
            n_results: Number of results to return
            filter_metadata: Optional metadata filter
        
        Returns:
            Dictionary containing documents, distances, and metadata
        """
        try:
            # Search in collection (ChromaDB handles query embedding)
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=filter_metadata
            )
            
            # Format results
            formatted_results = {
                "documents": results["documents"][0] if results["documents"] else [],
                "distances": results["distances"][0] if results["distances"] else [],
                "metadatas": results["metadatas"][0] if results["metadatas"] else [],
                "ids": results["ids"][0] if results["ids"] else []
            }
            
            return formatted_results
            
        except Exception as e:
            print(f"Error searching: {str(e)}")
            return {"documents": [], "distances": [], "metadatas": [], "ids": []}
    
    def delete_documents(self, ids: List[str]) -> bool:
        """
        Delete documents by their IDs.
        
        Args:
            ids: List of document IDs to delete
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.collection.delete(ids=ids)
            print(f"✓ Deleted {len(ids)} documents")
            return True
        except Exception as e:
            print(f"Error deleting documents: {str(e)}")
            return False
    
    def get_document_count(self) -> int:
        """Get the total number of documents in the collection."""
        return self.collection.count()
    
    def reset_collection(self) -> bool:
        """
        Delete all documents in the collection.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                embedding_function=self.embedding_function,
                metadata={"description": "RAG document collection"}
            )
            print(f"✓ Collection '{self.collection_name}' reset")
            return True
        except Exception as e:
            print(f"Error resetting collection: {str(e)}")
            return False
    
    def get_all_documents(self) -> Dict[str, Any]:
        """
        Retrieve all documents from the collection.
        
        Returns:
            Dictionary containing all documents and their metadata
        """
        try:
            count = self.collection.count()
            if count == 0:
                return {"documents": [], "metadatas": [], "ids": []}
            
            results = self.collection.get()
            return {
                "documents": results.get("documents", []),
                "metadatas": results.get("metadatas", []),
                "ids": results.get("ids", [])
            }
        except Exception as e:
            print(f"Error getting documents: {str(e)}")
            return {"documents": [], "metadatas": [], "ids": []}


# Test the Vector DB
# Test the Vector DB
if __name__ == "__main__":
    import glob
    
    print("=" * 60)
    print("Testing Vector Database")
    print("=" * 60)
    
    # Initialize
    vector_db = VectorDB()
    
    # RESET COLLECTION FOR CLEAN TEST (FIX FOR ERROR!)
    print("\n0. Resetting collection for clean test...")
    vector_db.reset_collection()
    
    # LOAD REAL DOCUMENTS FROM data/documents/
    print("\n1. Loading documents from data/documents/...")
    
    # Find all .txt files in data/documents/
    doc_files = glob.glob("data/documents/*.txt")
    
    if not doc_files:
        print("   ⚠️  No .txt files found in data/documents/")
        print("   Using sample documents instead...")
        
        # Fallback to sample documents
        sample_docs = [
            "Tempered glass is heat-treated safety glass that is four to five times stronger than regular glass. It's commonly used in shower doors, car windows, and architectural applications.",
            "Laminated glass consists of two or more layers of glass bonded together with a plastic interlayer, typically PVB. It provides security, sound insulation, and UV protection.",
            "Float glass is manufactured by floating molten glass on a bed of molten tin. This process creates glass with uniform thickness and very flat surfaces, making it ideal for windows.",
        ]
        
        sample_metadata = [
            {"type": "product", "category": "safety_glass", "source": "sample_data"},
            {"type": "product", "category": "security_glass", "source": "sample_data"},
            {"type": "product", "category": "base_glass", "source": "sample_data"},
        ]
        
        vector_db.add_documents(sample_docs, metadatas=sample_metadata)
    else:
        # Load real documents from files
        documents = []
        metadatas = []
        
        for file_path in doc_files:
            try:
                # Read file content
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                
                if content:  # Only add non-empty files
                    documents.append(content)
                    
                    # Extract filename without extension
                    filename = file_path.split('/')[-1].replace('.txt', '')
                    
                    # Create metadata
                    metadatas.append({
                        "source": "file",
                        "filename": filename,
                        "filepath": file_path
                    })
                    
                    print(f"   ✓ Loaded: {filename}")
            
            except Exception as e:
                print(f"   ✗ Error loading {file_path}: {str(e)}")
        
        # Add all documents to vector DB
        if documents:
            print(f"\n   Adding {len(documents)} documents to Vector DB...")
            vector_db.add_documents(documents, metadatas=metadatas)
        else:
            print("   ⚠️  No valid documents found!")
    
    # Check count
    print(f"\n2. Total documents in DB: {vector_db.get_document_count()}")
    
    # Test search
    print("\n3. Testing search with queries...")
    queries = [
        "What types of safety glass are available?",
        "Tell me about tempered glass",
        "How is glass manufactured?",
        "What is laminated glass used for?"
    ]
    
    for query in queries:
        print(f"\n   Query: '{query}'")
        results = vector_db.search(query, n_results=2)
        
        if results['documents']:
            print(f"   Found {len(results['documents'])} results:")
            for i, (doc, distance, metadata) in enumerate(zip(
                results['documents'], 
                results['distances'],
                results['metadatas']
            )):
                print(f"\n   [{i+1}] Distance: {distance:.4f}")
                print(f"       Source: {metadata.get('filename', metadata.get('source', 'unknown'))}")
                print(f"       Content: {doc[:150]}...")
        else:
            print("   No results found")
    
    # Show all documents in DB
    print("\n" + "=" * 60)
    print("4. Documents in Vector DB:")
    print("=" * 60)
    
    all_docs = vector_db.get_all_documents()
    for i, (doc, metadata) in enumerate(zip(all_docs['documents'], all_docs['metadatas'])):
        print(f"\n[{i+1}] {metadata.get('filename', metadata.get('source', 'unknown'))}")
        print(f"    {doc[:100]}...")
    
    print("\n" + "=" * 60)
    print("Vector DB test complete!")
    print("=" * 60)
