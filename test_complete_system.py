"""
Comprehensive End-to-End Test for Complete Agentic RAG System
"""

import sys
import os

# Fix import path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from src.rag_engine import create_rag_engine
from src.data_sources.vector_db import VectorDB

def setup_test_data():
    print("\n" + "="*60 + "\nSETTING UP TEST DATA\n" + "="*60)
    vector_db = VectorDB()
    vector_db.reset_collection()
    documents_dir = os.path.join(project_root, "data", "documents")
    documents, metadatas = [], []
    for filename in ["glass_tempered.txt", "glass_laminated.txt", "glass_float.txt"]:
        filepath = os.path.join(documents_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                documents.append(f.read())
                metadatas.append({"source": filename, "type": "product"})
            print(f"  ✓ Loaded {filename}")
    if documents:
        vector_db.add_documents(documents, metadatas)
        print(f"\n  ✓ Indexed {len(documents)} documents")
    print("="*60 + "\nTEST DATA SETUP COMPLETE\n" + "="*60 + "\n")

def run_test(engine, test_name, question):
    print("\n" + "="*60 + f"\nTEST: {test_name}\n" + "="*60 + "\n")
    print(f"Question: {question}\n")
    result = engine.query(question)
    print("\n" + "-"*60 + "\nRESULT:\n" + "-"*60)
    print(f"\nAnswer:\n{result.get('answer', 'N/A')}\n")
    print(f"Confidence: {result.get('confidence', 0.0):.2f}")
    print(f"Sources: {len(result.get('sources', []))}")
    print(f"Execution Time: {result.get('execution_time', 0.0):.2f}s")
    print(f"Status: {result.get('status', 'error')}")
    assert result.get('status') == 'success', f"{test_name} should succeed"
    print(f"\n✓ {test_name} PASSED\n")

def main():
    print("\n" + "="*60 + "\nAGENTIC RAG SYSTEM - COMPREHENSIVE END-TO-END TEST\n" + "="*60)
    setup_test_data()
    engine = create_rag_engine(enable_logging=True)
    
    try:
        run_test(engine, "Simple Definition Query", "What is tempered glass?")
        run_test(engine, "Comparison Query (Multi-Step)", "Compare tempered glass and laminated glass")
        run_test(engine, "List Query", "What are the types of glass available?")
        
        print("\n" + "="*60 + "\nALL TESTS PASSED! ✓\n" + "="*60)
        print("\nPhase 2 Complete: The full agentic RAG system is operational!\n" + "="*60 + "\n")
        
    except Exception as e:
        print(f"\n✗ TEST FAILED: {str(e)}\n")
        raise

if __name__ == "__main__":
    main()
