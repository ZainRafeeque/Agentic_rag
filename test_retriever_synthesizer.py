"""
Integration test: Retriever + Synthesizer
"""

import sys
import os
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from src.rag.retriever import Retriever
from src.agents.synthesizer_agent import SynthesizerAgent

def test_integration():
    print("=" * 60)
    print("Integration Test: Retriever + Synthesizer")
    print("=" * 60)
    
    # Initialize components
    retriever = Retriever(top_k=3)
    synthesizer = SynthesizerAgent()
    
    # Test questions
    questions = [
        "What is tempered glass?",
        "What types of glass are suitable for shower doors?",
        "Compare tempered and laminated glass",
        "How is float glass manufactured?"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*60}")
        print(f"Question {i}: {question}")
        print(f"{'='*60}")
        
        # Step 1: Retrieve documents
        print("\n[Step 1: Retrieving documents...]")
        results = retriever.retrieve(question)
        print(f"✓ Retrieved {results['total_retrieved']} documents")
        
        # Step 2: Synthesize answer
        print("\n[Step 2: Generating answer...]")
        answer_result = synthesizer.synthesize(
            question=question,
            retrieved_docs=results['documents'],
            metadatas=results['metadatas'],
            distances=results['distances']
        )
        
        # Step 3: Display result
        print(f"\n[Step 3: Final Answer]")
        print(f"\n{answer_result['answer']}")
        print(f"\n📊 Metadata:")
        print(f"   - Sources: {', '.join(answer_result['sources'])}")
        print(f"   - Confidence: {answer_result['confidence']*100:.0f}%")
        print(f"   - Documents used: {answer_result['documents_used']}")
    
    print("\n" + "=" * 60)
    print("Integration test complete!")
    print("=" * 60)

if __name__ == "__main__":
    test_integration()
