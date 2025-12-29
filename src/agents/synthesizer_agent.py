"""
Synthesizer Agent for Agentic RAG System
Generates beautiful, well-formatted answers from retrieved documents.
"""

from typing import List, Dict, Any, Optional
import sys
import os

# Fix import path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.llm.ollama_llm import OllamaLLM


class SynthesizerAgent:
    """
    Synthesizer Agent that creates high-quality answers from retrieved context.
    Uses LLM to combine multiple documents into coherent, well-formatted responses.
    """
    
    def __init__(self, llm: Optional[OllamaLLM] = None):
        """
        Initialize the Synthesizer Agent.
        
        Args:
            llm: Language model instance (creates new if None)
        """
        self.llm = llm or OllamaLLM()
        self.system_prompt = self._create_system_prompt()
    
    def _create_system_prompt(self) -> str:
        """
        Create the system prompt that defines the synthesizer's behavior.
        
        Returns:
            System prompt string
        """
        return """You are an expert AI assistant for a glass manufacturing company. 
Your role is to synthesize information from retrieved documents and create clear, 
accurate, and well-formatted answers to user questions.

GUIDELINES:
1. Answer based ONLY on the provided context documents
2. If the context doesn't contain enough information, say so clearly
3. Cite sources by mentioning the document names
4. Use clear formatting with headings, bullet points, and sections
5. Be professional but friendly in tone
6. Focus on accuracy and clarity
7. If multiple documents provide different information, present all viewpoints
8. Highlight important safety information or warnings

FORMAT YOUR ANSWERS:
- Use clear section headings (e.g., "What is Tempered Glass?")
- Use bullet points for lists
- Use numbered steps for processes
- Include a "Sources" section at the end
- Keep paragraphs concise (2-3 sentences max)

EXAMPLE FORMAT:
## Main Answer

[Clear explanation here]

## Key Points
• Point 1
• Point 2
• Point 3

## Sources
- Document 1
- Document 2
"""
    
    def synthesize(
        self,
        question: str,
        retrieved_docs: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        distances: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Synthesize an answer from retrieved documents.
        
        Args:
            question: User's original question
            retrieved_docs: List of retrieved document texts
            metadatas: Optional metadata for each document
            distances: Optional relevance distances for each document
        
        Returns:
            Dictionary with answer, sources, and metadata
        """
        # Handle empty results
        if not retrieved_docs:
            return {
                'answer': self._generate_no_context_response(question),
                'sources': [],
                'confidence': 0.0,
                'documents_used': 0
            }
        
        # Build context from retrieved documents
        context = self._build_context(
            retrieved_docs,
            metadatas,
            distances
        )
        
        # Create the synthesis prompt
        prompt = self._create_synthesis_prompt(question, context)
        
        # Generate answer using LLM
        answer = self.llm.generate(prompt, system_prompt=self.system_prompt)
        
        # Extract sources
        sources = self._extract_sources(metadatas) if metadatas else []
        
        # Calculate confidence based on relevance
        confidence = self._calculate_confidence(distances) if distances else 0.5
        
        return {
            'answer': answer,
            'sources': sources,
            'confidence': confidence,
            'documents_used': len(retrieved_docs),
            'question': question
        }
    
    def synthesize_comparison(
        self,
        items: List[str],
        retrieved_docs: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Synthesize a comparison between multiple items.
        
        Args:
            items: List of items to compare (e.g., ["tempered glass", "laminated glass"])
            retrieved_docs: Retrieved documents
            metadatas: Document metadata
        
        Returns:
            Comparison answer with structured format
        """
        context = self._build_context(retrieved_docs, metadatas)
        
        prompt = f"""Based on the provided context, create a detailed comparison of:
{', '.join(items)}

Structure your answer as:
1. Brief overview of each item
2. Comparison table or structured comparison
3. Key differences
4. Use cases for each
5. Recommendations

Context:
{context}

Create a comprehensive comparison:"""
        
        answer = self.llm.generate(prompt, system_prompt=self.system_prompt)
        
        return {
            'answer': answer,
            'comparison_items': items,
            'sources': self._extract_sources(metadatas) if metadatas else [],
            'documents_used': len(retrieved_docs)
        }
    
    def synthesize_summary(
        self,
        retrieved_docs: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        max_length: int = 200
    ) -> Dict[str, Any]:
        """
        Create a concise summary of retrieved documents.
        
        Args:
            retrieved_docs: Retrieved documents
            metadatas: Document metadata
            max_length: Maximum words in summary
        
        Returns:
            Summary with key points
        """
        context = self._build_context(retrieved_docs, metadatas)
        
        prompt = f"""Summarize the following information in {max_length} words or less.
Focus on the most important points.

Context:
{context}

Concise summary:"""
        
        answer = self.llm.generate(prompt, system_prompt=self.system_prompt)
        
        return {
            'summary': answer,
            'sources': self._extract_sources(metadatas) if metadatas else [],
            'documents_summarized': len(retrieved_docs)
        }
    
    def _build_context(
        self,
        docs: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        distances: Optional[List[float]] = None
    ) -> str:
        """
        Build formatted context from documents.
        
        Args:
            docs: Document texts
            metadatas: Document metadata
            distances: Relevance distances
        
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for i, doc in enumerate(docs):
            # Get metadata if available
            source = "Unknown"
            if metadatas and i < len(metadatas):
                meta = metadatas[i]
                source = meta.get('filename', meta.get('source', 'Unknown'))
            
            # Get relevance if available
            relevance_info = ""
            if distances and i < len(distances):
                relevance = (1 - distances[i]) * 100
                relevance_info = f" (Relevance: {relevance:.1f}%)"
            
            # Format document
            context_parts.append(f"[Document {i+1}: {source}{relevance_info}]")
            context_parts.append(doc)
            context_parts.append("")  # Empty line between documents
        
        return "\n".join(context_parts)
    
    def _create_synthesis_prompt(self, question: str, context: str) -> str:
        """
        Create the prompt for answer synthesis.
        
        Args:
            question: User's question
            context: Formatted context from documents
        
        Returns:
            Complete prompt for LLM
        """
        return f"""Question: {question}

Context from knowledge base:
{context}

Based on the context above, provide a comprehensive and well-formatted answer to the question.
Remember to:
- Answer directly and clearly
- Use proper formatting (headings, bullet points)
- Cite sources
- Only use information from the provided context
- If context is insufficient, state that clearly

Your answer:"""
    
    def _generate_no_context_response(self, question: str) -> str:
        """
        Generate response when no relevant context is found.
        
        Args:
            question: User's question
        
        Returns:
            Polite response indicating lack of information
        """
        return f"""I apologize, but I don't have enough information in my knowledge base to answer your question about: "{question}"

This could mean:
• The information hasn't been added to the system yet
• The question might need to be rephrased
• The topic might be outside my current knowledge domain

**Suggestions:**
- Try rephrasing your question
- Ask about related topics
- Contact support for information not in the system

Is there anything else I can help you with?"""
    
    def _extract_sources(self, metadatas: List[Dict[str, Any]]) -> List[str]:
        """
        Extract source names from metadata.
        
        Args:
            metadatas: List of metadata dictionaries
        
        Returns:
            List of source names
        """
        sources = []
        for meta in metadatas:
            source = meta.get('filename', meta.get('source', 'Unknown'))
            if source not in sources:  # Avoid duplicates
                sources.append(source)
        return sources
    
    def _calculate_confidence(self, distances: List[float]) -> float:
        """
        Calculate confidence score based on relevance distances.
        
        Args:
            distances: List of distance scores (lower = more relevant)
        
        Returns:
            Confidence score (0-1)
        """
        if not distances:
            return 0.5
        
        # Average relevance (convert distance to relevance)
        relevances = [1 - d for d in distances]
        avg_relevance = sum(relevances) / len(relevances)
        
        # Boost confidence if top result is very relevant
        if distances[0] < 0.3:  # Very relevant
            avg_relevance = min(avg_relevance + 0.2, 1.0)
        
        return round(avg_relevance, 2)


# Test the Synthesizer Agent
if __name__ == "__main__":
    print("=" * 60)
    print("Testing Synthesizer Agent")
    print("=" * 60)
    
    # Initialize
    synthesizer = SynthesizerAgent()
    
    # Test 1: Basic synthesis
    print("\n1. Testing basic answer synthesis...")
    question = "What is tempered glass?"
    docs = [
        "Tempered glass is heat-treated safety glass that is 4-5 times stronger than regular glass. When broken, it shatters into small harmless pieces.",
        "Tempered glass is commonly used in shower doors, car windows, and mobile phone screens due to its safety properties.",
        "The tempering process involves heating glass to 620°C and then rapidly cooling it, creating surface compression."
    ]
    metadatas = [
        {'filename': 'glass_tempered.txt', 'type': 'product'},
        {'filename': 'glass_applications.txt', 'type': 'guide'},
        {'filename': 'manufacturing_process.txt', 'type': 'technical'}
    ]
    distances = [0.25, 0.35, 0.42]
    
    result = synthesizer.synthesize(question, docs, metadatas, distances)
    
    print(f"\nQuestion: {question}")
    print(f"\nAnswer:\n{result['answer']}")
    print(f"\nSources: {', '.join(result['sources'])}")
    print(f"Confidence: {result['confidence']*100:.0f}%")
    print(f"Documents used: {result['documents_used']}")
    
    # Test 2: No context
    print("\n" + "=" * 60)
    print("2. Testing with no context...")
    result = synthesizer.synthesize(
        "What is the price of glass?",
        [],
        [],
        []
    )
    print(f"\nAnswer:\n{result['answer']}")
    
    # Test 3: Comparison
    print("\n" + "=" * 60)
    print("3. Testing comparison synthesis...")
    comparison_docs = [
        "Tempered glass is 4-5x stronger and shatters into small pieces. Used for safety applications.",
        "Laminated glass has multiple layers with PVB interlayer. Fragments stick to interlayer when broken. Used for security."
    ]
    comparison_metadatas = [
        {'filename': 'glass_tempered.txt'},
        {'filename': 'glass_laminated.txt'}
    ]
    
    result = synthesizer.synthesize_comparison(
        ["tempered glass", "laminated glass"],
        comparison_docs,
        comparison_metadatas
    )
    
    print(f"\nComparison:\n{result['answer']}")
    
    # Test 4: Summary
    print("\n" + "=" * 60)
    print("4. Testing summary generation...")
    result = synthesizer.synthesize_summary(docs, metadatas, max_length=50)
    print(f"\nSummary:\n{result['summary']}")
    
    print("\n" + "=" * 60)
    print("Synthesizer Agent test complete!")
    print("=" * 60)
