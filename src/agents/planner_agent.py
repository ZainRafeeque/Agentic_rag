"""
Planner Agent for Agentic RAG System
Creates execution plans for complex queries using rule-based + light LLM approach.
"""

from typing import List, Dict, Any, Optional
import re
import sys
import os

# Fix import path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.llm.ollama_llm import OllamaLLM

class PlannerAgent:
    """
    Planner Agent that creates simple, linear execution plans.
    """
    
    def __init__(self, llm: Optional[OllamaLLM] = None):
        self.llm = llm or OllamaLLM()
        self.patterns = {
            'compare': r'\b(compare|versus|vs|difference between|better than)\b',
            'list': r'\b(list|what are|types of|kinds of|examples of)\b',
            'define': r'\b(what is|define|definition of|explain)\b',
            'how_to': r'\b(how to|how do|process|steps to)\b',
            'multi_item': r'\band\b',
        }
    
    def create_plan(self, query: str, data_source: str = "vector_search") -> Dict[str, Any]:
        plan_type = self._detect_pattern(query)
        
        if plan_type == 'compare':
            steps = self._create_comparison_plan(query, data_source)
        elif plan_type == 'list':
            steps = self._create_list_plan(query, data_source)
        elif plan_type == 'define':
            steps = self._create_definition_plan(query, data_source)
        elif plan_type == 'how_to':
            steps = self._create_how_to_plan(query, data_source)
        else:
            steps = self._create_llm_based_plan(query, data_source)
            plan_type = 'custom'
        
        complexity = self._assess_complexity(steps)
        
        return {
            'query': query,
            'plan_type': plan_type,
            'steps': steps,
            'complexity': complexity,
            'total_steps': len(steps)
        }
    
    def _detect_pattern(self, query: str) -> str:
        query_lower = query.lower()
        for name, regex in self.patterns.items():
            if re.search(regex, query_lower):
                return name
        return 'unknown'

    def _create_comparison_plan(self, query: str, data_source: str) -> List[Dict[str, Any]]:
        items = self._extract_comparison_items(query)
        steps = []
        steps.append({
            'step_number': 1,
            'action': 'search',
            'tool': data_source,
            'query': f"{items[0]} specifications and properties",
            'description': f"Retrieve information about {items[0]}"
        })
        if len(items) > 1:
            steps.append({
                'step_number': 2,
                'action': 'search',
                'tool': data_source,
                'query': f"{items[1]} specifications and properties",
                'description': f"Retrieve information about {items[1]}"
            })
        steps.append({
            'step_number': len(steps) + 1,
            'action': 'synthesize',
            'tool': 'synthesizer',
            'instruction': f"Compare {items[0]} and {items[1] if len(items) > 1 else 'alternatives'} based on the retrieved information",
            'description': "Generate comparison answer"
        })
        return steps

    def _create_list_plan(self, query: str, data_source: str) -> List[Dict[str, Any]]:
        return [
            {'step_number': 1, 'action': 'search', 'tool': data_source, 'query': query, 'description': "Retrieve relevant documents"},
            {'step_number': 2, 'action': 'synthesize', 'tool': 'synthesizer', 'instruction': "Extract and list all relevant items from the retrieved documents", 'description': "Generate list answer"}
        ]

    def _create_definition_plan(self, query: str, data_source: str) -> List[Dict[str, Any]]:
        return [
            {'step_number': 1, 'action': 'search', 'tool': data_source, 'query': query, 'description': "Retrieve definition and explanation"},
            {'step_number': 2, 'action': 'synthesize', 'tool': 'synthesizer', 'instruction': "Provide a clear, concise definition with examples", 'description': "Generate definition answer"}
        ]

    def _create_how_to_plan(self, query: str, data_source: str) -> List[Dict[str, Any]]:
        return [
            {'step_number': 1, 'action': 'search', 'tool': data_source, 'query': query, 'description': "Retrieve process information"},
            {'step_number': 2, 'action': 'synthesize', 'tool': 'synthesizer', 'instruction': "Present the process as clear, numbered steps", 'description': "Generate step-by-step answer"}
        ]

    def _create_llm_based_plan(self, query: str, data_source: str) -> List[Dict[str, Any]]:
        prompt = f"""You are a planning assistant. Break down this query into 2-3 simple steps.\n\nQuery: \"{query}\"\n\nRespond with ONLY a numbered list of steps, like:\n1. Search for [specific information]\n2. Search for [related information]\n3. Synthesize the answer\n\nSteps:"""
        try:
            llm_response = self.llm.generate(prompt, max_tokens=200)
            steps = self._parse_llm_steps(llm_response, data_source)
            if steps:
                return steps
        except Exception:
            pass
        return [
            {'step_number': 1, 'action': 'search', 'tool': data_source, 'query': query, 'description': "Retrieve relevant information"},
            {'step_number': 2, 'action': 'synthesize', 'tool': 'synthesizer', 'instruction': "Answer the question based on retrieved information", 'description': "Generate answer"}
        ]

    def _parse_llm_steps(self, llm_response: str, data_source: str) -> List[Dict[str, Any]]:
        steps = []
        lines = llm_response.strip().split('\n')
        step_num = 1
        for line in lines:
            match = re.match(r'^\d+\.\s*(.+)$', line.strip())
            if match:
                step_text = match.group(1).lower()
                action = 'search'
                tool = data_source
                query_text = step_text
                if 'synthesize' in step_text or 'combine' in step_text or 'answer' in step_text:
                    action = 'synthesize'
                    tool = 'synthesizer'
                else:
                    query_text = step_text.replace('search for', '').replace('find', '').replace('retrieve', '').strip()
                
                steps.append({
                    'step_number': step_num,
                    'action': action,
                    'tool': tool,
                    'query': query_text if action == 'search' else None,
                    'instruction': query_text if action == 'synthesize' else None,
                    'description': step_text
                })
                step_num += 1
        return steps if steps else None

    def _extract_comparison_items(self, query: str) -> List[str]:
        query_lower = query.lower()
        patterns = [
            r'compare\s+(.+?)\s+(?:and|vs|versus)\s+(.+?)(?:\s|$|\?)',
            r'(.+?)\s+(?:vs|versus)\s+(.+?)(?:\s|$|\?)',
            r'difference between\s+(.+?)\s+and\s+(.+?)(?:\s|$|\?)',
        ]
        for pattern in patterns:
            match = re.search(pattern, query_lower)
            if match:
                return [match.group(1).strip(), match.group(2).strip()]
        if ' and ' in query_lower:
            parts = query_lower.split(' and ')
            if len(parts) >= 2:
                return [parts[0].strip(), parts[1].strip()]
        return [query]

    def _assess_complexity(self, steps: List[Dict[str, Any]]) -> str:
        num_steps = len(steps)
        if num_steps <= 2:
            return 'simple'
        elif num_steps <= 4:
            return 'medium'
        else:
            return 'complex'
