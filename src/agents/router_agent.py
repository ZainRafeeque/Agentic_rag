"""
Router Agent for Agentic RAG System
Directs queries to the appropriate data source using intent classification.
"""

from typing import Dict, Any, Optional
from enum import Enum
import re
import sys
import os

# Fix import path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.llm.ollama_llm import OllamaLLM

class DataSource(Enum):
    VECTOR_DB = "vector_search"
    SQL_DB = "sql_query"

class QueryIntent(Enum):
    SEMANTIC = "semantic"
    FACTUAL = "factual"
    PROCEDURAL = "procedural"
    ANALYTICAL = "analytical"

class RouterAgent:
    """
    Router Agent that directs queries to the optimal data source.
    """
    
    def __init__(self, llm: Optional[OllamaLLM] = None, enable_llm_classification: bool = True):
        self.llm = llm or OllamaLLM()
        self.enable_llm_classification = enable_llm_classification
        self.sql_keywords = ['price', 'cost', 'inventory', 'stock', 'quantity', 'order', 'customer', 'sales', 'revenue', 'count']
        self.vector_keywords = ['what is', 'define', 'explain', 'how to', 'compare', 'difference', 'properties']

    def route(self, query: str, user_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        intent = self._detect_intent(query)
        data_source = self._rule_based_routing(query, intent)
        confidence = 0.9
        reasoning = f"Rule-based routing: {intent.value} query"

        if data_source is None and self.enable_llm_classification:
            data_source, confidence, reasoning = self._llm_based_routing(query)

        if user_context:
            data_source = self._apply_user_context(data_source, user_context)

        fallback_sources = self._get_fallback_sources(data_source)

        return {
            'data_source': data_source.value if isinstance(data_source, DataSource) else data_source,
            'intent': intent.value,
            'confidence': confidence,
            'reasoning': reasoning,
            'fallback_sources': [s.value for s in fallback_sources],
            'query': query
        }

    def _detect_intent(self, query: str) -> QueryIntent:
        query_lower = query.lower()
        if any(kw in query_lower for kw in ['what is', 'define', 'explain']):
            return QueryIntent.SEMANTIC
        if any(kw in query_lower for kw in ['how to', 'process']):
            return QueryIntent.PROCEDURAL
        if any(kw in query_lower for kw in ['compare', 'difference', 'vs']):
            return QueryIntent.ANALYTICAL
        if any(kw in query_lower for kw in ['price', 'cost', 'how many']):
            return QueryIntent.FACTUAL
        return QueryIntent.SEMANTIC

    def _rule_based_routing(self, query: str, intent: QueryIntent) -> Optional[DataSource]:
        query_lower = query.lower()
        sql_score = sum(1 for kw in self.sql_keywords if kw in query_lower)
        vector_score = sum(1 for kw in self.vector_keywords if kw in query_lower)

        if sql_score > vector_score:
            return DataSource.VECTOR_DB # MVP: Fallback to vector
        elif vector_score > sql_score:
            return DataSource.VECTOR_DB

        if intent in [QueryIntent.SEMANTIC, QueryIntent.PROCEDURAL, QueryIntent.ANALYTICAL]:
            return DataSource.VECTOR_DB
        elif intent == QueryIntent.FACTUAL:
            return DataSource.VECTOR_DB # MVP: Fallback to vector
        
        return None

    def _llm_based_routing(self, query: str) -> tuple[DataSource, float, str]:
        prompt = f'You are a routing assistant. Determine the best data source for this query.\n\nQuery: "{query}"\n\nData sources:\n1. VECTOR_DB - For semantic search, definitions, explanations, comparisons.\n2. SQL_DB - For structured data, prices, inventory, counts.\n\nRespond with ONLY one word: VECTOR_DB or SQL_DB\n\nAnswer:'
        try:
            response = self.llm.generate(prompt, max_tokens=10).strip().upper()
            if 'VECTOR' in response:
                return DataSource.VECTOR_DB, 0.7, "LLM classified as semantic query"
            elif 'SQL' in response:
                return DataSource.VECTOR_DB, 0.7, "LLM classified as structured query (using Vector DB for MVP)"
            return DataSource.VECTOR_DB, 0.5, "LLM classification unclear, defaulting to Vector DB"
        except Exception:
            return DataSource.VECTOR_DB, 0.5, "LLM routing failed, defaulting to Vector DB"

    def _apply_user_context(self, data_source: DataSource, user_context: Dict[str, Any]) -> DataSource:
        tier = user_context.get('subscription_tier', 'free')
        if tier == 'free' and data_source != DataSource.VECTOR_DB:
            return DataSource.VECTOR_DB
        
        permissions = user_context.get('permissions', [])
        if data_source == DataSource.SQL_DB and 'sql_access' not in permissions:
            return DataSource.VECTOR_DB
            
        return data_source

    def _get_fallback_sources(self, primary_source: DataSource) -> list[DataSource]:
        fallback_map = {
            DataSource.VECTOR_DB: [DataSource.SQL_DB],
            DataSource.SQL_DB: [DataSource.VECTOR_DB],
        }
        return fallback_map.get(primary_source, [DataSource.VECTOR_DB])
