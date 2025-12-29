"""
RAG Engine - Main Orchestrator for Agentic RAG System
Workflow: User Query -> Router -> Planner -> Executor -> Synthesizer -> Answer
"""

from typing import Dict, Any, Optional
import sys
import os
import time

# Fix import path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.agents.router_agent import RouterAgent
from src.agents.planner_agent import PlannerAgent
from src.agents.executor_agent import ExecutorAgent
from src.agents.synthesizer_agent import SynthesizerAgent
from src.rag.retriever import Retriever
from src.llm.ollama_llm import OllamaLLM

class RAGEngine:
    """
    Main orchestrator for the Agentic RAG system.
    """
    
    def __init__(self, llm: Optional[OllamaLLM] = None, retriever: Optional[Retriever] = None, enable_detailed_logging: bool = True):
        self.llm = llm or OllamaLLM()
        self.retriever = retriever or Retriever()
        self.enable_logging = enable_detailed_logging
        
        self.router = RouterAgent(llm=self.llm)
        self.planner = PlannerAgent(llm=self.llm)
        self.executor = ExecutorAgent(retriever=self.retriever)
        self.synthesizer = SynthesizerAgent(llm=self.llm)
        self._log("RAG Engine initialized with all agents")

    def query(self, question: str, user_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        start_time = time.time()
        execution_log = []
        self._log(f"\n{'='*60}\nNEW QUERY: {question}\n{'='*60}\n")
        
        try:
            self._log("STEP 1: ROUTING")
            routing_result = self.router.route(question, user_context)
            execution_log.append({'step': 'routing', 'result': routing_result})
            self._log(f"  -> Data Source: {routing_result['data_source']}\n")

            self._log("STEP 2: PLANNING")
            plan = self.planner.create_plan(query=question, data_source=routing_result['data_source'])
            execution_log.append({'step': 'planning', 'result': plan})
            self._log(f"  -> Plan Type: {plan['plan_type']}")
            for step in plan['steps']:
                self._log(f"    {step['step_number']}. {step['description']}")
            self._log("")

            self._log("STEP 3: EXECUTION & SYNTHESIS")
            final_answer = self._execute_plan_with_synthesis(plan, question)
            execution_log.append({'step': 'execution_synthesis', 'result': final_answer})
            self._log(f"  -> Answer generated\n")

            execution_time = time.time() - start_time
            self._log(f"{'='*60}\nQUERY COMPLETED in {execution_time:.2f}s\n{'='*60}\n")

            return {
                'answer': final_answer.get('answer', ''),
                'sources': final_answer.get('sources', []),
                'confidence': final_answer.get('confidence', 0.0),
                'execution_log': execution_log,
                'execution_time': execution_time,
                'status': 'success'
            }
        except Exception as e:
            execution_time = time.time() - start_time
            error_msg = f"RAG Engine error: {str(e)}"
            self._log(f"ERROR: {error_msg}\n")
            return {
                'answer': f"I apologize, but I encountered an error: {str(e)}",
                'status': 'error',
                'error': error_msg
            }

    def _execute_plan_with_synthesis(self, plan: Dict[str, Any], original_question: str) -> Dict[str, Any]:
        search_steps = [s for s in plan['steps'] if s['action'] == 'search']
        synthesis_steps = [s for s in plan['steps'] if s['action'] == 'synthesize']
        
        all_documents = []
        all_metadatas = []
        all_distances = []
        
        for step in search_steps:
            self._log(f"  -> Executing: {step['description']}")
            result = self.executor.execute_step(step)
            if result['status'] == 'success' and result['data']:
                docs = result['data'].get('documents', [])
                all_documents.extend(docs)
                all_metadatas.extend(result['data'].get('metadatas', []))
                all_distances.extend(result['data'].get('distances', []))
                self._log(f"    ✓ Retrieved {len(docs)} documents")
            else:
                self._log(f"    ✗ No results for step: {step['description']}")

        synthesis_instruction = synthesis_steps[0].get('instruction') if synthesis_steps else None
        
        self._log(f"  -> Synthesizing answer from {len(all_documents)} documents")
        return self.synthesizer.synthesize(
            question=original_question,
            retrieved_docs=all_documents,
            metadatas=all_metadatas,
            distances=all_distances
        )

    def _log(self, message: str):
        if self.enable_logging:
            print(message)

def create_rag_engine(enable_logging: bool = True) -> RAGEngine:
    return RAGEngine(enable_detailed_logging=enable_logging)
