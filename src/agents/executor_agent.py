"""
Executor Agent for Agentic RAG System
Executes plan steps by calling appropriate tools (Retriever, SQL, APIs, etc.)
"""

from typing import Dict, Any, Optional, List
from enum import Enum
import sys
import os

# Fix import path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.rag.retriever import Retriever


class ExecutionStatus(Enum):
    """Status codes for execution results"""
    SUCCESS = "success"
    FAILURE = "failure"
    PARTIAL = "partial"
    NO_RESULTS = "no_results"


class ToolType(Enum):
    """Available tool types"""
    VECTOR_SEARCH = "vector_search"
    SQL_QUERY = "sql_query"  # Placeholder for future
    API_CALL = "api_call"    # Placeholder for future
    FILE_READ = "file_read"  # Placeholder for future


class ExecutorAgent:
    """
    Executor Agent that bridges plans and concrete actions.
    """
    
    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        max_retries: int = 2
    ):
        self.retriever = retriever or Retriever()
        self.max_retries = max_retries
        self.tool_registry = {
            ToolType.VECTOR_SEARCH: self._execute_vector_search,
            ToolType.SQL_QUERY: self._execute_sql_query,
            ToolType.API_CALL: self._execute_api_call,
            ToolType.FILE_READ: self._execute_file_read
        }
    
    def execute_step(
        self,
        step: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        step_number = step.get("step_number", 0)
        tool_type_str = step.get("tool", "vector_search")
        
        try:
            tool_type = ToolType(tool_type_str)
        except ValueError:
            return self._create_error_result(
                step_number=step_number,
                error=f"Unknown tool type: {tool_type_str}"
            )
        
        execute_func = self.tool_registry.get(tool_type)
        if not execute_func:
            return self._create_error_result(
                step_number=step_number,
                error=f"No executor found for tool: {tool_type.value}"
            )
        
        for attempt in range(self.max_retries + 1):
            try:
                result = execute_func(step, context)
                result["step_number"] = step_number
                result["tool_used"] = tool_type.value
                result["attempt"] = attempt + 1
                return result
            except Exception as e:
                if attempt >= self.max_retries:
                    return self._create_error_result(
                        step_number=step_number,
                        tool_used=tool_type.value,
                        error=f"Execution failed after {self.max_retries + 1} attempts: {str(e)}"
                    )
    
    def execute_plan(
        self,
        plan: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        results = []
        context = {}
        failed_steps = 0
        
        for i, step in enumerate(plan):
            if "step_number" not in step:
                step["step_number"] = i + 1
            
            result = self.execute_step(step, context)
            results.append(result)
            
            if result["status"] == ExecutionStatus.FAILURE.value:
                failed_steps += 1
            
            if result["status"] == ExecutionStatus.SUCCESS.value:
                context[f"step_{i + 1}_data"] = result.get("data")
        
        return {
            "status": ExecutionStatus.SUCCESS.value if failed_steps == 0 else ExecutionStatus.PARTIAL.value,
            "steps_completed": len(plan) - failed_steps,
            "steps_failed": failed_steps,
            "total_steps": len(plan),
            "results": results,
            "final_context": context
        }
    
    def _execute_vector_search(
        self,
        step: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        query = step.get("query", "")
        if not query:
            return self._create_error_result(error="No query provided for vector search")
        
        retrieval_results = self.retriever.retrieve(query)
        
        if not retrieval_results.get("documents"):
            return {
                "status": ExecutionStatus.NO_RESULTS.value,
                "data": retrieval_results,
                "error": None,
                "message": f"No documents found for query: {query}"
            }
        
        return {
            "status": ExecutionStatus.SUCCESS.value,
            "data": retrieval_results,
            "error": None,
            "message": f"Retrieved {len(retrieval_results["documents"])} documents"
        }
    
    def _execute_sql_query(self, step, context):
        return self._create_error_result(error="SQL query execution not yet implemented.")
    
    def _execute_api_call(self, step, context):
        return self._create_error_result(error="API call execution not yet implemented.")
    
    def _execute_file_read(self, step, context):
        return self._create_error_result(error="File read execution not yet implemented.")
    
    def _create_error_result(
        self,
        step_number: int = 0,
        tool_used: str = "unknown",
        error: str = "Unknown error"
    ) -> Dict[str, Any]:
        return {
            "status": ExecutionStatus.FAILURE.value,
            "data": None,
            "step_number": step_number,
            "tool_used": tool_used,
            "error": error,
            "message": f"Execution failed: {error}"
        }
