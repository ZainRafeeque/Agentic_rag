# Agentic RAG System

Production-ready multi-API Agentic RAG system.

## Quick Start

1. Create virtual environment:
   python3 -m venv venv

2. Activate it:
   source venv/bin/activate

3. Install packages:
   pip install -r requirements.txt

## Project Structure

- src/agents/ - AI agents
- src/data_sources/ - Database connectors  
- src/llm/ - LLM wrapper
- src/rag/ - RAG engine
- src/api/ - FastAPI app
- data/documents/ - Your documents

## Team Division

- Person 1 (Data): src/data_sources/
- Person 2 (AI): src/agents/ and src/llm/
