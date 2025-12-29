"""
Ollama LLM Wrapper
Provides a simple interface to interact with Ollama models.
"""

import ollama
from typing import Optional, Dict, Any
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class OllamaLLM:
    """
    Wrapper class for Ollama LLM.
    Provides a consistent interface for generating responses.
    """
    
    def __init__(self, model: str = None):
        """
        Initialize the Ollama LLM wrapper.
        
        Args:
            model: The Ollama model to use (e.g., 'llama3.1:8b')
        """
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        self.client = ollama.Client()
        
    def generate(self, prompt: str, system_prompt: Optional[str] = None, 
                 temperature: float = 0.7, max_tokens: int = 1000) -> str:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: The user prompt/question
            system_prompt: Optional system prompt to set context
            temperature: Controls randomness (0.0 = deterministic, 1.0 = creative)
            max_tokens: Maximum tokens to generate
            
        Returns:
            The generated response as a string
        """
        try:
            messages = []
            
            # Add system prompt if provided
            if system_prompt:
                messages.append({
                    "role": "system",
                    "content": system_prompt
                })
            
            # Add user prompt
            messages.append({
                "role": "user",
                "content": prompt
            })
            
            # Generate response
            response = self.client.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            )
            
            return response['message']['content']
            
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def stream_generate(self, prompt: str, system_prompt: Optional[str] = None,
                       temperature: float = 0.7, max_tokens: int = 1000):
        """
        Generate a streaming response from the LLM.
        
        Args:
            prompt: The user prompt/question
            system_prompt: Optional system prompt to set context
            temperature: Controls randomness
            max_tokens: Maximum tokens to generate
            
        Yields:
            Response chunks as they are generated
        """
        try:
            messages = []
            
            if system_prompt:
                messages.append({
                    "role": "system",
                    "content": system_prompt
                })
            
            messages.append({
                "role": "user",
                "content": prompt
            })
            
            # Stream response
            stream = self.client.chat(
                model=self.model,
                messages=messages,
                stream=True,
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            )
            
            for chunk in stream:
                if 'message' in chunk and 'content' in chunk['message']:
                    yield chunk['message']['content']
                    
        except Exception as e:
            yield f"Error streaming response: {str(e)}"
    
    def is_available(self) -> bool:
        """
        Check if Ollama is available and the model is loaded.
        
        Returns:
            True if available, False otherwise
        """
        try:
            # Try to list models
            models = self.client.list()
            return any(self.model in model['name'] for model in models.get('models', []))
        except:
            return False


# Example usage
if __name__ == "__main__":
    # Test the LLM
    llm = OllamaLLM()
    
    print("Testing Ollama LLM...")
    print(f"Model: {llm.model}")
    print(f"Available: {llm.is_available()}")
    print("\n" + "="*50 + "\n")
    
    # Test simple generation
    response = llm.generate(
        prompt="What is RAG in AI?",
        system_prompt="You are a helpful AI assistant. Provide concise answers."
    )
    print("Response:", response)
    print("\n" + "="*50 + "\n")
    
    # Test streaming
    print("Streaming response:")
    for chunk in llm.stream_generate("Explain vector databases in one sentence."):
        print(chunk, end='', flush=True)
    print("\n")
