"""Public surface of the LLM layer (Epic 7): the client seam + its Ollama backend."""

from mockmate.llm.client import LLMClient, LLMError, OllamaClient, build_client, get_client

__all__ = ["LLMClient", "LLMError", "OllamaClient", "build_client", "get_client"]
