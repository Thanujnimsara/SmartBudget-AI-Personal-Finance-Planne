"""
Configuration & Model Provider Routing Management
"""

import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    
    # Provider preferences
    DEFAULT_ROUTER_MODEL = "llama-3.1-8b-instant"  # Low latency, cheap/fast on Groq
    DEFAULT_ANALYSIS_MODEL = "llama-3.3-70b-versatile" # Reasoning for budget metrics on Groq
    DEFAULT_ADVICE_MODEL = "llama-3.3-70b-versatile"   # Reasoning for financial advice on Groq
    
    # OpenRouter alternatives (for table comparison & flexible switching)
    OPENROUTER_FAST_MODEL = "meta-llama/llama-3.1-8b-instruct"
    OPENROUTER_REASONING_MODEL = "anthropic/claude-3.5-sonnet"
    
    # RAG Settings
    KNOWLEDGE_BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "knowledge_base")
    CHROMA_DB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "chroma_db")
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    TOP_K_RETRIEVAL = 3

    @classmethod
    def get_api_key(cls, provider: str = "groq") -> str:
        if provider == "groq":
            return cls.GROQ_API_KEY
        elif provider == "openrouter":
            return cls.OPENROUTER_API_KEY
        return ""
