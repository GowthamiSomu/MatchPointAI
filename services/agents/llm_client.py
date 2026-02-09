"""
LLM Client for Agent Inference

Unified interface for calling language models.
Supports Google Gemini and local Ollama models.

USAGE:
    from services.agents.llm_client import LLMClient
    
    client = LLMClient(provider="gemini")
    response = client.generate(
        system="You are a tennis analyst",
        user="Analyze this match...",
        temperature=0.7
    )
"""

import os
import time
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

import structlog
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import LLM providers
try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

try:
    import ollama
    HAS_OLLAMA = True
except ImportError:
    HAS_OLLAMA = False

from shared.config import get_config

logger = structlog.get_logger()


@dataclass
class LLMResponse:
    """Response from LLM"""
    content: str
    model: str
    tokens_used: int
    latency_ms: float
    finish_reason: str = "stop"
    
    def __str__(self):
        return f"LLMResponse(model={self.model}, tokens={self.tokens_used}, latency={self.latency_ms:.0f}ms)"


class LLMClient:
    """
    LLM Client for language model inference
    
    Handles API calls with retry logic and error handling.
    Supports Google Gemini and local Ollama models.
    """
    
    def __init__(
        self,
        provider: str = "gemini",
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_retries: int = 3
    ):
        """
        Initialize LLM client
        
        Args:
            provider: "gemini" or "ollama"
            model: Model name (gemini-2.5-flash, llama2, mistral, etc.)
            temperature: Sampling temperature (0.0-1.0)
            max_retries: Max retry attempts on failure
        """
        self.provider = provider.lower()
        self.temperature = temperature
        self.max_retries = max_retries
        self.config = get_config()
        
        # Set default models
        if model:
            self.model = model
        elif self.provider == "gemini":
            self.model = "gemini-2.5-flash"
        elif self.provider == "ollama":
            self.model = "llama2"
        else:
            raise ValueError(f"Unsupported provider: {provider}")
        
        # Initialize provider
        if self.provider == "gemini":
            self._init_gemini()
        elif self.provider == "ollama":
            self._init_ollama()
        
        logger.info(
            "llm_client_initialized",
            provider=self.provider,
            model=self.model,
            temperature=temperature
        )
    
    def _init_gemini(self):
        """Initialize Google Gemini"""
        if not HAS_GEMINI:
            raise ImportError(
                "google-generativeai not installed. "
                "Run: pip install google-generativeai"
            )
        
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY not set. "
                "Get API key at: https://makersuite.google.com/app/apikey\n"
                "Then add to .env: GOOGLE_API_KEY=your_key"
            )
        
        genai.configure(api_key=api_key)
        self.gemini_model = genai.GenerativeModel(self.model)
        logger.info("gemini_initialized", model=self.model)
    
    def _init_ollama(self):
        """Initialize Ollama (local inference)"""
        if not HAS_OLLAMA:
            raise ImportError(
                "ollama not installed.\n"
                "1. Install Ollama: https://ollama.ai/download\n"
                "2. Run: pip install ollama\n"
                "3. Pull a model: ollama pull llama2"
            )
        
        try:
            ollama.list()
            logger.info("ollama_initialized", model=self.model)
        except Exception as e:
            raise ConnectionError(
                f"Ollama not running. Start with: ollama serve\n"
                f"Error: {e}"
            )
    
    def generate(
        self,
        system: str,
        user: str,
        temperature: Optional[float] = None,
        max_tokens: int = 2000
    ) -> LLMResponse:
        """
        Generate completion (with retries)
        
        Args:
            system: System prompt
            user: User message
            temperature: Override default temperature
            max_tokens: Max tokens to generate
        
        Returns:
            LLMResponse with content, tokens, latency
        """
        temp = temperature if temperature is not None else self.temperature
        
        for attempt in range(self.max_retries):
            try:
                if self.provider == "gemini":
                    return self._call_gemini(system, user, temp, max_tokens)
                elif self.provider == "ollama":
                    return self._call_ollama(system, user, temp, max_tokens)
                else:
                    raise ValueError(f"Unknown provider: {self.provider}")
                    
            except Exception as e:
                logger.warning(
                    "llm_call_failed",
                    attempt=attempt + 1,
                    error=str(e),
                    provider=self.provider
                )
                
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    raise
    
    def _call_gemini(
        self,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int
    ) -> LLMResponse:
        """Call Google Gemini API"""
        start_time = time.time()
        
        # Combine system and user prompts
        full_prompt = f"{system}\n\n{user}"
        
        # Generate content
        response = self.gemini_model.generate_content(
            full_prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens
            )
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Extract text
        content = response.text
        
        # Estimate tokens (Gemini doesn't return token count directly)
        # Rough estimate: 1 token ≈ 4 characters
        tokens = len(full_prompt + content) // 4
        
        logger.info(
            "gemini_call_success",
            tokens=tokens,
            latency_ms=latency_ms,
            model=self.model
        )
        
        return LLMResponse(
            content=content,
            model=self.model,
            tokens_used=tokens,
            latency_ms=latency_ms,
            finish_reason="stop"
        )
    
    def _call_ollama(
        self,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int
    ) -> LLMResponse:
        """Call Ollama (local inference)"""
        start_time = time.time()
        
        # Call Ollama
        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            options={
                "temperature": temperature,
                "num_predict": max_tokens
            }
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        content = response['message']['content']
        
        # Ollama provides token counts
        tokens = response.get('eval_count', 0) + response.get('prompt_eval_count', 0)
        
        logger.info(
            "ollama_call_success",
            tokens=tokens,
            latency_ms=latency_ms,
            model=self.model
        )
        
        return LLMResponse(
            content=content,
            model=self.model,
            tokens_used=tokens,
            latency_ms=latency_ms,
            finish_reason="stop"
        )
    
    def generate_stream(
        self,
        system: str,
        user: str,
        temperature: Optional[float] = None,
        max_tokens: int = 2000
    ):
        """
        Generate completion with streaming
        
        Yields chunks of text as they're generated.
        """
        temp = temperature if temperature is not None else self.temperature
        
        if self.provider == "gemini":
            # Gemini streaming
            full_prompt = f"{system}\n\n{user}"
            response = self.gemini_model.generate_content(
                full_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=temp,
                    max_output_tokens=max_tokens
                ),
                stream=True
            )
            
            for chunk in response:
                if chunk.text:
                    yield chunk.text
        
        elif self.provider == "ollama":
            # Ollama streaming
            stream = ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ],
                options={
                    "temperature": temp,
                    "num_predict": max_tokens
                },
                stream=True
            )
            
            for chunk in stream:
                if 'message' in chunk and 'content' in chunk['message']:
                    yield chunk['message']['content']


# Singleton instance
_llm_client = None

def get_llm_client(
    provider: str = "gemini",
    model: Optional[str] = None,
    temperature: float = 0.7
) -> Optional[LLMClient]:
    """
    Get singleton LLM client
    
    Returns None if provider not configured.
    """
    global _llm_client
    
    try:
        if _llm_client is None:
            _llm_client = LLMClient(
                provider=provider,
                model=model,
                temperature=temperature
            )
        return _llm_client
    except Exception as e:
        logger.warning(
            "llm_client_unavailable",
            error=str(e),
            provider=provider
        )
        return None
