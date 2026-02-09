"""
Embeddings Service - Core Component

WHAT: Converts text chunks into vector embeddings
WHY: Enable semantic search and similarity matching for tennis analytics
HOW: Uses OpenAI embeddings API or local sentence-transformers models

Architecture Role:
  Normalizer → [Embedder] → Vector Store
  - Input: DocumentChunk objects with text
  - Output: EmbeddedChunk objects with vectors
  - Tracks: Token usage, costs, performance

Technologies:
  - OpenAI Embeddings API (text-embedding-3-small, text-embedding-ada-002)
  - sentence-transformers (all-MiniLM-L6-v2, all-mpnet-base-v2)
  - tiktoken for accurate token counting

Debugging:
  - Check model initialization with test_connection()
  - Verify token counting with estimate_tokens()
  - Monitor batch processing with get_stats()
  - Test locally with sentence-transformers before using OpenAI API

Integration:
  - Input: DocumentChunk from normalizer.py
  - Output: EmbeddedChunk with vector + metadata
  - Config: shared/config.py (EmbeddingConfig)
  - Next step: Vector store persistence (pgvector)
"""

from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field
import numpy as np
from datetime import datetime

from shared.config import get_config
from shared.logging import get_logger

logger = get_logger(__name__)


class EmbeddedChunk(BaseModel):
    """
    Embedded document chunk with vector representation.
    
    What: Text chunk + its vector embedding + metadata
    Why: Ready for vector store persistence and semantic search
    
    Fields:
        - text: Original text from DocumentChunk
        - embedding: Vector representation (768 or 1536 dimensions)
        - metadata: All filterable attributes (tournament, surface, etc.)
        - chunk_type: statistical, tactical, or contextual
        - source_match_id: Link back to original match
        - embedding_model: Model used to generate embedding
        - token_count: Actual tokens used (for billing)
        - created_at: Timestamp for debugging
    """
    text: str
    embedding: List[float]
    metadata: Dict[str, Any]
    chunk_type: str
    source_match_id: Optional[str] = None
    embedding_model: str
    token_count: int
    created_at: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        # Allow numpy arrays to be converted to lists
        json_encoders = {
            np.ndarray: lambda v: v.tolist()
        }


class EmbeddingStats(BaseModel):
    """
    Statistics for embedding generation.
    
    Tracks performance and costs for monitoring.
    """
    total_chunks: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    avg_tokens_per_chunk: float = 0.0
    model_name: str = ""
    embedding_dimension: int = 0


class Embedder:
    """
    Generates vector embeddings from text chunks.
    
    What: Main embedding service with multiple backend support
    Why: Flexible embedding generation (cloud vs local, different models)
    How: Dynamically loads OpenAI or sentence-transformers based on config
    
    Supported Models:
      OpenAI (requires API key):
        - text-embedding-3-small (1536 dims, $0.020 / 1M tokens)
        - text-embedding-ada-002 (1536 dims, $0.100 / 1M tokens)
      
      Local (no API key needed):
        - all-MiniLM-L6-v2 (384 dims, fast, good quality)
        - all-mpnet-base-v2 (768 dims, slower, better quality)
    
    Example:
        ```python
        from services.embeddings.embedder import Embedder
        from services.ingestion.normalizer import DocumentChunk
        
        embedder = Embedder()
        chunks = [DocumentChunk(...), ...]
        embedded = embedder.embed_chunks(chunks)
        
        print(f"Generated {len(embedded)} embeddings")
        print(f"Stats: {embedder.get_stats()}")
        ```
    """
    
    def __init__(
        self, 
        provider: Optional[Literal["openai", "local"]] = None,
        model_name: Optional[str] = None
    ):
        """
        Initialize embedder with provider and model.
        
        Args:
            provider: "openai" or "local" (default from config)
            model_name: Specific model to use (default from config)
        """
        self.config = get_config()
        
        # Use config defaults if not provided
        self.provider = provider or self.config.embedding.provider
        self.model_name = model_name or self.config.embedding.model
        
        # Initialize stats tracking
        self.stats = EmbeddingStats(model_name=self.model_name)
        
        # Initialize the appropriate backend
        if self.provider == "openai":
            self._init_openai()
        else:
            self._init_local()
        
        logger.info(
            "Embedder initialized",
            provider=self.provider,
            model=self.model_name,
            dimension=self.stats.embedding_dimension
        )
    
    def _init_openai(self):
        """Initialize OpenAI embeddings backend."""
        try:
            from langchain_openai import OpenAIEmbeddings
            import tiktoken
            
            self.client = OpenAIEmbeddings(
                model=self.model_name,
                openai_api_key=self.config.llm.openai_api_key
            )
            
            # Token counter for accurate billing
            self.tokenizer = tiktoken.encoding_for_model(self.model_name)
            
            # Set dimension based on model
            if "text-embedding-3-small" in self.model_name:
                self.stats.embedding_dimension = 1536
            elif "ada-002" in self.model_name:
                self.stats.embedding_dimension = 1536
            else:
                self.stats.embedding_dimension = 1536  # default
            
            logger.info("OpenAI embeddings initialized", model=self.model_name)
            
        except ImportError:
            logger.error("langchain-openai not installed")
            raise ImportError(
                "OpenAI embeddings require: pip install langchain-openai tiktoken"
            )
        except Exception as e:
            logger.error("Failed to initialize OpenAI embeddings", error=str(e))
            raise
    
    def _init_local(self):
        """Initialize local sentence-transformers backend."""
        try:
            from sentence_transformers import SentenceTransformer
            
            self.client = SentenceTransformer(self.model_name)
            
            # Get embedding dimension from model
            self.stats.embedding_dimension = self.client.get_sentence_embedding_dimension()
            
            # Simple word-based token estimation for local models
            self.tokenizer = None
            
            logger.info(
                "Local embeddings initialized",
                model=self.model_name,
                dimension=self.stats.embedding_dimension
            )
            
        except ImportError:
            logger.error("sentence-transformers not installed")
            raise ImportError(
                "Local embeddings require: pip install sentence-transformers"
            )
        except Exception as e:
            logger.error("Failed to initialize local embeddings", error=str(e))
            raise
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        
        What: Count tokens before embedding generation
        Why: Cost estimation and batch size optimization
        How: Uses tiktoken for OpenAI, word count for local
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Estimated token count
        """
        if self.provider == "openai" and self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            # Simple estimation: ~0.75 tokens per word
            return int(len(text.split()) * 0.75)
    
    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        What: Convert text → vector
        Why: Core embedding operation
        How: Calls OpenAI API or local model
        
        Args:
            text: Text to embed
            
        Returns:
            Vector embedding (list of floats)
        """
        try:
            if self.provider == "openai":
                # OpenAI API call
                embedding = self.client.embed_query(text)
            else:
                # Local model inference
                embedding = self.client.encode(text, convert_to_tensor=False)
                embedding = embedding.tolist()
            
            return embedding
            
        except Exception as e:
            logger.error("Embedding generation failed", text_preview=text[:100], error=str(e))
            raise
    
    def embed_chunks(
        self, 
        chunks: List[Any],  # DocumentChunk objects
        batch_size: Optional[int] = None
    ) -> List[EmbeddedChunk]:
        """
        Generate embeddings for multiple document chunks.
        
        What: Batch embedding generation from DocumentChunk objects
        Why: Efficient processing with automatic batching
        How: Extracts text, generates embeddings, tracks stats
        
        Args:
            chunks: List of DocumentChunk objects from normalizer
            batch_size: Batch size (default from config)
            
        Returns:
            List of EmbeddedChunk objects with vectors
            
        Example:
            ```python
            from services.ingestion.normalizer import MatchNormalizer
            from services.embeddings.embedder import Embedder
            
            normalizer = MatchNormalizer()
            chunks = normalizer.normalize_matches(matches)
            
            embedder = Embedder(provider="local")
            embedded = embedder.embed_chunks(chunks)
            ```
        """
        batch_size = batch_size or self.config.embedding.batch_size
        
        logger.info(
            "Starting embedding generation",
            chunks=len(chunks),
            batch_size=batch_size,
            provider=self.provider
        )
        
        # Handle empty input
        if not chunks:
            logger.debug("No chunks to embed")
            return []
        
        embedded_chunks = []
        total_tokens = 0
        
        # Process in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            
            # Extract texts for batch embedding
            texts = [chunk.text for chunk in batch]
            
            # Generate embeddings
            if self.provider == "openai":
                # OpenAI batch API
                embeddings = self.client.embed_documents(texts)
            else:
                # Local batch inference
                embeddings = self.client.encode(
                    texts,
                    batch_size=batch_size,
                    convert_to_tensor=False,
                    show_progress_bar=False
                )
                embeddings = [emb.tolist() for emb in embeddings]
            
            # Create EmbeddedChunk objects
            for chunk, embedding in zip(batch, embeddings):
                token_count = self.estimate_tokens(chunk.text)
                total_tokens += token_count
                
                embedded_chunk = EmbeddedChunk(
                    text=chunk.text,
                    embedding=embedding,
                    metadata=chunk.metadata,
                    chunk_type=chunk.chunk_type,
                    source_match_id=getattr(chunk, 'source_match_id', None),
                    embedding_model=self.model_name,
                    token_count=token_count
                )
                
                embedded_chunks.append(embedded_chunk)
            
            logger.debug(
                "Batch embedded",
                batch_num=i // batch_size + 1,
                batch_size=len(batch),
                total_progress=f"{len(embedded_chunks)}/{len(chunks)}"
            )
        
        # Update stats
        self.stats.total_chunks += len(chunks)
        self.stats.total_tokens += total_tokens
        if self.stats.total_chunks > 0:
            self.stats.avg_tokens_per_chunk = self.stats.total_tokens / self.stats.total_chunks
        
        # Calculate cost (OpenAI only)
        if self.provider == "openai":
            cost_per_million = self._get_cost_per_million()
            self.stats.total_cost_usd += (total_tokens / 1_000_000) * cost_per_million
        
        logger.info(
            "Embedding generation complete",
            chunks=len(embedded_chunks),
            total_tokens=total_tokens,
            avg_tokens=self.stats.avg_tokens_per_chunk,
            cost_usd=self.stats.total_cost_usd
        )
        
        return embedded_chunks
    
    def _get_cost_per_million(self) -> float:
        """
        Get cost per million tokens for current model.
        
        OpenAI Pricing (as of 2026):
          - text-embedding-3-small: $0.020 / 1M tokens
          - text-embedding-ada-002: $0.100 / 1M tokens
        """
        costs = {
            "text-embedding-3-small": 0.020,
            "text-embedding-ada-002": 0.100,
        }
        return costs.get(self.model_name, 0.020)
    
    def get_stats(self) -> EmbeddingStats:
        """
        Get current embedding statistics.
        
        Returns:
            EmbeddingStats with usage and cost info
        """
        return self.stats
    
    def reset_stats(self):
        """Reset statistics tracking."""
        self.stats = EmbeddingStats(
            model_name=self.model_name,
            embedding_dimension=self.stats.embedding_dimension
        )
        logger.info("Embedding stats reset")
    
    def test_connection(self) -> bool:
        """
        Test embedding generation with a simple text.
        
        What: Health check for embedding service
        Why: Verify API keys, model loading, connectivity
        How: Embeds "Hello world" and checks result
        
        Returns:
            True if successful, False otherwise
        """
        try:
            test_text = "Hello world"
            embedding = self.embed_text(test_text)
            
            # Verify embedding dimension
            if len(embedding) != self.stats.embedding_dimension:
                logger.error(
                    "Embedding dimension mismatch",
                    expected=self.stats.embedding_dimension,
                    actual=len(embedding)
                )
                return False
            
            logger.info(
                "Connection test successful",
                provider=self.provider,
                model=self.model_name,
                dimension=len(embedding)
            )
            return True
            
        except Exception as e:
            logger.error("Connection test failed", error=str(e))
            return False


# Convenience function for quick embedding
def embed_documents(
    texts: List[str],
    provider: str = "local",
    model: Optional[str] = None
) -> List[List[float]]:
    """
    Quick embedding generation for list of texts.
    
    What: Simplified API for embedding generation
    Why: Common use case without DocumentChunk overhead
    How: Creates Embedder, generates embeddings, returns vectors
    
    Args:
        texts: List of strings to embed
        provider: "openai" or "local"
        model: Model name (optional)
        
    Returns:
        List of embedding vectors
        
    Example:
        ```python
        from services.embeddings.embedder import embed_documents
        
        texts = ["Federer won the match", "Nadal served an ace"]
        embeddings = embed_documents(texts, provider="local")
        ```
    """
    embedder = Embedder(provider=provider, model_name=model)
    
    if provider == "openai":
        return embedder.client.embed_documents(texts)
    else:
        embeddings = embedder.client.encode(texts, convert_to_tensor=False)
        return [emb.tolist() for emb in embeddings]
