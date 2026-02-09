"""
Optimization module for MatchPoint AI

Performance optimization components:
- Embedding caching (LRU + Redis)
- Query batching
- Evaluation metrics
"""

from .embedding_cache import EmbeddingCache, CacheStats

__all__ = ["EmbeddingCache", "CacheStats"]
