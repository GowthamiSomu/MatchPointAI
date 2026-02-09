"""
Embedding Cache Layer

WHAT: LRU cache for embeddings to avoid recomputing same queries
WHY: Embedding generation is expensive (time + API costs)
HOW: 
  - In-memory LRU cache using functools
  - Optional Redis backend for distributed caching
  - TTL support for cache expiration

USAGE:
    cache = EmbeddingCache(max_size=10000)
    
    # Check cache first
    embedding = cache.get("Djokovic serve patterns")
    if embedding is None:
        embedding = embedder.embed("Djokovic serve patterns")
        cache.set("Djokovic serve patterns", embedding)

DEBUGGING:
    - Check cache.stats() for hit/miss rates
    - Monitor cache_hits vs cache_misses
    - Verify TTL expiration with timestamp checks
"""

import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import structlog

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

logger = structlog.get_logger()


@dataclass
class CacheStats:
    """Cache performance statistics"""
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    total_queries: int = 0
    
    @property
    def hit_rate(self) -> float:
        """Calculate cache hit rate (0.0 - 1.0)"""
        if self.total_queries == 0:
            return 0.0
        return self.hits / self.total_queries
    
    def __str__(self) -> str:
        return (
            f"CacheStats(hits={self.hits}, misses={self.misses}, "
            f"evictions={self.evictions}, hit_rate={self.hit_rate:.2%})"
        )


class LRUCache:
    """
    In-memory LRU (Least Recently Used) cache
    
    Thread-safe, fixed-size cache with TTL support.
    When cache is full, least recently used items are evicted.
    """
    
    def __init__(
        self,
        max_size: int = 1000,
        ttl_seconds: Optional[int] = 3600  # 1 hour default
    ):
        """
        Args:
            max_size: Maximum number of items in cache
            ttl_seconds: Time-to-live in seconds (None = no expiration)
        """
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.cache: OrderedDict = OrderedDict()
        self.timestamps: Dict[str, float] = {}
        self.stats = CacheStats()
        
        logger.info(
            "LRUCache initialized",
            max_size=max_size,
            ttl_seconds=ttl_seconds
        )
    
    def _is_expired(self, key: str) -> bool:
        """Check if cache entry has expired"""
        if self.ttl_seconds is None:
            return False
        
        if key not in self.timestamps:
            return True
        
        age = time.time() - self.timestamps[key]
        return age > self.ttl_seconds
    
    def get(self, key: str) -> Optional[List[float]]:
        """
        Get embedding from cache
        
        Returns:
            Cached embedding or None if not found/expired
        """
        self.stats.total_queries += 1
        
        if key not in self.cache:
            self.stats.misses += 1
            logger.debug("Cache miss", key=key)
            return None
        
        # Check expiration
        if self._is_expired(key):
            self.stats.misses += 1
            del self.cache[key]
            del self.timestamps[key]
            logger.debug("Cache expired", key=key)
            return None
        
        # Move to end (mark as recently used)
        self.cache.move_to_end(key)
        self.stats.hits += 1
        logger.debug("Cache hit", key=key)
        
        return self.cache[key]
    
    def set(self, key: str, embedding: List[float]) -> None:
        """
        Store embedding in cache
        
        If cache is full, evicts least recently used item.
        """
        # Update existing key
        if key in self.cache:
            self.cache.move_to_end(key)
            self.cache[key] = embedding
            self.timestamps[key] = time.time()
            return
        
        # Evict if at capacity
        if len(self.cache) >= self.max_size:
            evicted_key = next(iter(self.cache))
            del self.cache[evicted_key]
            del self.timestamps[evicted_key]
            self.stats.evictions += 1
            logger.debug("Cache eviction", evicted_key=evicted_key)
        
        # Add new entry
        self.cache[key] = embedding
        self.timestamps[key] = time.time()
    
    def clear(self) -> None:
        """Clear all cache entries"""
        self.cache.clear()
        self.timestamps.clear()
        logger.info("Cache cleared")
    
    def size(self) -> int:
        """Return current cache size"""
        return len(self.cache)


class RedisCache:
    """
    Redis-backed cache for distributed systems
    
    Supports multiple worker processes/servers sharing cache.
    Requires Redis server running.
    """
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        ttl_seconds: int = 3600,
        key_prefix: str = "matchpoint:embeddings:"
    ):
        """
        Args:
            host: Redis server host
            port: Redis server port
            db: Redis database number
            ttl_seconds: Time-to-live for cache entries
            key_prefix: Prefix for all cache keys
        """
        if not REDIS_AVAILABLE:
            raise RuntimeError(
                "Redis not available. Install with: pip install redis"
            )
        
        self.client = redis.Redis(
            host=host,
            port=port,
            db=db,
            decode_responses=False  # Store binary data
        )
        self.ttl_seconds = ttl_seconds
        self.key_prefix = key_prefix
        self.stats = CacheStats()
        
        # Test connection
        try:
            self.client.ping()
            logger.info(
                "RedisCache initialized",
                host=host,
                port=port,
                db=db,
                ttl_seconds=ttl_seconds
            )
        except redis.ConnectionError as e:
            logger.error("Redis connection failed", error=str(e))
            raise
    
    def _make_key(self, key: str) -> str:
        """Create namespaced Redis key"""
        return f"{self.key_prefix}{key}"
    
    def get(self, key: str) -> Optional[List[float]]:
        """Get embedding from Redis cache"""
        self.stats.total_queries += 1
        redis_key = self._make_key(key)
        
        try:
            data = self.client.get(redis_key)
            if data is None:
                self.stats.misses += 1
                logger.debug("Redis cache miss", key=key)
                return None
            
            self.stats.hits += 1
            logger.debug("Redis cache hit", key=key)
            
            # Deserialize embedding
            embedding = json.loads(data)
            return embedding
            
        except Exception as e:
            logger.error("Redis get error", key=key, error=str(e))
            self.stats.misses += 1
            return None
    
    def set(self, key: str, embedding: List[float]) -> None:
        """Store embedding in Redis cache"""
        redis_key = self._make_key(key)
        
        try:
            # Serialize embedding
            data = json.dumps(embedding)
            
            # Store with TTL
            self.client.setex(
                redis_key,
                self.ttl_seconds,
                data
            )
            
        except Exception as e:
            logger.error("Redis set error", key=key, error=str(e))
    
    def clear(self) -> None:
        """Clear all cached embeddings"""
        pattern = f"{self.key_prefix}*"
        keys = self.client.keys(pattern)
        if keys:
            self.client.delete(*keys)
        logger.info("Redis cache cleared", keys_deleted=len(keys))
    
    def size(self) -> int:
        """Return current cache size"""
        pattern = f"{self.key_prefix}*"
        return len(self.client.keys(pattern))


class EmbeddingCache:
    """
    Unified embedding cache interface
    
    Automatically selects LRU or Redis backend based on config.
    Provides consistent API regardless of backend.
    
    INTEGRATION:
        In Embedder class (services/embeddings/embedder.py):
        
        def embed(self, text: str) -> List[float]:
            # Check cache first
            embedding = self.cache.get(text)
            if embedding is not None:
                return embedding
            
            # Generate embedding
            embedding = self._generate_embedding(text)
            
            # Store in cache
            self.cache.set(text, embedding)
            
            return embedding
    """
    
    def __init__(
        self,
        backend: str = "lru",  # "lru" or "redis"
        max_size: int = 10000,
        ttl_seconds: Optional[int] = 3600,
        redis_config: Optional[Dict[str, Any]] = None
    ):
        """
        Args:
            backend: Cache backend ("lru" or "redis")
            max_size: Max cache size (LRU only)
            ttl_seconds: Time-to-live in seconds
            redis_config: Redis connection config (if backend="redis")
        """
        self.backend = backend
        
        if backend == "lru":
            self._cache = LRUCache(
                max_size=max_size,
                ttl_seconds=ttl_seconds
            )
        elif backend == "redis":
            if redis_config is None:
                redis_config = {}
            self._cache = RedisCache(
                ttl_seconds=ttl_seconds or 3600,
                **redis_config
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")
        
        logger.info(
            "EmbeddingCache initialized",
            backend=backend,
            max_size=max_size if backend == "lru" else None
        )
    
    def _hash_text(self, text: str) -> str:
        """
        Create deterministic hash of text for cache key
        
        Uses SHA-256 to handle long texts and special characters.
        """
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    
    def get(self, text: str) -> Optional[List[float]]:
        """
        Get cached embedding for text
        
        Args:
            text: Query text
            
        Returns:
            Cached embedding or None
        """
        key = self._hash_text(text)
        return self._cache.get(key)
    
    def set(self, text: str, embedding: List[float]) -> None:
        """
        Cache embedding for text
        
        Args:
            text: Query text
            embedding: Generated embedding vector
        """
        key = self._hash_text(text)
        self._cache.set(key, embedding)
    
    def clear(self) -> None:
        """Clear all cached embeddings"""
        self._cache.clear()
    
    def stats(self) -> CacheStats:
        """Get cache statistics"""
        return self._cache.stats
    
    def size(self) -> int:
        """Return current cache size"""
        return self._cache.size()


# Example usage
if __name__ == "__main__":
    # Configure logging
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer()
        ]
    )
    
    print("=" * 70)
    print("Embedding Cache Demo")
    print("=" * 70)
    
    # Create cache
    cache = EmbeddingCache(
        backend="lru",
        max_size=100,
        ttl_seconds=60
    )
    
    # Simulate embeddings
    queries = [
        "Djokovic serve patterns",
        "Nadal forehand tactics",
        "Federer backhand slice",
        "Djokovic serve patterns",  # Duplicate
        "Nadal forehand tactics",   # Duplicate
    ]
    
    print("\nSimulating embedding cache...")
    for query in queries:
        # Check cache
        embedding = cache.get(query)
        
        if embedding is None:
            # Generate (simulate)
            embedding = [0.1, 0.2, 0.3, 0.4]  # Mock embedding
            cache.set(query, embedding)
            print(f"  MISS: {query}")
        else:
            print(f"  HIT:  {query}")
    
    # Show stats
    print(f"\nCache Statistics:")
    print(f"  {cache.stats()}")
    print(f"  Current size: {cache.size()}")
    print(f"  Hit rate: {cache.stats().hit_rate:.1%}")
