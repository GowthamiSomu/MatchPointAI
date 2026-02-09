"""
Query Batch Processor

WHAT: Batches multiple queries for efficient processing
WHY: 
  - Embedding APIs have better throughput with batched requests
  - Reduces network overhead (fewer HTTP requests)
  - Vector DB queries can be batched for better performance
  
HOW:
  - Collect queries in a time window or size threshold
  - Process batch as single operation
  - Distribute results back to original callers
  - Support both sync and async batching

USAGE:
    processor = BatchProcessor(
        batch_size=32,
        timeout_ms=100
    )
    
    # Queue queries
    results = await processor.process_batch([
        "Djokovic serve patterns",
        "Nadal forehand tactics",
        "Federer backhand slice"
    ])

DEBUGGING:
    - Check processor.stats() for batch efficiency
    - Monitor avg_batch_size to optimize batch_size config
    - Verify timeout_ms balances latency vs throughput
"""

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, TypeVar, Generic

import structlog

logger = structlog.get_logger()

T = TypeVar('T')
R = TypeVar('R')


@dataclass
class BatchStats:
    """Batch processing statistics"""
    total_batches: int = 0
    total_items: int = 0
    total_time_ms: float = 0.0
    batch_sizes: List[int] = field(default_factory=list)
    
    @property
    def avg_batch_size(self) -> float:
        """Average number of items per batch"""
        if not self.batch_sizes:
            return 0.0
        return sum(self.batch_sizes) / len(self.batch_sizes)
    
    @property
    def avg_time_per_batch_ms(self) -> float:
        """Average processing time per batch"""
        if self.total_batches == 0:
            return 0.0
        return self.total_time_ms / self.total_batches
    
    def __str__(self) -> str:
        return (
            f"BatchStats(batches={self.total_batches}, "
            f"items={self.total_items}, "
            f"avg_size={self.avg_batch_size:.1f}, "
            f"avg_time={self.avg_time_per_batch_ms:.1f}ms)"
        )


class BatchProcessor(Generic[T, R]):
    """
    Generic batch processor for aggregating operations
    
    Collects items until batch_size or timeout_ms is reached,
    then processes entire batch as single operation.
    
    Example use cases:
    - Embedding generation (batch 32 texts to OpenAI API)
    - Vector search (batch 10 queries to pgvector)
    - LLM inference (batch prompts for better GPU utilization)
    """
    
    def __init__(
        self,
        process_fn: Callable[[List[T]], List[R]],
        batch_size: int = 32,
        timeout_ms: int = 100,
        max_queue_size: int = 1000
    ):
        """
        Args:
            process_fn: Function that processes a batch
                        Takes List[T], returns List[R]
            batch_size: Max items per batch
            timeout_ms: Max wait time before processing partial batch
            max_queue_size: Max items in queue before blocking
        """
        self.process_fn = process_fn
        self.batch_size = batch_size
        self.timeout_ms = timeout_ms
        self.max_queue_size = max_queue_size
        
        self.queue: List[T] = []
        self.pending_results: Dict[int, asyncio.Future] = {}
        self.stats = BatchStats()
        self._lock = asyncio.Lock()
        self._task: Optional[asyncio.Task] = None
        
        logger.info(
            "BatchProcessor initialized",
            batch_size=batch_size,
            timeout_ms=timeout_ms
        )
    
    async def process_item(self, item: T) -> R:
        """
        Process single item (will be batched automatically)
        
        Args:
            item: Item to process
            
        Returns:
            Processed result
        """
        results = await self.process_batch([item])
        return results[0]
    
    async def process_batch(self, items: List[T]) -> List[R]:
        """
        Process batch of items
        
        If batch size exceeds threshold, processes immediately.
        Otherwise, waits for timeout or more items.
        
        Args:
            items: List of items to process
            
        Returns:
            List of results in same order as input
        """
        if not items:
            return []
        
        # Process immediately if batch is large enough
        if len(items) >= self.batch_size:
            return await self._process_batch_now(items)
        
        # Otherwise, queue for batching
        async with self._lock:
            # Add to queue
            start_idx = len(self.queue)
            self.queue.extend(items)
            
            # Create futures for results
            futures = []
            for i in range(len(items)):
                future = asyncio.Future()
                self.pending_results[start_idx + i] = future
                futures.append(future)
            
            # Start batch processor if not running
            if self._task is None or self._task.done():
                self._task = asyncio.create_task(self._batch_worker())
        
        # Wait for results
        results = await asyncio.gather(*futures)
        return results
    
    async def _batch_worker(self):
        """Background worker that processes batches"""
        timeout_s = self.timeout_ms / 1000.0
        
        while True:
            # Wait for timeout or queue to fill
            await asyncio.sleep(timeout_s)
            
            async with self._lock:
                if not self.queue:
                    # Queue empty, stop worker
                    break
                
                # Get batch
                batch_size = min(len(self.queue), self.batch_size)
                batch = self.queue[:batch_size]
                self.queue = self.queue[batch_size:]
                
                # Get corresponding futures
                futures = [
                    self.pending_results.pop(i)
                    for i in range(batch_size)
                ]
            
            # Process batch
            try:
                results = await self._process_batch_now(batch)
                
                # Distribute results
                for future, result in zip(futures, results):
                    if not future.done():
                        future.set_result(result)
                        
            except Exception as e:
                logger.error("Batch processing error", error=str(e))
                
                # Propagate error to all futures
                for future in futures:
                    if not future.done():
                        future.set_exception(e)
    
    async def _process_batch_now(self, batch: List[T]) -> List[R]:
        """
        Process batch immediately
        
        Args:
            batch: Items to process
            
        Returns:
            Results in same order as batch
        """
        start_time = time.time()
        
        logger.debug(
            "Processing batch",
            batch_size=len(batch)
        )
        
        # Call process function
        # If sync, run in executor to avoid blocking
        if asyncio.iscoroutinefunction(self.process_fn):
            results = await self.process_fn(batch)
        else:
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                self.process_fn,
                batch
            )
        
        # Update stats
        elapsed_ms = (time.time() - start_time) * 1000
        self.stats.total_batches += 1
        self.stats.total_items += len(batch)
        self.stats.total_time_ms += elapsed_ms
        self.stats.batch_sizes.append(len(batch))
        
        logger.info(
            "Batch processed",
            batch_size=len(batch),
            time_ms=elapsed_ms
        )
        
        return results
    
    async def flush(self) -> None:
        """
        Process all queued items immediately
        
        Useful before shutdown or when you want to ensure
        all pending items are processed.
        """
        async with self._lock:
            if not self.queue:
                return
            
            batch = self.queue
            self.queue = []
            
            futures = [
                self.pending_results.pop(i)
                for i in range(len(batch))
            ]
        
        try:
            results = await self._process_batch_now(batch)
            for future, result in zip(futures, results):
                if not future.done():
                    future.set_result(result)
        except Exception as e:
            logger.error("Flush error", error=str(e))
            for future in futures:
                if not future.done():
                    future.set_exception(e)


class EmbeddingBatcher:
    """
    Specialized batcher for embedding generation
    
    INTEGRATION:
        In Embedder class (services/embeddings/embedder.py):
        
        def __init__(self):
            self.batcher = EmbeddingBatcher(
                embedder=self,
                batch_size=32
            )
        
        async def embed_async(self, text: str) -> List[float]:
            return await self.batcher.embed(text)
    """
    
    def __init__(
        self,
        embedder: Any,  # Embedder instance
        batch_size: int = 32,
        timeout_ms: int = 100
    ):
        """
        Args:
            embedder: Embedder instance with embed_batch() method
            batch_size: Max texts per API call
            timeout_ms: Max wait time before processing partial batch
        """
        self.embedder = embedder
        
        # Create batch processor
        self.processor = BatchProcessor(
            process_fn=self._embed_batch,
            batch_size=batch_size,
            timeout_ms=timeout_ms
        )
        
        logger.info(
            "EmbeddingBatcher initialized",
            batch_size=batch_size,
            timeout_ms=timeout_ms
        )
    
    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for batch of texts
        
        Calls embedder.embed_batch() which should use API batch endpoint.
        """
        logger.debug("Embedding batch", num_texts=len(texts))
        return self.embedder.embed_batch(texts)
    
    async def embed(self, text: str) -> List[float]:
        """
        Generate embedding for single text (batched)
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        return await self.processor.process_item(text)
    
    async def embed_many(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts (batched)
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        return await self.processor.process_batch(texts)
    
    def stats(self) -> BatchStats:
        """Get batching statistics"""
        return self.processor.stats


class VectorSearchBatcher:
    """
    Specialized batcher for vector search queries
    
    INTEGRATION:
        In QueryService (services/retrieval/query_service.py):
        
        def __init__(self):
            self.search_batcher = VectorSearchBatcher(
                vector_store=self.vector_store,
                batch_size=10
            )
        
        async def query_async(
            self,
            text: str,
            top_k: int = 5
        ) -> List[Dict]:
            return await self.search_batcher.search(text, top_k)
    """
    
    def __init__(
        self,
        vector_store: Any,  # PgVectorClient instance
        batch_size: int = 10,
        timeout_ms: int = 50
    ):
        """
        Args:
            vector_store: Vector store with search_batch() method
            batch_size: Max queries per batch
            timeout_ms: Max wait time before processing partial batch
        """
        self.vector_store = vector_store
        self.batch_size = batch_size
        
        # Create batch processor
        self.processor = BatchProcessor(
            process_fn=self._search_batch,
            batch_size=batch_size,
            timeout_ms=timeout_ms
        )
        
        logger.info(
            "VectorSearchBatcher initialized",
            batch_size=batch_size,
            timeout_ms=timeout_ms
        )
    
    def _search_batch(
        self,
        queries: List[tuple]  # (embedding, top_k, filter) tuples
    ) -> List[List[Dict]]:
        """
        Execute batch of vector searches
        
        PostgreSQL can handle multiple queries in single transaction.
        """
        logger.debug("Vector search batch", num_queries=len(queries))
        
        results = []
        for embedding, top_k, filters in queries:
            # Execute search
            matches = self.vector_store.search(
                query_embedding=embedding,
                top_k=top_k,
                filters=filters
            )
            results.append(matches)
        
        return results
    
    async def search(
        self,
        embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict]:
        """
        Vector search (batched)
        
        Args:
            embedding: Query embedding
            top_k: Number of results
            filters: Metadata filters
            
        Returns:
            Search results
        """
        query = (embedding, top_k, filters)
        results = await self.processor.process_item(query)
        return results
    
    def stats(self) -> BatchStats:
        """Get batching statistics"""
        return self.processor.stats


# Example usage
if __name__ == "__main__":
    import random
    
    # Configure logging
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer()
        ]
    )
    
    print("=" * 70)
    print("Batch Processor Demo")
    print("=" * 70)
    
    # Mock embedding function
    def mock_embed_batch(texts: List[str]) -> List[List[float]]:
        """Simulate embedding API call"""
        time.sleep(0.01)  # Simulate network latency
        return [[random.random() for _ in range(4)] for _ in texts]
    
    # Create batch processor
    processor = BatchProcessor(
        process_fn=mock_embed_batch,
        batch_size=8,
        timeout_ms=50
    )
    
    async def demo():
        # Process items individually (will be batched automatically)
        queries = [
            f"Query {i}" for i in range(20)
        ]
        
        print(f"\nProcessing {len(queries)} queries...")
        print("(Batching with size=8, timeout=50ms)\n")
        
        # Submit all queries
        tasks = [processor.process_item(q) for q in queries]
        
        # Wait for results
        results = await asyncio.gather(*tasks)
        
        print(f"\nResults received: {len(results)}")
        print(f"Batch statistics: {processor.stats}")
        
        # Flush remaining
        await processor.flush()
        print(f"After flush: {processor.stats}")
    
    # Run demo
    asyncio.run(demo())
