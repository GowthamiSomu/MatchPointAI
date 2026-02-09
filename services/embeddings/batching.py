"""
Batch Processing Utilities for Embeddings

WHAT: Efficient batching and rate limiting for embedding generation
WHY: Optimize API costs and avoid rate limits
HOW: Groups chunks by size, implements retry logic, tracks progress

Architecture Role:
  - Used by: Embedder for large-scale processing
  - Manages: Batch size optimization, rate limiting, retries
  - Reports: Progress tracking, error handling

Technologies:
  - asyncio for concurrent processing (future enhancement)
  - time.sleep for rate limiting
  - exponential backoff for retries

Debugging:
  - Monitor batch sizes with get_optimal_batch_size()
  - Track progress with ProgressTracker
  - Check retry attempts in logs

Integration:
  - Used by embedder.py for batch processing
  - Config from shared/config.py
  - Logging to structured logs
"""

from typing import List, Any, Optional, Callable, TypeVar
from dataclasses import dataclass
from datetime import datetime
import time

from shared.logging import get_logger

logger = get_logger(__name__)

T = TypeVar('T')


@dataclass
class BatchConfig:
    """
    Configuration for batch processing.
    
    What: Controls how batches are processed
    Why: Optimize for speed vs cost vs rate limits
    
    Fields:
        batch_size: Number of items per batch
        max_tokens_per_batch: Token limit per batch (OpenAI has limits)
        retry_attempts: Number of retries on failure
        retry_delay_seconds: Initial delay between retries (exponential backoff)
        rate_limit_delay_seconds: Delay between batches to avoid rate limits
    """
    batch_size: int = 100
    max_tokens_per_batch: int = 8000
    retry_attempts: int = 3
    retry_delay_seconds: float = 1.0
    rate_limit_delay_seconds: float = 0.1


class ProgressTracker:
    """
    Tracks progress of batch processing.
    
    What: Real-time progress monitoring
    Why: Long-running jobs need visibility
    How: Tracks items processed, batches completed, errors
    
    Example:
        ```python
        tracker = ProgressTracker(total=1000)
        for batch in batches:
            process_batch(batch)
            tracker.update(len(batch))
            print(tracker.get_progress())
        ```
    """
    
    def __init__(self, total: int):
        """
        Initialize progress tracker.
        
        Args:
            total: Total number of items to process
        """
        self.total = total
        self.processed = 0
        self.batches_completed = 0
        self.errors = 0
        self.start_time = datetime.utcnow()
    
    def update(self, count: int = 1, error: bool = False):
        """
        Update progress.
        
        Args:
            count: Number of items processed
            error: Whether this was an error
        """
        self.processed += count
        if error:
            self.errors += count
        else:
            self.batches_completed += 1
    
    def get_progress(self) -> dict:
        """
        Get current progress statistics.
        
        Returns:
            Dict with progress, percentage, rate, etc.
        """
        elapsed = (datetime.utcnow() - self.start_time).total_seconds()
        rate = self.processed / elapsed if elapsed > 0 else 0
        remaining = self.total - self.processed
        eta_seconds = remaining / rate if rate > 0 else 0
        
        return {
            "processed": self.processed,
            "total": self.total,
            "percentage": (self.processed / self.total * 100) if self.total > 0 else 0,
            "batches_completed": self.batches_completed,
            "errors": self.errors,
            "rate_per_second": rate,
            "elapsed_seconds": elapsed,
            "eta_seconds": eta_seconds
        }
    
    def __str__(self) -> str:
        """String representation of progress."""
        progress = self.get_progress()
        return (
            f"{progress['processed']}/{progress['total']} "
            f"({progress['percentage']:.1f}%) - "
            f"{progress['rate_per_second']:.1f}/s - "
            f"ETA: {progress['eta_seconds']:.0f}s"
        )


class BatchProcessor:
    """
    Processes items in batches with retry logic.
    
    What: Generic batch processing with error handling
    Why: Robust processing for API calls and long-running tasks
    How: Splits into batches, retries on failure, tracks progress
    
    Example:
        ```python
        def process_batch(items):
            # Your processing logic
            return [result for item in items]
        
        processor = BatchProcessor(config=BatchConfig(batch_size=50))
        results = processor.process(items, process_batch)
        ```
    """
    
    def __init__(self, config: Optional[BatchConfig] = None):
        """
        Initialize batch processor.
        
        Args:
            config: Batch configuration (uses defaults if None)
        """
        self.config = config or BatchConfig()
        logger.info(
            "BatchProcessor initialized",
            batch_size=self.config.batch_size,
            max_tokens=self.config.max_tokens_per_batch
        )
    
    def process(
        self,
        items: List[T],
        process_fn: Callable[[List[T]], List[Any]],
        token_estimator: Optional[Callable[[T], int]] = None
    ) -> List[Any]:
        """
        Process items in batches.
        
        What: Main batch processing method
        Why: Handles splitting, retries, rate limiting automatically
        How: Iterates through batches, applies process_fn, collects results
        
        Args:
            items: List of items to process
            process_fn: Function that processes a batch and returns results
            token_estimator: Optional function to estimate tokens per item
            
        Returns:
            List of results from all batches
            
        Example:
            ```python
            chunks = [chunk1, chunk2, ...]
            
            def embed_batch(batch):
                return embedder.embed_chunks(batch)
            
            processor = BatchProcessor()
            embedded = processor.process(chunks, embed_batch)
            ```
        """
        if not items:
            logger.warning("No items to process")
            return []
        
        # Create batches
        batches = self._create_batches(items, token_estimator)
        
        logger.info(
            "Starting batch processing",
            total_items=len(items),
            num_batches=len(batches),
            avg_batch_size=len(items) / len(batches)
        )
        
        # Track progress
        tracker = ProgressTracker(total=len(items))
        results = []
        
        for batch_num, batch in enumerate(batches, 1):
            try:
                # Process batch with retries
                batch_results = self._process_batch_with_retry(
                    batch, 
                    process_fn,
                    batch_num
                )
                results.extend(batch_results)
                tracker.update(len(batch))
                
                # Log progress
                if batch_num % 10 == 0 or batch_num == len(batches):
                    logger.info(
                        "Batch processing progress",
                        batch=f"{batch_num}/{len(batches)}",
                        progress=str(tracker)
                    )
                
                # Rate limiting
                if batch_num < len(batches):
                    time.sleep(self.config.rate_limit_delay_seconds)
                    
            except Exception as e:
                logger.error(
                    "Batch processing failed after retries",
                    batch_num=batch_num,
                    error=str(e)
                )
                tracker.update(len(batch), error=True)
                # Continue with next batch instead of failing completely
                continue
        
        final_progress = tracker.get_progress()
        logger.info(
            "Batch processing complete",
            total_items=len(items),
            successful=len(results),
            errors=final_progress['errors'],
            elapsed_seconds=final_progress['elapsed_seconds']
        )
        
        return results
    
    def _create_batches(
        self,
        items: List[T],
        token_estimator: Optional[Callable[[T], int]] = None
    ) -> List[List[T]]:
        """
        Create batches from items, respecting size and token limits.
        
        What: Smart batching based on size and token count
        Why: Avoid hitting API limits while maximizing throughput
        How: Dynamically adjusts batch size based on token estimates
        
        Args:
            items: Items to batch
            token_estimator: Function to estimate tokens per item
            
        Returns:
            List of batches
        """
        if not token_estimator:
            # Simple size-based batching
            batches = []
            for i in range(0, len(items), self.config.batch_size):
                batches.append(items[i:i + self.config.batch_size])
            return batches
        
        # Token-aware batching
        batches = []
        current_batch = []
        current_tokens = 0
        
        for item in items:
            item_tokens = token_estimator(item)
            
            # Check if adding this item would exceed limits
            if (len(current_batch) >= self.config.batch_size or
                current_tokens + item_tokens > self.config.max_tokens_per_batch):
                
                if current_batch:
                    batches.append(current_batch)
                    current_batch = []
                    current_tokens = 0
            
            current_batch.append(item)
            current_tokens += item_tokens
        
        # Add final batch
        if current_batch:
            batches.append(current_batch)
        
        return batches
    
    def _process_batch_with_retry(
        self,
        batch: List[T],
        process_fn: Callable[[List[T]], List[Any]],
        batch_num: int
    ) -> List[Any]:
        """
        Process a batch with exponential backoff retry.
        
        What: Retry logic for transient failures
        Why: API calls can fail temporarily (rate limits, network issues)
        How: Exponential backoff: 1s, 2s, 4s, 8s...
        
        Args:
            batch: Items to process
            process_fn: Processing function
            batch_num: Batch number for logging
            
        Returns:
            Processing results
            
        Raises:
            Exception if all retries fail
        """
        last_error = None
        
        for attempt in range(1, self.config.retry_attempts + 1):
            try:
                return process_fn(batch)
                
            except Exception as e:
                last_error = e
                
                if attempt < self.config.retry_attempts:
                    delay = self.config.retry_delay_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "Batch processing failed, retrying",
                        batch_num=batch_num,
                        attempt=f"{attempt}/{self.config.retry_attempts}",
                        delay_seconds=delay,
                        error=str(e)
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        "Batch processing failed after all retries",
                        batch_num=batch_num,
                        attempts=self.config.retry_attempts,
                        error=str(e)
                    )
        
        raise last_error


def get_optimal_batch_size(
    avg_tokens_per_item: int,
    max_tokens_per_batch: int = 8000,
    max_items_per_batch: int = 100
) -> int:
    """
    Calculate optimal batch size based on token counts.
    
    What: Determine best batch size for given token distribution
    Why: Maximize throughput while respecting API limits
    How: Calculates based on token average and limits
    
    Args:
        avg_tokens_per_item: Average tokens per item
        max_tokens_per_batch: Maximum tokens allowed per batch
        max_items_per_batch: Maximum items allowed per batch
        
    Returns:
        Optimal batch size
        
    Example:
        ```python
        # Items average 50 tokens each
        # OpenAI limit: 8000 tokens per batch
        batch_size = get_optimal_batch_size(50, 8000)
        # Returns: 100 (50 * 100 = 5000 < 8000)
        ```
    """
    if avg_tokens_per_item <= 0:
        return max_items_per_batch
    
    # Calculate max items that fit in token limit
    token_based_max = max_tokens_per_batch // avg_tokens_per_item
    
    # Return minimum of token-based and item-based limits
    optimal = min(token_based_max, max_items_per_batch)
    
    return max(1, optimal)  # At least 1 item per batch
