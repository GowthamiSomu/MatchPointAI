"""
Test Optimization Components

Validates Phase 5 optimization features:
- Embedding cache (LRU + Redis)
- Batch processing
- Evaluation metrics
"""

import sys
import os
import time
import asyncio
from typing import List
import pytest

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Test imports
try:
    from services.optimization.embedding_cache import (
        EmbeddingCache,
        LRUCache,
        CacheStats
    )
    from services.optimization.batch_processor import (
        BatchProcessor,
        BatchStats
    )
    from services.optimization.evaluator import (
        ResponseEvaluator,
        EvaluationMetrics,
        EvaluationLogger
    )
    
    print("✓ All optimization modules imported successfully")
    
except ImportError as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)


def test_embedding_cache():
    """Test embedding cache functionality"""
    print("\n" + "=" * 70)
    print("Test 1: Embedding Cache")
    print("=" * 70)
    
    # Create cache
    cache = EmbeddingCache(
        backend="lru",
        max_size=100,
        ttl_seconds=60
    )
    
    # Test cache misses
    queries = [
        "Djokovic serve patterns",
        "Nadal forehand tactics",
        "Federer backhand slice"
    ]
    
    print("\nFirst pass (all misses):")
    for query in queries:
        result = cache.get(query)
        assert result is None, f"Expected cache miss for: {query}"
        
        # Store embedding
        embedding = [0.1, 0.2, 0.3, 0.4]
        cache.set(query, embedding)
        print(f"  MISS: {query}")
    
    # Test cache hits
    print("\nSecond pass (all hits):")
    for query in queries:
        result = cache.get(query)
        assert result is not None, f"Expected cache hit for: {query}"
        assert result == [0.1, 0.2, 0.3, 0.4]
        print(f"  HIT:  {query}")
    
    # Check stats
    stats = cache.stats()
    print(f"\nCache Stats: {stats}")
    assert stats.hits == 3, f"Expected 3 hits, got {stats.hits}"
    assert stats.misses == 3, f"Expected 3 misses, got {stats.misses}"
    assert stats.hit_rate == 0.5, f"Expected 50% hit rate, got {stats.hit_rate}"
    
    # Test eviction
    print("\nTesting eviction (max_size=3, adding 4th item):")
    cache2 = EmbeddingCache(backend="lru", max_size=3, ttl_seconds=60)
    
    items = ["A", "B", "C", "D"]
    for item in items:
        cache2.set(item, [1.0])
    
    # A should be evicted
    assert cache2.get("A") is None, "Expected A to be evicted"
    assert cache2.get("B") is not None, "Expected B to still be cached"
    assert cache2.get("D") is not None, "Expected D to be cached"
    print("  ✓ LRU eviction working correctly")
    
    # Test TTL expiration
    print("\nTesting TTL expiration:")
    cache3 = EmbeddingCache(backend="lru", max_size=10, ttl_seconds=1)
    cache3.set("test", [1.0])
    
    assert cache3.get("test") is not None, "Should be cached initially"
    time.sleep(1.5)  # Wait for expiration (1.5s > 1s TTL)
    assert cache3.get("test") is None, "Should be expired after TTL"
    print("  ✓ TTL expiration working correctly")
    
    print("\n[OK] Embedding Cache tests passed!")


@pytest.mark.integration
@pytest.mark.timeout(10)  # 10 second timeout for async operations
def test_batch_processor():
    """Test batch processing"""
    print("\n" + "=" * 70)
    print("Test 2: Batch Processor")
    print("=" * 70)
    
    # Mock function that processes batches
    def mock_process(items: List[str]) -> List[str]:
        """Simulate batch processing"""
        time.sleep(0.01)  # Simulate work
        return [f"processed_{item}" for item in items]
    
    # Create processor
    processor = BatchProcessor(
        process_fn=mock_process,
        batch_size=8,
        timeout_ms=50
    )
    
    async def run_test():
        # Process items individually (will be batched)
        queries = [f"query_{i}" for i in range(20)]
        
        print(f"\nProcessing {len(queries)} items...")
        print("(Batch size=8, timeout=50ms)")
        
        # Submit all queries
        tasks = [processor.process_item(q) for q in queries]
        
        # Wait for results
        start_time = time.time()
        results = await asyncio.gather(*tasks)
        elapsed_ms = (time.time() - start_time) * 1000
        
        print(f"\nResults:")
        print(f"  Items processed: {len(results)}")
        print(f"  Time: {elapsed_ms:.1f}ms")
        
        # Verify results
        for i, result in enumerate(results):
            expected = f"processed_query_{i}"
            assert result == expected, f"Expected {expected}, got {result}"
        
        # Check stats
        stats = processor.stats
        print(f"  Batches: {stats.total_batches}")
        print(f"  Avg batch size: {stats.avg_batch_size:.1f}")
        
        assert stats.total_batches > 0, "Should have processed batches"
        assert stats.total_items == 20, "Should process all items"
        
        # Flush remaining
        await processor.flush()
        
        return stats
    
    # Run async test
    stats = asyncio.run(run_test())
    
    print("\n[OK] Batch Processor tests passed!")


def test_response_evaluator():
    """Test evaluation metrics"""
    print("\n" + "=" * 70)
    print("Test 3: Response Evaluator")
    print("=" * 70)
    
    # Create evaluator
    print("\nInitializing evaluator...")
    try:
        evaluator = ResponseEvaluator()
        print("  ✓ Evaluator initialized")
    except Exception as e:
        print(f"  ⚠ Skipping (sentence-transformers not available): {e}")
        print("\n[SKIP] Response Evaluator tests (install sentence-transformers)")
        return
    
    # Test data
    query = "What is Djokovic's serve pattern on break points?"
    
    response = """
    Djokovic typically targets the opponent's backhand on break points,
    serving at 65% first serve percentage with an average speed of 120 mph.
    He uses a mix of slice and topspin serves to keep opponents off balance.
    """
    
    retrieved_context = [
        {
            "content": "Djokovic's serve strategy focuses on the backhand side, "
                      "especially in pressure situations. His first serve percentage "
                      "on break points is 65%.",
            "metadata": {"player": "Djokovic", "category": "serve"}
        },
        {
            "content": "Against right-handed opponents, Djokovic serves wide to "
                      "the backhand to set up his forehand. Average speed 120 mph.",
            "metadata": {"player": "Djokovic", "category": "tactics"}
        }
    ]
    
    ground_truth = "Djokovic serves to the backhand on break points with 65% first serve rate."
    
    # Evaluate
    print("\nEvaluating response...")
    metrics = evaluator.evaluate(
        query=query,
        response=response,
        retrieved_context=retrieved_context,
        ground_truth=ground_truth
    )
    
    print(f"\nMetrics:")
    print(f"  Overall Score: {metrics.overall_score:.2f}")
    print(f"  Faithfulness: {metrics.faithfulness:.2f}")
    print(f"  Answer Relevance: {metrics.answer_relevance:.2f}")
    print(f"  Context Precision: {metrics.context_precision:.2f}")
    print(f"  Context Recall: {metrics.context_recall:.2f}")
    print(f"  Has Player Names: {metrics.has_player_names}")
    print(f"  Has Statistics: {metrics.has_statistics}")
    print(f"  Has Tactical Keywords: {metrics.has_tactical_keywords}")
    
    # Verify metrics
    assert 0.0 <= metrics.faithfulness <= 1.0, "Faithfulness out of range"
    assert 0.0 <= metrics.answer_relevance <= 1.0, "Relevance out of range"
    assert 0.0 <= metrics.context_precision <= 1.0, "Precision out of range"
    assert 0.0 <= metrics.context_recall <= 1.0, "Recall out of range"
    assert 0.0 <= metrics.overall_score <= 1.0, "Overall score out of range"
    
    # Check custom metrics
    assert metrics.has_player_names, "Should detect player name (Djokovic)"
    assert metrics.has_statistics, "Should detect statistics (65%, 120 mph)"
    assert metrics.has_tactical_keywords, "Should detect tactical keywords (serve)"
    
    # Test evaluation logger
    print("\nTesting evaluation logger...")
    import os
    log_file = "test_eval.jsonl"
    
    # Remove old log if exists
    if os.path.exists(log_file):
        os.remove(log_file)
    
    logger_inst = EvaluationLogger(log_file=log_file)
    logger_inst.log(metrics)
    
    # Verify log file
    assert os.path.exists(log_file), "Log file should be created"
    
    # Load and verify
    loaded_metrics = logger_inst.load_all()
    assert len(loaded_metrics) == 1, "Should load 1 metric"
    assert loaded_metrics[0].query == query, "Query should match"
    
    # Calculate averages
    averages = logger_inst.get_average_scores()
    assert "overall" in averages, "Should have overall score"
    assert "faithfulness" in averages, "Should have faithfulness score"
    
    print(f"  ✓ Evaluation logged to {log_file}")
    print(f"  ✓ Average scores calculated: {averages}")
    
    # Cleanup
    os.remove(log_file)
    
    print("\n[OK] Response Evaluator tests passed!")


def main():
    """Run all optimization tests"""
    print("=" * 70)
    print("Optimization Components Test Suite")
    print("=" * 70)
    
    tests = [
        ("Embedding Cache", test_embedding_cache),
        ("Batch Processor", test_batch_processor),
        ("Response Evaluator", test_response_evaluator)
    ]
    
    passed = 0
    failed = 0
    skipped = 0
    
    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except AssertionError as e:
            print(f"\n❌ {name} FAILED: {e}")
            failed += 1
        except Exception as e:
            if "SKIP" in str(e):
                skipped += 1
            else:
                print(f"\n❌ {name} ERROR: {e}")
                failed += 1
    
    # Summary
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)
    print(f"  Passed:  {passed}")
    print(f"  Failed:  {failed}")
    print(f"  Skipped: {skipped}")
    print(f"  Total:   {len(tests)}")
    
    if failed == 0:
        print("\n✓ All tests passed!")
        return 0
    else:
        print(f"\n❌ {failed} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
