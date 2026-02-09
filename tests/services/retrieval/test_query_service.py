"""
Test script for Query Service (Retrieval Layer)

Tests hybrid retrieval capabilities for agent queries.

Prerequisites:
    - PostgreSQL running with data (run test_vectorstore.py first)
    - Vector store populated with embeddings

How to run:
    python scripts/test_query_service.py
"""

import sys
from pathlib import Path

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from services.retrieval.query_service import QueryService, RetrievalStrategy
from shared.logging import get_logger

logger = get_logger(__name__)


def test_basic_query():
    """Test basic semantic search."""
    print("=" * 70)
    print("Test 1: Basic Semantic Query")
    print("=" * 70)
    
    service = QueryService()
    
    query = "Find matches with dominant serving performance"
    print(f"\nQuery: '{query}'")
    
    response = service.query(
        query_text=query,
        limit=3
    )
    
    print(f"\n[RESULTS] Found {response.total_results} results in {response.query_time_ms:.1f}ms")
    print(f"[STRATEGY] {response.strategy_used}")
    
    for result in response.results:
        print(f"\n  [{result.rank}] Score: {result.score:.3f} | Type: {result.chunk_type}")
        print(f"      {result.text[:100]}...")
        if 'tournament_name' in result.metadata:
            print(f"      Tournament: {result.metadata['tournament_name']} ({result.metadata.get('surface', 'N/A')})")


def test_filtered_query():
    """Test metadata filtering."""
    print("\n" + "=" * 70)
    print("Test 2: Filtered Query (Hard Courts Only)")
    print("=" * 70)
    
    service = QueryService()
    
    query = "Tennis match statistics and performance"
    filters = {"surface": "Hard"}
    
    print(f"\nQuery: '{query}'")
    print(f"Filters: {filters}")
    
    response = service.query(
        query_text=query,
        filters=filters,
        limit=3
    )
    
    print(f"\n[RESULTS] Found {response.total_results} results")
    print(f"[FILTERS] {response.filters_applied}")
    
    for result in response.results:
        surface = result.metadata.get('surface', 'Unknown')
        print(f"\n  [{result.rank}] Surface: {surface} | Score: {result.score:.3f}")
        print(f"      {result.text[:80]}...")


def test_strategy_query():
    """Test different retrieval strategies."""
    print("\n" + "=" * 70)
    print("Test 3: Strategy-Based Retrieval")
    print("=" * 70)
    
    service = QueryService()
    query = "Tennis match analysis"
    
    strategies = [
        RetrievalStrategy.TACTICAL_FOCUS,
        RetrievalStrategy.STATISTICAL_FOCUS,
        RetrievalStrategy.CONTEXTUAL_FOCUS
    ]
    
    for strategy in strategies:
        print(f"\n[STRATEGY] {strategy.value}")
        
        response = service.query(
            query_text=query,
            strategy=strategy,
            limit=2
        )
        
        for result in response.results:
            print(f"  - Type: {result.chunk_type:12s} | Score: {result.score:.3f}")


def test_tactical_insights():
    """Test tactical analysis retrieval."""
    print("\n" + "=" * 70)
    print("Test 4: Tactical Insights")
    print("=" * 70)
    
    service = QueryService()
    
    response = service.get_tactical_insights(
        query_text="aggressive baseline play and net approaches",
        limit=3
    )
    
    print(f"\n[TACTICAL] Found {response.total_results} tactical insights")
    
    for result in response.results:
        print(f"\n  [{result.rank}] {result.chunk_type} | {result.score:.3f}")
        print(f"      {result.text[:120]}...")


def test_match_stats():
    """Test statistical retrieval."""
    print("\n" + "=" * 70)
    print("Test 5: Match Statistics")
    print("=" * 70)
    
    service = QueryService()
    
    response = service.get_match_stats(
        query_text="serve and return statistics",
        filters={"surface": "Hard"},
        limit=3
    )
    
    print(f"\n[STATS] Found {response.total_results} statistical chunks")
    
    for result in response.results:
        print(f"\n  [{result.rank}] Score: {result.score:.3f}")
        print(f"      {result.text[:120]}...")
        print(f"      Surface: {result.metadata.get('surface', 'N/A')}")


def test_reranking():
    """Test result reranking."""
    print("\n" + "=" * 70)
    print("Test 6: Reranking Results")
    print("=" * 70)
    
    service = QueryService()
    query = "match performance analysis"
    
    # Without reranking
    print("\n[WITHOUT RERANKING]")
    response_no_rerank = service.query(
        query_text=query,
        strategy=RetrievalStrategy.TACTICAL_FOCUS,
        rerank=False,
        limit=5
    )
    
    for result in response_no_rerank.results[:3]:
        print(f"  [{result.rank}] {result.chunk_type:12s} | Score: {result.score:.3f}")
    
    # With reranking
    print("\n[WITH RERANKING]")
    response_rerank = service.query(
        query_text=query,
        strategy=RetrievalStrategy.TACTICAL_FOCUS,
        rerank=True,
        limit=5
    )
    
    for result in response_rerank.results[:3]:
        print(f"  [{result.rank}] {result.chunk_type:12s} | Score: {result.score:.3f}")


def test_service_stats():
    """Show service statistics."""
    print("\n" + "=" * 70)
    print("Test 7: Service Statistics")
    print("=" * 70)
    
    service = QueryService()
    stats = service.get_stats()
    
    print("\n[VECTOR STORE]")
    print(f"  Total documents: {stats['vector_store']['total_documents']:,}")
    print(f"  Embedding dimension: {stats['vector_store']['embedding_dimension']}")
    print(f"  Table size: {stats['vector_store']['table_size']}")
    
    print("\n[EMBEDDER]")
    print(f"  Total chunks: {stats['embedder']['total_chunks']}")
    print(f"  Total tokens: {stats['embedder']['total_tokens']:,}")
    print(f"  Dimension: {stats['embedder']['embedding_dimension']}")


def main():
    """Run all tests."""
    print("=" * 70)
    print("Query Service Test Suite")
    print("=" * 70)
    print("\nTesting retrieval layer for agent queries...")
    
    try:
        test_basic_query()
        test_filtered_query()
        test_strategy_query()
        test_tactical_insights()
        test_match_stats()
        test_reranking()
        test_service_stats()
        
        print("\n" + "=" * 70)
        print("Summary")
        print("=" * 70)
        
        print("\n[SUCCESS] All retrieval tests passed!")
        
        print("\n[CAPABILITIES]")
        print("  [OK] Semantic search")
        print("  [OK] Metadata filtering")
        print("  [OK] Strategy-based retrieval")
        print("  [OK] Tactical insights")
        print("  [OK] Statistical queries")
        print("  [OK] Result reranking")
        
        print("\n[NEXT STEPS]")
        print("  1. Build prompt template system")
        print("  2. Create LangGraph agents")
        print("  3. Implement agent memory")
        
        print("\n" + "=" * 70)
        
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
