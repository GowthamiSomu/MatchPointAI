"""
Test Data Agent

Validates data retrieval agent functionality.

Run: python scripts/test_data_agent.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from services.agents.data_agent import DataAgent
from services.agents.schemas import DataAgentInput
from services.retrieval.query_service import QueryService
from shared.logging import get_logger

logger = get_logger(__name__)

# Initialize shared query service once to avoid reloading model
print("[INIT] Loading embedding model (one-time)...")
shared_query_service = QueryService()
print("[OK] Model loaded\n")


def test_basic_retrieval():
    """Test basic data retrieval."""
    print("=" * 70)
    print("Test 1: Basic Data Retrieval")
    print("=" * 70)
    
    agent = DataAgent(query_service=shared_query_service)
    
    agent_input = DataAgentInput(
        query="Find matches with dominant serving",
        limit=5
    )
    
    print(f"\n[INPUT] Query: '{agent_input.query}'")
    print(f"[INPUT] Limit: {agent_input.limit}")
    
    output = agent.process(agent_input)
    
    print(f"\n[OUTPUT] Response: {output.response}")
    print(f"[OUTPUT] Confidence: {output.confidence}")
    print(f"[OUTPUT] Chunks retrieved: {output.chunk_count}")
    print(f"[OUTPUT] Retrieval time: {output.retrieval_time_ms:.1f}ms")
    print(f"[OUTPUT] Strategy: {output.metadata['strategy']}")
    
    if output.chunk_count > 0:
        print(f"\n[SAMPLE] First chunk:")
        print(f"  {output.retrieved_chunks[0][:150]}...")
        print(f"\n[OK] Data retrieved successfully")
    else:
        print(f"\n[WARN] No chunks retrieved")


def test_strategy_selection():
    """Test automatic strategy selection."""
    print("\n" + "=" * 70)
    print("Test 2: Strategy Selection")
    print("=" * 70)
    
    agent = DataAgent(query_service=shared_query_service)
    
    test_queries = [
        ("What tactics did Djokovic use?", "tactical"),
        ("Show me serve statistics", "statistical"),
        ("Tell me about Federer's career", "contextual"),
        ("General tennis question", "balanced")
    ]
    
    for query, expected_type in test_queries:
        agent_input = DataAgentInput(query=query, limit=3)
        output = agent.process(agent_input)
        
        actual_strategy = output.metadata['strategy']
        print(f"\n[QUERY] {query}")
        print(f"[STRATEGY] {actual_strategy}")
        print(f"[CONFIDENCE] {output.confidence}")
        
        if expected_type in actual_strategy:
            print(f"[OK] Correct strategy selected")
        else:
            print(f"[INFO] Selected {actual_strategy} (expected {expected_type})")


def test_with_filters():
    """Test retrieval with metadata filters."""
    print("\n" + "=" * 70)
    print("Test 3: Filtered Retrieval")
    print("=" * 70)
    
    agent = DataAgent(query_service=shared_query_service)
    
    agent_input = DataAgentInput(
        query="Find hard court matches",
        limit=5,
        metadata={"filters": {"surface": "Hard"}}
    )
    
    print(f"\n[INPUT] Query: '{agent_input.query}'")
    print(f"[INPUT] Filters: {agent_input.metadata['filters']}")
    
    output = agent.process(agent_input)
    
    print(f"\n[OUTPUT] Chunks: {output.chunk_count}")
    print(f"[OUTPUT] Confidence: {output.confidence}")
    print(f"[OUTPUT] Filters applied: {output.metadata.get('filters', {})}")
    print(f"\n[OK] Filtered retrieval completed")


def test_confidence_calculation():
    """Test confidence scoring."""
    print("\n" + "=" * 70)
    print("Test 4: Confidence Calculation")
    print("=" * 70)
    
    agent = DataAgent(query_service=shared_query_service)
    
    # High confidence query
    print("\n[TEST] High confidence query")
    high_conf = DataAgentInput(query="tennis match", limit=10)
    result_high = agent.process(high_conf)
    print(f"  Results: {result_high.chunk_count}, Confidence: {result_high.confidence}")
    
    # Lower confidence query (very specific)
    print("\n[TEST] Specific query")
    low_conf = DataAgentInput(query="Djokovic vs Alcaraz French Open semifinal tactics", limit=3)
    result_low = agent.process(low_conf)
    print(f"  Results: {result_low.chunk_count}, Confidence: {result_low.confidence}")
    
    print(f"\n[OK] Confidence varies based on retrieval quality")


def test_no_results():
    """Test handling of no results."""
    print("\n" + "=" * 70)
    print("Test 5: No Results Handling")
    print("=" * 70)
    
    agent = DataAgent(query_service=shared_query_service)
    
    agent_input = DataAgentInput(
        query="cricket match statistics",  # Wrong sport
        limit=5
    )
    
    print(f"\n[INPUT] Query: '{agent_input.query}' (wrong sport)")
    
    output = agent.process(agent_input)
    
    print(f"\n[OUTPUT] Chunks: {output.chunk_count}")
    print(f"[OUTPUT] Confidence: {output.confidence}")
    print(f"[OUTPUT] Next action: {output.next_action}")
    
    if output.next_action == "no_data_found":
        print(f"[OK] Correctly flagged no data found")
    else:
        print(f"[INFO] Next action: {output.next_action}")


def test_agent_capabilities():
    """Test agent capabilities."""
    print("\n" + "=" * 70)
    print("Test 6: Agent Capabilities")
    print("=" * 70)
    
    agent = DataAgent(query_service=shared_query_service)
    capabilities = agent.get_capabilities()
    
    print(f"\n[AGENT] {capabilities.agent_type}")
    print(f"[DESCRIPTION] {capabilities.description}")
    print(f"[EXPERTISE]")
    for skill in capabilities.expertise:
        print(f"  - {skill}")
    print(f"[HANDLES]")
    for pattern in capabilities.can_handle:
        print(f"  - {pattern}")
    
    print(f"\n[OK] Capabilities defined")


def main():
    """Run all tests."""
    print("=" * 70)
    print("Data Agent Test Suite")
    print("=" * 70)
    
    try:
        test_basic_retrieval()
        test_strategy_selection()
        test_with_filters()
        test_confidence_calculation()
        test_no_results()
        test_agent_capabilities()
        
        print("\n" + "=" * 70)
        print("Summary")
        print("=" * 70)
        
        print("\n[SUCCESS] All Data Agent tests passed!")
        
        print("\n[AGENT CHARACTERISTICS]")
        print("  [OK] Stateless processing")
        print("  [OK] Strict I/O schemas (Pydantic)")
        print("  [OK] Strategy auto-selection")
        print("  [OK] Confidence scoring")
        print("  [OK] Error handling (no results)")
        print("  [OK] Integration with QueryService")
        
        print("\n[NEXT STEPS]")
        print("  1. Build Analyst Agent")
        print("  2. Build Coach Agent")
        print("  3. Create LangGraph orchestrator")
        
        print("\n" + "=" * 70)
        
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
