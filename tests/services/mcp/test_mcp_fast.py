"""
Fast MCP Tool Test

Tests MCP tool execution with shared instances.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from services.mcp.tools import MCPTools
from services.mcp.tools import (
    QueryAnalysisInput,
    DataRetrievalInput,
    TacticalAnalysisInput,
    CoachingAdviceInput
)

print("=" * 70)
print("MCP Tools - Fast Test")
print("=" * 70)

print("\nInitializing tools (loading model once)...")
tools = MCPTools()
print("[OK] Tools initialized\n")

# Test 1: Capabilities
print("Test 1: Get Capabilities")
print("-" * 70)
try:
    capabilities = tools.get_capabilities()
    print(f"[OK] Service: {capabilities['service']}")
    print(f"[OK] Version: {capabilities['version']}")
    print(f"[OK] Tools available: {len(capabilities['tools'])}")
    for tool in capabilities['tools']:
        print(f"     - {tool['name']}")
except Exception as e:
    print(f"[ERROR] {e}")
    import traceback
    traceback.print_exc()

# Test 2: Data Retrieval
print("\nTest 2: Retrieve Tennis Data")
print("-" * 70)
try:
    input_data = DataRetrievalInput(
        query="Djokovic serve",
        strategy="statistical",
        limit=3
    )
    result = tools.retrieve_tennis_data(input_data)
    print(f"[OK] Chunks retrieved: {result.chunk_count}")
    print(f"[OK] Confidence: {result.confidence:.2f}")
    print(f"[OK] Strategy used: {result.strategy_used}")
except Exception as e:
    print(f"[ERROR] {e}")
    import traceback
    traceback.print_exc()

# Test 3: Tactical Analysis
print("\nTest 3: Analyze Tactics")
print("-" * 70)
try:
    input_data = TacticalAnalysisInput(
        query="How did Federer win on grass?",
        analysis_type="tactical"
    )
    result = tools.analyze_tactics(input_data)
    print(f"[OK] Analysis type: {result.analysis_type}")
    print(f"[OK] Confidence: {result.confidence:.2f}")
    print(f"[OK] Context used: {result.context_used} chunks")
    print(f"[OK] Analysis length: {len(result.analysis)} chars")
except Exception as e:
    print(f"[ERROR] {e}")
    import traceback
    traceback.print_exc()

# Test 4: Coaching Advice
print("\nTest 4: Provide Coaching")
print("-" * 70)
try:
    input_data = CoachingAdviceInput(
        query="How can I improve my return?",
        focus_area="strategy"
    )
    result = tools.provide_coaching(input_data)
    print(f"[OK] Focus area: {result.focus_area}")
    print(f"[OK] Confidence: {result.confidence:.2f}")
    print(f"[OK] Context used: {result.context_used} chunks")
    print(f"[OK] Advice length: {len(result.advice)} chars")
except Exception as e:
    print(f"[ERROR] {e}")
    import traceback
    traceback.print_exc()

# Test 5: Complete Analysis
print("\nTest 5: Complete Query Analysis")
print("-" * 70)
try:
    input_data = QueryAnalysisInput(
        query="Analyze Nadal's clay court strategy and give me tips"
    )
    result = tools.query_tennis_analysis(input_data)
    print(f"[OK] Agents used: {', '.join(result.agents_used)}")
    print(f"[OK] Confidence: {result.confidence:.2f}")
    print(f"[OK] Chunks retrieved: {result.chunks_retrieved}")
    print(f"[OK] Response length: {len(result.response)} chars")
except Exception as e:
    print(f"[ERROR] {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)
print("MCP Tools Test Complete!")
print("=" * 70)
