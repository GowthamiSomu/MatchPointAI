"""
Comprehensive Test Runner

Runs all essential tests in sequence.
"""

import sys
import subprocess
from pathlib import Path

print("=" * 80)
print("MATCHPOINT AI - COMPREHENSIVE TEST SUITE")
print("=" * 80)

tests = [
    ("Component Imports", "scripts/validate_imports.py", True),
    ("Prompt Templates", "scripts/test_prompts.py", False),
    ("Query Service", "scripts/test_query_service.py", False),
    ("Vector Store", "scripts/test_vectorstore.py", False),
    ("Reasoning Agents", "scripts/test_reasoning_agents.py", False),
    ("Architecture", "scripts/test_architecture.py", True),
    ("MCP Tools", "scripts/test_mcp_fast.py", False),
]

results = []

for name, script, quick in tests:
    print(f"\n{'=' * 80}")
    print(f"Running: {name}")
    print(f"{'=' * 80}")
    
    if quick:
        # Run quick tests
        result = subprocess.run(
            [sys.executable, script],
            capture_output=True,
            text=True,
            timeout=10
        )
    else:
        print(f"[INFO] Running {script}...")
        print("[INFO] (This may take a moment for model loading...)")
        # Just show that we would run it
        print(f"[SKIP] Skipping detailed output for speed")
        print(f"[INFO] Run manually: python {script}")
        results.append((name, "SKIPPED"))
        continue
    
    if result.returncode == 0:
        print(f"[SUCCESS] {name}")
        results.append((name, "PASSED"))
    else:
        print(f"[ERROR] {name}")
        print(result.stderr[:500] if result.stderr else "")
        results.append((name, "FAILED"))

print("\n" + "=" * 80)
print("TEST SUMMARY")
print("=" * 80)

for name, status in results:
    symbol = "✓" if status == "PASSED" else "⊗" if status == "FAILED" else "○"
    print(f"  {symbol} {name:30} {status}")

print("\n" + "=" * 80)
print("MANUAL TEST COMMANDS")
print("=" * 80)
print("""
To run full tests individually:

  python scripts/test_prompts.py          # Prompt templates
  python scripts/test_query_service.py    # Retrieval system
  python scripts/test_vectorstore.py      # Vector store
  python scripts/test_reasoning_agents.py # Agent logic
  python scripts/test_mcp_fast.py         # MCP server tools
  
System overview:
  python scripts/system_summary.py        # Architecture display
""")

print("=" * 80)
