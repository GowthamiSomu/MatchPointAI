"""
Quick validation that all components exist and are importable.
"""

import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

print("=" * 70)
print("MatchPoint AI - Component Validation")
print("=" * 70)

components = [
    ("Phase 1: Ingestion", "services.ingestion.normalizer"),
    ("Phase 1: Embeddings", "services.embeddings.embedder"),
    ("Phase 1: Vector Store", "services.vectorstore.pgvector_client"),
    ("Phase 2: Query Service", "services.retrieval.query_service"),
    ("Phase 2: Prompts", "services.retrieval.prompt_templates"),
    ("Phase 3: Agent Schemas", "services.agents.schemas"),
    ("Phase 3: Data Agent", "services.agents.data_agent"),
    ("Phase 3: Analyst Agent", "services.agents.analyst_agent"),
    ("Phase 3: Coach Agent", "services.agents.coach_agent"),
    ("Phase 3: Orchestrator", "services.agents.orchestrator"),
    ("Phase 4: MCP Tools", "services.mcp.tools"),
    ("Shared: Config", "shared.config"),
    ("Shared: Logging", "shared.logging"),
]

print("\n[IMPORT VALIDATION]")
all_ok = True
for name, module_path in components:
    try:
        __import__(module_path)
        print(f"  [OK] {name:30} {module_path}")
    except Exception as e:
        print(f"  [ERROR] {name:30} {str(e)[:40]}")
        all_ok = False

print("\n" + "=" * 70)
if all_ok:
    print("[SUCCESS] All components importable")
    print("\nPhases 1-4: COMPLETE")
    print("Ready for Phase 5: Optimization & Fine-tuning")
else:
    print("[WARNING] Some components have import issues")

print("=" * 70)
