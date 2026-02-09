# MatchPoint AI

Production-grade agentic platform for tennis analytics using real data sources.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16+-green.svg)](https://www.postgresql.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.0+-orange.svg)](https://github.com/langchain-ai/langgraph)

## Architecture

Complete, production-ready agentic system implementing all 5 phases:

### ✅ Phase 1: Data Ingestion & Vectorization
- Real tennis data from Sackmann datasets (ATP/WTA match stats)
- Wikipedia player profiles
- 75 documents indexed in PostgreSQL + pgvector
- Embeddings: sentence-transformers (all-MiniLM-L6-v2, 384 dims)

### ✅ Phase 2: Retrieval & Prompt Engineering
- 4 retrieval strategies (semantic, hybrid, metadata, tactical)
- 6 prompt templates (tactical analysis, match summaries, coaching)
- Hybrid search (vector + metadata filters)
- Query optimization (~20-30ms per search)

### ✅ Phase 3: Multi-Agent System & Memory
- **LangGraph Orchestrator**: 5-node graph with conditional routing
- **3 Specialized Agents**:
  - `DataAgent`: Retrieval specialist
  - `AnalystAgent`: Tactical analysis
  - `CoachAgent`: Coaching advice
- Persistent memory (short + long term)
- Deterministic workflows (no autonomous loops)

### ✅ Phase 4: MCP Integration
- Python MCP server (stdio transport)
- 5 tools exposed:
  - `query_tennis_analysis`
  - `retrieve_tennis_data`
  - `analyze_tactics`
  - `provide_coaching`
  - `get_capabilities`
- Schema validation with Pydantic
- Ready for agent-to-agent communication

### Phase 5: Optimization & Fine-Tuning
- Embedding cache with LRU/Redis support
- Batch processing for efficiency
- RAGAS evaluation metrics
- LoRA/QLoRA fine-tuning infrastructure

## Project Structure

```
matchpoint-ai/
├── services/              # Core application services
│   ├── agents/           # Multi-agent system (Analyst, Coach, Data, Orchestrator)
│   ├── api/              # FastAPI REST endpoints
│   ├── embeddings/       # Embedding generation
│   ├── ingestion/        # Data ingestion pipelines
│   ├── mcp/              # Model Context Protocol server
│   ├── optimization/     # Caching, batching, evaluation
│   ├── retrieval/        # Query service and prompts
│   └── vectorstore/      # PostgreSQL + pgvector client
│
├── shared/               # Shared utilities
│   ├── config.py         # Configuration management
│   └── logging.py        # Structured logging
│
├── tests/                # Test suite
│   ├── services/         # Service-specific tests
│   │   ├── agents/       # Agent tests
│   │   ├── mcp/          # MCP tests
│   │   ├── optimization/ # Optimization tests
│   │   ├── retrieval/    # Retrieval tests
│   │   └── vectorstore/  # Vector store tests
│   ├── integration/      # Integration tests
│   └── unit/             # Unit tests
│
├── scripts/              # Operational scripts
│   ├── ingest_sackmann.py    # Data ingestion
│   ├── run_all_tests.py      # Test runner
│   ├── validate_imports.py   # Import validation
│   └── tools/                # Development tools
│       ├── finetune_demo.py  # Fine-tuning demo
│       └── system_summary.py # System diagnostics
│
├── docs/                 # Documentation (gitignored)
├── data/                 # Data storage (gitignored)
├── .env                  # Environment config (gitignored)
├── .env.example          # Environment template
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Quick Start

### Prerequisites
- Python 3.11+
- PostgreSQL 15+ with pgvector extension
- Redis (optional, for caching)
- Google Gemini API key or Ollama (local)

### Installation

1. Clone the repository
```bash
git clone <repository-url>
cd MatchPointAI
```

2. Create virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Configure environment
```bash
cp .env.example .env
# Edit .env with your configuration:
# - GOOGLE_API_KEY=... (for Gemini)
# - POSTGRES_PASSWORD=...
# - REDIS_ENABLED=true (if using Docker)
```

5. Setup PostgreSQL with pgvector
```sql
CREATE DATABASE matchpoint_ai;
\c matchpoint_ai
CREATE EXTENSION vector;
```

6. Start services (optional)
```bash
docker-compose up -d  # PostgreSQL + Redis
```

## Usage

### Data Ingestion

Ingest Sackmann tennis datasets:
```bash
python scripts/ingest_sackmann.py
```

### Run Tests

```bash
# All tests
pytest

# Specific service tests
pytest tests/services/agents/
pytest tests/services/retrieval/

# Integration tests
pytest tests/integration/
```

### Run the API

```bash
uvicorn services.api.app:app --reload
```

### Run the MCP Server

```bash
python services/mcp/server.py
```

## Development

### Code Quality
```bash
# Formatting
black .
ruff check .

# Type checking
mypy services/

# Import validation
python scripts/validate_imports.py
```

### System Diagnostics
```bash
python scripts/tools/system_summary.py
```

## Design Principles

1. **No mock data** — Only real, publicly available sources
2. **Deterministic workflows first** — Pipelines work without LLMs
3. **Explicit schemas** — Pydantic models everywhere
4. **No autonomous loops** — Graph-controlled execution
5. **Separation of concerns** — Each service independently testable
6. **Production realism** — Boring, reliable designs

## Data Sources

- **Match/Player Stats**: [Jeff Sackmann Tennis Datasets](https://github.com/JeffSackmann/tennis_atp)
- **Player Profiles**: Wikipedia REST API
- **Match Reports**: ATP/WTA official sites
- **Press Interviews**: Public tournament media

## License

MIT
