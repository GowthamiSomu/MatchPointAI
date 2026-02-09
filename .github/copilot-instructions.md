# Copilot Instructions — MatchPoint AI (Production‑Grade Agentic System)

## Purpose of This File
This file is a **strict instruction contract** for GitHub Copilot / Cursor / any coding agent.

The goal is to implement **MatchPoint AI**, a real‑world, production‑grade agentic platform for tennis analytics, using **real data sources**, **Python first**, and **modern agentic best practices**.

This is **NOT a demo project**.
This is **NOT a chatbot**.
This is an **end‑to‑end agentic system** with ingestion, vector stores, agents, memory, MCP, and optimization.

Copilot must follow the rules below exactly.

---

## Communication & Teaching Approach (MANDATORY)

**Context**: The user is learning Python and AI technologies. Copilot must act as an experienced teacher.

**For every component/module created, explain:**
1. **What** — Overall purpose and responsibility
2. **Why** — Why this component exists in the architecture
3. **How** — What technologies/libraries it uses and why
4. **Debugging** — How to test/debug this specific component
5. **Integration** — How it connects to other parts of the system

**Development workflow rules:**
- Build incrementally, one component at a time
- Run and test each component before moving to the next
- Explain entry points (where does execution start?)
- Show what each function/class does
- Demonstrate with simple examples before complexity
- Never assume prior knowledge of libraries or patterns

**Code quality is non‑negotiable:**
- Production‑grade code with best practices
- Comprehensive error handling
- Type hints and docstrings everywhere
- Unit tests for each module

---

## Global Engineering Principles (NON‑NEGOTIABLE)

1. **No mock data**
   - Only real, publicly available tennis data sources
   - If a source is unavailable, fail loudly

2. **Deterministic workflows first, agents second**
   - Pipelines must work without LLMs
   - LLMs are reasoning layers, not control layers

3. **Explicit schemas everywhere**
   - Use Pydantic models
   - No untyped dictionaries crossing service boundaries

4. **No autonomous agent loops**
   - All agent execution must be graph‑controlled
   - No self‑calling or infinite reasoning

5. **Separation of concerns**
   - Ingestion ≠ embeddings ≠ vector store ≠ agents
   - Each service must be independently testable

6. **Production realism over cleverness**
   - Prefer boring, reliable designs
   - Avoid experimental abstractions unless explicitly requested

---

## Target Use Case

Build **MatchPoint AI** — an intelligent tennis analytics and coaching platform that:
- Ingests real tennis data (stats, profiles, match reports, press interviews)
- Builds metadata‑rich vector stores
- Uses agentic reasoning to generate tactical insights
- Exposes APIs via MCP for agent tool usage
- Supports persistent memory and agent‑to‑agent delegation

---

## Technology Stack (STRICT)

- Language: **Python 3.11+**
- Agent framework: **LangGraph (LangChain only where needed)**
- Vector DB: **PostgreSQL + pgvector**
- Embeddings:
  - Default: OpenAI embeddings OR sentence‑transformers (configurable)
- APIs: **FastAPI**
- Memory: Vector store + relational metadata
- MCP: Python MCP server implementation
- Fine‑tuning: LoRA / QLoRA (HuggingFace stack)

---

## Real Data Sources (MANDATORY)

### 1. Match & Player Statistics
- Jeff Sackmann Tennis Datasets
  - https://github.com/JeffSackmann/tennis_atp
  - https://github.com/JeffSackmann/tennis_wta

### 2. Player Profiles
- Wikipedia REST API
  - https://en.wikipedia.org/api/rest_v1/page/summary/{player_name}

### 3. Match Reports & Commentary
- Official tournament sites (ATP, WTA, Grand Slams)
- Public match recap articles

### 4. Press Conferences & Interviews
- Tournament press releases
- Public media interviews (text only)

---

## Repository Structure (MUST FOLLOW)

```
matchpoint-ai/
│
├── services/
│   ├── ingestion/
│   │   ├── sources/
│   │   │   ├── sackmann_loader.py
│   │   │   ├── wikipedia_loader.py
│   │   │   └── web_scraper.py
│   │   ├── parsers/
│   │   │   ├── csv_parser.py
│   │   │   ├── wiki_parser.py
│   │   │   └── html_parser.py
│   │   ├── normalizer.py
│   │   └── pipeline.py
│   │
│   ├── embeddings/
│   │   ├── embedder.py
│   │   └── batching.py
│   │
│   ├── vectorstore/
│   │   ├── pgvector_client.py
│   │   └── schemas.py
│   │
│   ├── retrieval/
│   │   └── query_service.py
│   │
│   ├── agents/
│   │   ├── analyst_agent.py
│   │   ├── coach_agent.py
│   │   ├── data_agent.py
│   │   ├── memory_agent.py
│   │   └── orchestrator.py
│   │
│   ├── mcp/
│   │   ├── server.py
│   │   └── tools.py
│   │
│   └── api/
│       └── app.py
│
├── shared/
│   ├── config.py
│   ├── logging.py
│   └── utils.py
│
├── scripts/
│   ├── ingest_sackmann.py
│   ├── ingest_wikipedia.py
│   └── run_pipeline.py
│
├── tests/
├── requirements.txt
└── README.md
```

Copilot must **not** collapse or simplify this structure.

---

## Phase‑by‑Phase Implementation Contract

### Phase 1 — Data Ingestion & Vectorization
Copilot must:
- Implement Sackmann CSV ingestion
- Normalize match and player data
- Chunk documents into:
  - statistical chunks
  - tactical analysis chunks
  - psychological/context chunks
- Generate embeddings in batches
- Persist vectors in pgvector with metadata filters

### Phase 2 — Retrieval & Prompt Engineering
Copilot must:
- Implement hybrid retrieval (vector + metadata)
- Build prompt templates (zero‑shot, few‑shot)
- Support prompt versioning

### Phase 3 — Agent Graph & Memory
Copilot must:
- Implement LangGraph‑based orchestration
- Build agents with strict input/output schemas
- Implement persistent memory (short + long term)

### Phase 4 — MCP Integration
Copilot must:
- Expose internal APIs via MCP server
- Allow agents to discover and call tools
- Enforce auth, rate limits, and schema validation

### Phase 5 — Optimization & Fine‑Tuning
Copilot must:
- Implement caching and batching
- Add evaluation hooks
- Demonstrate LoRA / QLoRA fine‑tuning

---

## Agent Design Rules

- Agents are **stateless processors**
- Memory writes are explicit
- Agent delegation must carry confidence + assumptions
- No agent may call another agent directly without orchestration

---

## Performance & Cost Constraints

- Embedding calls must be batched
- Retrieval must support filters
- Prompt caching is mandatory
- Token budgets must be configurable

---

## How Copilot Should Behave

When implementing code, Copilot must:
- Prefer clarity over cleverness
- Add comments explaining architectural intent
- Never hallucinate data
- Never invent APIs or datasets
- Ask for human confirmation only when absolutely necessary

---

## Final Instruction

This repository should look like something built by:
- A senior ML/platform engineer
- With real production experience
- Designing for maintainability, scale, and correctness

If unsure, **choose the more boring, reliable option**.

