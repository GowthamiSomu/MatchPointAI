"""FastAPI application entry point.

Exposes endpoints for querying agents, retrieving data, and managing the system.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

from services.agents.orchestrator import AgentOrchestrator
from services.agents.schemas import GraphState, AgentInput, AgentOutput
from services.retrieval.query_service import TennisQueryService
from services.vectorstore.pgvector_client import PgVectorClient
from shared.logging import configure_logging, get_logger
from shared.config import settings

# Configure logging on startup
configure_logging()
logger = get_logger(__name__)

app = FastAPI(
    title="MatchPoint AI",
    description="Production-grade agentic platform for tennis analytics",
    version="0.1.0",
)

# CORS middleware for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    database_connected: bool
    vector_store_documents: int


class QueryRequest(BaseModel):
    """Request for agent query."""
    query: str
    session_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class RetrievalRequest(BaseModel):
    """Request for data retrieval."""
    query: str
    limit: int = 10
    filters: Optional[Dict[str, Any]] = None


class RetrievalResponse(BaseModel):
    """Response for data retrieval."""
    results: List[Dict[str, Any]]
    total_results: int
    query_time_ms: float


# Initialize services on startup
orchestrator: Optional[AgentOrchestrator] = None
query_service: Optional[TennisQueryService] = None
vectorstore: Optional[PgVectorClient] = None


@app.on_event("startup")
async def startup_event():
    """Initialize services on application startup."""
    global orchestrator, query_service, vectorstore
    
    logger.info("Initializing API services")
    
    try:
        # Initialize vector store
        vectorstore = PgVectorClient()
        if not vectorstore.test_connection():
            logger.error("PostgreSQL connection failed")
            vectorstore = None
        else:
            logger.info("PostgreSQL connected successfully")
        
        # Initialize query service
        if vectorstore:
            query_service = TennisQueryService(vectorstore_client=vectorstore)
            logger.info("Query service initialized")
        
        # Initialize orchestrator
        orchestrator = AgentOrchestrator()
        logger.info("Agent orchestrator initialized")
        
    except Exception as e:
        logger.error("Failed to initialize services", error=str(e), exc_info=True)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint with database status."""
    db_connected = False
    doc_count = 0
    
    if vectorstore:
        try:
            db_connected = vectorstore.test_connection()
            if db_connected:
                stats = vectorstore.get_stats()
                doc_count = stats.get("total_documents", 0)
        except Exception:
            pass
    
    return HealthResponse(
        status="healthy" if db_connected else "degraded",
        version="0.1.0",
        database_connected=db_connected,
        vector_store_documents=doc_count
    )


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "MatchPoint AI API",
        "version": "0.1.0",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "query": "/api/v1/query",
            "retrieve": "/api/v1/retrieve",
            "stats": "/api/v1/stats"
        }
    }


# ============================================================================
# AGENT ENDPOINTS (Phase 3)
# ============================================================================

@app.post("/api/v1/query", response_model=AgentOutput)
async def query_agents(request: QueryRequest):
    """
    Query the multi-agent system.
    
    Routes query through orchestrator which delegates to specialized agents.
    """
    if not orchestrator:
        raise HTTPException(status_code=503, detail="Agent orchestrator not initialized")
    
    try:
        # Create agent input
        agent_input = AgentInput(
            query=request.query,
            session_id=request.session_id or "default",
            metadata=request.metadata or {}
        )
        
        # Execute agent graph
        result = orchestrator.run(agent_input)
        
        return result
        
    except Exception as e:
        logger.error("Agent query failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Agent query failed: {str(e)}")


# ============================================================================
# RETRIEVAL ENDPOINTS (Phase 2)
# ============================================================================

@app.post("/api/v1/retrieve", response_model=RetrievalResponse)
async def retrieve_data(request: RetrievalRequest):
    """
    Retrieve tennis data from vector store.
    
    Performs semantic search with optional metadata filters.
    """
    if not query_service:
        raise HTTPException(status_code=503, detail="Query service not initialized")
    
    try:
        import time
        start_time = time.time()
        
        # Execute query
        search_results = query_service.search(
            query_text=request.query,
            limit=request.limit,
            filters=request.filters
        )
        
        query_time_ms = (time.time() - start_time) * 1000
        
        # Convert to response format
        results = [
            {
                "text": result.document.text,
                "metadata": result.document.metadata,
                "chunk_type": result.document.chunk_type,
                "similarity_score": result.similarity_score,
                "rank": result.rank
            }
            for result in search_results.results
        ]
        
        return RetrievalResponse(
            results=results,
            total_results=search_results.total_results,
            query_time_ms=query_time_ms
        )
        
    except Exception as e:
        logger.error("Retrieval failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")


@app.get("/api/v1/stats")
async def get_stats():
    """Get vector store statistics."""
    if not vectorstore:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    
    try:
        stats = vectorstore.get_stats()
        return {
            "status": "ok",
            "stats": stats
        }
    except Exception as e:
        logger.error("Stats retrieval failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Stats retrieval failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "services.api.app:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.api.reload,
    )
