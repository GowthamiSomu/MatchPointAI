"""
Query Service — Retrieval Layer for Agent Queries

Production-grade retrieval service that bridges agents and the vector store.

Architecture:
    Agent → QueryService → VectorStore → Results
    
Key Responsibilities:
    1. Hybrid retrieval (vector similarity + metadata filtering)
    2. Query optimization and reranking
    3. Result formatting for agent consumption
    4. Query strategy selection

What this does:
    - Accepts natural language queries from agents
    - Applies metadata filters (surface, tournament, player, year, etc.)
    - Performs semantic similarity search
    - Reranks results by relevance
    - Returns structured, agent-ready results

Why this exists:
    - Agents need a simple, high-level query interface
    - Separates retrieval logic from vector store implementation
    - Enables query optimization and caching
    - Provides consistent result formatting

How to use:
    ```python
    from services.retrieval.query_service import QueryService
    
    # Initialize
    service = QueryService()
    
    # Simple query
    results = service.query(
        query_text="Find matches with dominant serving",
        limit=10
    )
    
    # Filtered query
    results = service.query(
        query_text="Clay court tactical patterns",
        filters={"surface": "Clay", "year": 2024},
        limit=5
    )
    
    # Strategic query with reranking
    results = service.query(
        query_text="How did Djokovic beat Alcaraz?",
        strategy="tactical_focus",
        rerank=True,
        limit=10
    )
    ```

Debugging:
    - Check query.log for all queries and timings
    - Use service.get_stats() to see cache hit rates
    - Set log_queries=True to see query analysis
"""

from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from enum import Enum

from services.vectorstore.pgvector_client import PgVectorClient, SearchResponse
from services.embeddings.embedder import Embedder
from shared.logging import get_logger

logger = get_logger(__name__)


class RetrievalStrategy(Enum):
    """
    Query strategies for different agent needs.
    
    BALANCED: Mix of statistical and tactical chunks
    TACTICAL_FOCUS: Prioritize tactical analysis
    STATISTICAL_FOCUS: Prioritize match statistics
    CONTEXTUAL_FOCUS: Prioritize player profiles and context
    """
    BALANCED = "balanced"
    TACTICAL_FOCUS = "tactical_focus"
    STATISTICAL_FOCUS = "statistical_focus"
    CONTEXTUAL_FOCUS = "contextual_focus"


@dataclass
class QueryResult:
    """
    Agent-ready search result.
    
    Attributes:
        text: Retrieved content
        chunk_type: Type of chunk (statistical, tactical, contextual)
        score: Similarity score (0-1)
        metadata: Additional context (tournament, players, surface, etc.)
        rank: Result position
    """
    text: str
    chunk_type: str
    score: float
    metadata: Dict[str, Any]
    rank: int


@dataclass
class QueryResponse:
    """
    Complete query response with results and metadata.
    
    Attributes:
        results: List of QueryResult objects
        total_results: Number of results returned
        query_time_ms: Time taken for query
        strategy_used: Retrieval strategy applied
        filters_applied: Metadata filters used
    """
    results: List[QueryResult]
    total_results: int
    query_time_ms: float
    strategy_used: str
    filters_applied: Dict[str, Any]


class QueryService:
    """
    Retrieval service for agent queries.
    
    This is the main interface agents use to retrieve tennis data.
    Handles query embedding, filtering, search, and result formatting.
    """
    
    def __init__(
        self,
        embedding_provider: str = "local",
        embedding_model: Optional[str] = None
    ):
        """
        Initialize query service.
        
        Args:
            embedding_provider: "local" or "openai"
            embedding_model: Model name (auto-detected if None)
        """
        self.vector_store = PgVectorClient()
        self.embedder = Embedder(provider=embedding_provider, model_name=embedding_model)
        
        logger.info(
            "QueryService initialized",
            embedding_provider=embedding_provider,
            embedding_model=self.embedder.model_name
        )
    
    def query(
        self,
        query_text: str,
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        strategy: RetrievalStrategy = RetrievalStrategy.BALANCED,
        similarity_threshold: float = 0.0,
        rerank: bool = False
    ) -> QueryResponse:
        """
        Execute agent query with hybrid retrieval.
        
        What this does:
            1. Embeds the query text
            2. Applies metadata filters
            3. Performs vector similarity search
            4. Optionally reranks results
            5. Formats for agent consumption
        
        Args:
            query_text: Natural language query
            limit: Maximum results to return
            filters: Metadata filters (surface, year, player, etc.)
            strategy: Retrieval strategy for chunk type weighting
            similarity_threshold: Minimum similarity score (0-1)
            rerank: Whether to rerank by relevance
        
        Returns:
            QueryResponse with results and metadata
        
        Example:
            >>> service.query(
            ...     "Find upsets in Grand Slams",
            ...     filters={"tournament_level": "Grand Slam"},
            ...     limit=5
            ... )
        """
        # Apply strategy-based filters
        enhanced_filters = self._apply_strategy(filters or {}, strategy)
        
        # Generate query embedding
        query_embedding = self.embedder.embed_text(query_text)
        
        # Search vector store
        search_response: SearchResponse = self.vector_store.search(
            query_embedding=query_embedding,
            limit=limit,
            filters=enhanced_filters,
            similarity_threshold=similarity_threshold
        )
        
        # Convert to agent-ready format
        results = [
            QueryResult(
                text=result.document.text,
                chunk_type=result.document.chunk_type,
                score=result.similarity_score,
                metadata=result.document.metadata,
                rank=result.rank
            )
            for result in search_response.results
        ]
        
        # Rerank if requested
        if rerank and len(results) > 1:
            results = self._rerank_results(results, query_text, strategy)
        
        logger.info(
            "Query executed",
            query_length=len(query_text),
            results=len(results),
            strategy=strategy.value,
            time_ms=search_response.query_time_ms
        )
        
        return QueryResponse(
            results=results,
            total_results=len(results),
            query_time_ms=search_response.query_time_ms,
            strategy_used=strategy.value,
            filters_applied=enhanced_filters
        )
    
    def query_by_match(
        self,
        match_id: str,
        limit: int = 10
    ) -> QueryResponse:
        """
        Retrieve all chunks for a specific match.
        
        Args:
            match_id: Source match identifier
            limit: Maximum results
        
        Returns:
            QueryResponse with all match chunks
        """
        return self.query(
            query_text="match analysis",
            filters={"source_match_id": match_id},
            limit=limit,
            strategy=RetrievalStrategy.BALANCED
        )
    
    def query_by_player(
        self,
        player_name: str,
        query_text: str,
        limit: int = 10
    ) -> QueryResponse:
        """
        Retrieve chunks about a specific player.
        
        Args:
            player_name: Player name to filter
            query_text: Additional query context
            limit: Maximum results
        
        Returns:
            QueryResponse filtered for player
        """
        # Search for matches involving the player
        filters = {
            "winner_name": player_name,  # Will need OR logic in future
        }
        
        return self.query(
            query_text=f"{player_name} {query_text}",
            filters=filters,
            limit=limit,
            strategy=RetrievalStrategy.BALANCED
        )
    
    def get_tactical_insights(
        self,
        query_text: str,
        surface: Optional[str] = None,
        limit: int = 5
    ) -> QueryResponse:
        """
        Get tactical analysis chunks.
        
        Args:
            query_text: Tactical question
            surface: Court surface filter
            limit: Maximum results
        
        Returns:
            QueryResponse with tactical chunks
        """
        filters = {}
        if surface:
            filters["surface"] = surface
        
        return self.query(
            query_text=query_text,
            filters=filters,
            limit=limit,
            strategy=RetrievalStrategy.TACTICAL_FOCUS
        )
    
    def get_match_stats(
        self,
        query_text: str,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 5
    ) -> QueryResponse:
        """
        Get statistical chunks.
        
        Args:
            query_text: Statistics query
            filters: Metadata filters
            limit: Maximum results
        
        Returns:
            QueryResponse with statistical chunks
        """
        return self.query(
            query_text=query_text,
            filters=filters or {},
            limit=limit,
            strategy=RetrievalStrategy.STATISTICAL_FOCUS
        )
    
    def _apply_strategy(
        self,
        filters: Dict[str, Any],
        strategy: RetrievalStrategy
    ) -> Dict[str, Any]:
        """
        Apply retrieval strategy to filters.
        
        What this does:
            Maps strategy to chunk_type filters
        
        Args:
            filters: Base filters
            strategy: Retrieval strategy
        
        Returns:
            Enhanced filters with chunk_type
        """
        enhanced = filters.copy()
        
        # Apply chunk type filter based on strategy
        if strategy == RetrievalStrategy.TACTICAL_FOCUS:
            enhanced["chunk_type"] = "tactical"
        elif strategy == RetrievalStrategy.STATISTICAL_FOCUS:
            enhanced["chunk_type"] = "statistical"
        elif strategy == RetrievalStrategy.CONTEXTUAL_FOCUS:
            enhanced["chunk_type"] = "contextual"
        # BALANCED doesn't add chunk_type filter (gets all types)
        
        return enhanced
    
    def _rerank_results(
        self,
        results: List[QueryResult],
        query_text: str,
        strategy: RetrievalStrategy
    ) -> List[QueryResult]:
        """
        Rerank results by strategy-specific criteria.
        
        What this does:
            Applies strategy-based weighting to reorder results
        
        Args:
            results: Initial results
            query_text: Original query
            strategy: Strategy to apply
        
        Returns:
            Reranked results
        """
        # Simple reranking: boost chunk types based on strategy
        weights = {
            RetrievalStrategy.TACTICAL_FOCUS: {"tactical": 1.2, "statistical": 0.9, "contextual": 0.8},
            RetrievalStrategy.STATISTICAL_FOCUS: {"statistical": 1.2, "tactical": 0.9, "contextual": 0.8},
            RetrievalStrategy.CONTEXTUAL_FOCUS: {"contextual": 1.2, "tactical": 0.9, "statistical": 0.8},
            RetrievalStrategy.BALANCED: {"tactical": 1.0, "statistical": 1.0, "contextual": 1.0}
        }
        
        strategy_weights = weights.get(strategy, weights[RetrievalStrategy.BALANCED])
        
        # Apply weights and re-sort
        for result in results:
            weight = strategy_weights.get(result.chunk_type, 1.0)
            result.score *= weight
        
        # Re-sort by adjusted score
        results.sort(key=lambda x: x.score, reverse=True)
        
        # Update ranks
        for i, result in enumerate(results, 1):
            result.rank = i
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get service statistics.
        
        Returns:
            Dict with query counts, cache stats, etc.
        """
        vector_stats = self.vector_store.get_stats()
        embedder_stats = self.embedder.get_stats()
        
        return {
            "vector_store": vector_stats,
            "embedder": {
                "total_tokens": embedder_stats.total_tokens,
                "total_chunks": embedder_stats.total_chunks,
                "embedding_dimension": embedder_stats.embedding_dimension
            }
        }
