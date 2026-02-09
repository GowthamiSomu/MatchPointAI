"""
Data Agent — Retrieval Specialist

Stateless agent that retrieves tennis data from the vector store.

What this agent does:
    - Receives a query
    - Determines best retrieval strategy
    - Fetches relevant chunks from vector store
    - Returns structured data with confidence

Why it exists:
    - Separates data retrieval from reasoning
    - Provides clean interface for other agents
    - Handles all vector store interaction
    - Ensures proper context for downstream agents

How it works:
    Input: DataAgentInput (query + parameters)
        ↓
    Analyze query → select strategy
        ↓
    Call QueryService → retrieve chunks
        ↓
    Format results → return DataAgentOutput

Debugging:
    - Check logs for retrieval strategy selection
    - Verify chunk_count in output
    - Monitor retrieval_time_ms for performance
    - Inspect retrieved_chunks for relevance

Integration:
    - Called by: Orchestrator (first in graph)
    - Calls: QueryService (retrieval layer)
    - Outputs to: GraphState.retrieved_context
    - Used by: Analyst and Coach agents
"""

from typing import Optional
import re

from services.retrieval.query_service import QueryService, RetrievalStrategy
from services.agents.schemas import (
    DataAgentInput,
    DataAgentOutput,
    AgentType,
    AGENT_CAPABILITIES
)
from shared.logging import get_logger

logger = get_logger(__name__)


class DataAgent:
    """
    Data retrieval agent.
    
    Stateless processor that fetches relevant tennis data.
    No memory, no side effects, pure function.
    """
    
    def __init__(self, query_service: Optional[QueryService] = None):
        """
        Initialize data agent.
        
        Args:
            query_service: QueryService instance (creates new if None)
        """
        self.query_service = query_service or QueryService()
        self.capabilities = AGENT_CAPABILITIES[AgentType.DATA]
        
        logger.info(
            "DataAgent initialized",
            expertise=self.capabilities.expertise
        )
    
    def process(self, agent_input: DataAgentInput) -> DataAgentOutput:
        """
        Process data retrieval request.
        
        What happens:
            1. Analyze query to determine best strategy
            2. Execute retrieval with QueryService
            3. Validate and format results
            4. Return structured output with confidence
        
        Args:
            agent_input: Validated input with query and parameters
        
        Returns:
            DataAgentOutput with retrieved chunks and metadata
        
        Example:
            >>> agent = DataAgent()
            >>> result = agent.process(DataAgentInput(
            ...     query="Find matches on clay courts",
            ...     limit=5
            ... ))
            >>> print(result.chunk_count)
            5
        """
        logger.info(
            "DataAgent processing query",
            query=agent_input.query,
            limit=agent_input.limit,
            strategy=agent_input.retrieval_strategy
        )
        
        # Determine retrieval strategy from query
        strategy = self._select_strategy(
            agent_input.query,
            agent_input.retrieval_strategy
        )
        
        # Retrieve chunks
        response = self.query_service.query(
            query_text=agent_input.query,
            limit=agent_input.limit,
            strategy=strategy,
            filters=agent_input.metadata.get("filters", {})
        )
        
        # Extract text chunks
        retrieved_chunks = [result.text for result in response.results]
        
        # Calculate confidence based on results
        confidence = self._calculate_confidence(response, agent_input.query)
        
        # Build reasoning
        reasoning = f"Retrieved {len(retrieved_chunks)} chunks using {strategy.value} strategy"
        if response.filters_applied:
            reasoning += f" with filters: {response.filters_applied}"
        
        # Determine if additional retrieval needed
        next_action = None
        if len(retrieved_chunks) == 0:
            next_action = "no_data_found"
        elif confidence < 0.5:
            next_action = "low_confidence_retrieval"
        
        output = DataAgentOutput(
            response=f"Retrieved {len(retrieved_chunks)} relevant chunks",
            confidence=confidence,
            sources=list(range(len(retrieved_chunks))),
            reasoning=reasoning,
            next_action=next_action,
            retrieved_chunks=retrieved_chunks,
            chunk_count=len(retrieved_chunks),
            retrieval_time_ms=response.query_time_ms,
            metadata={
                "strategy": strategy.value,
                "filters": response.filters_applied,
                "total_results": response.total_results
            }
        )
        
        logger.info(
            "DataAgent completed",
            chunks=len(retrieved_chunks),
            confidence=confidence,
            time_ms=response.query_time_ms
        )
        
        return output
    
    def _select_strategy(
        self,
        query: str,
        requested_strategy: str
    ) -> RetrievalStrategy:
        """
        Select best retrieval strategy based on query.
        
        What: Analyzes query keywords to pick optimal strategy
        Why: Different queries need different chunk types
        How: Keyword matching + fallback to requested strategy
        
        Args:
            query: User's question
            requested_strategy: Explicitly requested strategy
        
        Returns:
            RetrievalStrategy enum
        """
        query_lower = query.lower()
        
        # Keyword-based strategy selection
        tactical_keywords = ["tactic", "strategy", "how", "why", "approach", "game plan"]
        statistical_keywords = ["stat", "number", "percentage", "average", "serve", "ace"]
        contextual_keywords = ["profile", "background", "history", "career", "about"]
        
        if any(kw in query_lower for kw in tactical_keywords):
            return RetrievalStrategy.TACTICAL_FOCUS
        elif any(kw in query_lower for kw in statistical_keywords):
            return RetrievalStrategy.STATISTICAL_FOCUS
        elif any(kw in query_lower for kw in contextual_keywords):
            return RetrievalStrategy.CONTEXTUAL_FOCUS
        
        # Map string to enum
        strategy_map = {
            "tactical": RetrievalStrategy.TACTICAL_FOCUS,
            "statistical": RetrievalStrategy.STATISTICAL_FOCUS,
            "contextual": RetrievalStrategy.CONTEXTUAL_FOCUS,
            "balanced": RetrievalStrategy.BALANCED
        }
        
        return strategy_map.get(requested_strategy, RetrievalStrategy.BALANCED)
    
    def _calculate_confidence(self, response, query: str) -> float:
        """
        Calculate confidence in retrieval results.
        
        What: Scores how good the retrieved results are
        Why: Downstream agents need to know if data is reliable
        How: Based on result count, query time, and relevance
        
        Args:
            response: QueryResponse from retrieval
            query: Original query
        
        Returns:
            Confidence score 0.0-1.0
        """
        # Base confidence on result count
        if response.total_results == 0:
            return 0.0
        elif response.total_results >= 5:
            confidence = 0.9
        elif response.total_results >= 3:
            confidence = 0.7
        else:
            confidence = 0.5
        
        # Bonus for fast retrieval (indicates good index)
        if response.query_time_ms < 30:
            confidence = min(1.0, confidence + 0.1)
        
        # Check if query is very specific (harder to match)
        query_words = len(query.split())
        if query_words > 10:
            confidence *= 0.9  # Reduce for complex queries
        
        return round(confidence, 2)
    
    def get_capabilities(self):
        """
        Return agent capabilities.
        
        Returns:
            AgentCapabilities describing what this agent can do
        """
        return self.capabilities
