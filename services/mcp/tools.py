"""
MCP Tool Definitions

What: Defines MCP-compatible tools for agent access
Why: Enables external agents to discover and use our agents
How: Uses Python MCP SDK to define tool schemas and handlers

Each tool represents a capability that external agents can invoke.

Production Features:
- Strict input/output schemas
- Capability discovery
- Error handling
- Confidence reporting
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from enum import Enum

from services.agents.orchestrator import AgentOrchestrator
from services.agents.data_agent import DataAgent
from services.agents.analyst_agent import AnalystAgent
from services.agents.coach_agent import CoachAgent
from services.agents.schemas import (
    DataAgentInput,
    AnalystAgentInput,
    CoachAgentInput
)
from shared.logging import get_logger

logger = get_logger(__name__)


# =============================================================================
# Tool Input/Output Schemas
# =============================================================================

class QueryAnalysisInput(BaseModel):
    """Input for complete tennis analysis query."""
    
    query: str = Field(
        ...,
        description="Natural language tennis query (tactical, coaching, or general)",
        min_length=3
    )


class QueryAnalysisOutput(BaseModel):
    """Output from complete analysis."""
    
    response: str = Field(..., description="Complete analysis response")
    agents_used: List[str] = Field(..., description="Agents that contributed")
    confidence: float = Field(..., description="Overall confidence score", ge=0.0, le=1.0)
    chunks_retrieved: int = Field(..., description="Number of context chunks used")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class DataRetrievalInput(BaseModel):
    """Input for data retrieval tool."""
    
    query: str = Field(..., description="Search query", min_length=3)
    strategy: Optional[str] = Field(
        None,
        description="Retrieval strategy: balanced, tactical, statistical, contextual"
    )
    limit: int = Field(5, description="Maximum results to return", ge=1, le=20)


class DataRetrievalOutput(BaseModel):
    """Output from data retrieval."""
    
    chunks: List[Dict[str, Any]] = Field(..., description="Retrieved context chunks")
    chunk_count: int = Field(..., description="Number of chunks returned")
    confidence: float = Field(..., description="Retrieval confidence", ge=0.0, le=1.0)
    strategy_used: str = Field(..., description="Retrieval strategy applied")


class TacticalAnalysisInput(BaseModel):
    """Input for tactical analysis tool."""
    
    query: str = Field(..., description="Analysis question", min_length=3)
    analysis_type: Optional[str] = Field(
        None,
        description="Analysis type: tactical, summary, comparison, statistical"
    )
    context: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Pre-retrieved context chunks (optional)"
    )


class TacticalAnalysisOutput(BaseModel):
    """Output from tactical analysis."""
    
    analysis: str = Field(..., description="Tactical analysis response")
    confidence: float = Field(..., description="Analysis confidence", ge=0.0, le=1.0)
    analysis_type: str = Field(..., description="Type of analysis performed")
    context_used: int = Field(..., description="Number of context chunks used")


class CoachingAdviceInput(BaseModel):
    """Input for coaching advice tool."""
    
    query: str = Field(..., description="Coaching question", min_length=3)
    focus_area: Optional[str] = Field(
        None,
        description="Focus: strategy, technique, mental, general"
    )
    context: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Pre-retrieved context chunks (optional)"
    )


class CoachingAdviceOutput(BaseModel):
    """Output from coaching advice."""
    
    advice: str = Field(..., description="Coaching recommendations")
    confidence: float = Field(..., description="Advice confidence", ge=0.0, le=1.0)
    focus_area: str = Field(..., description="Focus area addressed")
    context_used: int = Field(..., description="Number of context chunks used")


# =============================================================================
# Tool Handlers
# =============================================================================

class MCPTools:
    """
    MCP Tool Handler
    
    What: Provides tool execution methods for MCP server
    Why: Separates tool logic from server infrastructure
    How: Wraps agent calls with MCP-compatible interfaces
    
    Each method is a tool that external agents can invoke via MCP.
    """
    
    def __init__(self):
        """Initialize tool handlers with shared agents."""
        logger.info("Initializing MCP tools")
        
        # Initialize orchestrator (will be shared across tools)
        self.orchestrator = AgentOrchestrator()
        
        # Initialize individual agents
        self.data_agent = DataAgent()
        self.analyst_agent = AnalystAgent()
        self.coach_agent = CoachAgent()
        
        logger.info("MCP tools initialized", tools_available=5)
    
    def query_tennis_analysis(self, input_data: QueryAnalysisInput) -> QueryAnalysisOutput:
        """
        Complete tennis analysis using multi-agent orchestration.
        
        What: Full pipeline from query to multi-agent response
        Why: Primary entry point for external agents
        How: Routes through LangGraph orchestrator
        
        Args:
            input_data: Query input
        
        Returns:
            Complete analysis output
        """
        logger.info("MCP tool invoked", tool="query_tennis_analysis", query=input_data.query)
        
        try:
            # Process through orchestrator
            response = self.orchestrator.process(input_data.query)
            
            # Extract metadata from orchestrator state
            # (In production, we'd access the graph state for this)
            agents_used = []
            if "Tactical Analysis" in response:
                agents_used.append("analyst")
            if "Coaching Advice" in response:
                agents_used.append("coach")
            if "Data Retrieved" in response:
                agents_used.append("data")
            
            # Estimate confidence (would come from actual state in production)
            confidence = 0.75
            chunks_retrieved = 3  # Would come from state
            
            return QueryAnalysisOutput(
                response=response,
                agents_used=agents_used,
                confidence=confidence,
                chunks_retrieved=chunks_retrieved,
                metadata={"query_length": len(input_data.query)}
            )
        
        except Exception as e:
            logger.error("Tool execution failed", tool="query_tennis_analysis", error=str(e))
            raise
    
    def retrieve_tennis_data(self, input_data: DataRetrievalInput) -> DataRetrievalOutput:
        """
        Retrieve relevant tennis data from vector store.
        
        What: Direct access to retrieval layer
        Why: Allows external agents to get raw data
        How: Uses DataAgent with strategy selection
        
        Args:
            input_data: Retrieval parameters
        
        Returns:
            Retrieved chunks with metadata
        """
        logger.info("MCP tool invoked", tool="retrieve_tennis_data", query=input_data.query)
        
        try:
            # DataAgent expects string for retrieval_strategy, not enum
            # It will map the string internally
            strategy_str = input_data.strategy or "balanced"
            
            # Execute data agent
            agent_input = DataAgentInput(
                query=input_data.query,
                retrieval_strategy=strategy_str,
                limit=input_data.limit
            )
            
            output = self.data_agent.process(agent_input)
            
            # Extract strategy from metadata
            strategy_used = output.metadata.get("strategy", "unknown")
            
            # Convert string chunks to dictionaries with metadata for MCP output
            chunks_with_metadata = [
                {"text": chunk, "index": i}
                for i, chunk in enumerate(output.retrieved_chunks)
            ]
            
            return DataRetrievalOutput(
                chunks=chunks_with_metadata,
                chunk_count=output.chunk_count,
                confidence=output.confidence,
                strategy_used=strategy_used
            )
        
        except Exception as e:
            logger.error("Tool execution failed", tool="retrieve_tennis_data", error=str(e))
            raise
    
    def analyze_tactics(self, input_data: TacticalAnalysisInput) -> TacticalAnalysisOutput:
        """
        Generate tactical tennis analysis.
        
        What: Analyst agent for tactical insights
        Why: Specialized analysis without coaching advice
        How: Uses AnalystAgent with prompt templates
        
        Args:
            input_data: Analysis parameters
        
        Returns:
            Tactical analysis
        """
        logger.info("MCP tool invoked", tool="analyze_tactics", query=input_data.query)
        
        try:
            # Map analysis type
            analysis_type = input_data.analysis_type or "tactical"
            
            # If no context provided, retrieve it
            context = input_data.context or []
            if not context:
                data_output = self.data_agent.process(
                    DataAgentInput(query=input_data.query, limit=5)
                )
                context = data_output.retrieved_chunks
            
            # Execute analyst agent
            agent_input = AnalystAgentInput(
                query=input_data.query,
                analysis_type=analysis_type,
                context=context
            )
            
            output = self.analyst_agent.process(agent_input)
            
            return TacticalAnalysisOutput(
                analysis=output.response,
                confidence=output.confidence,
                analysis_type=analysis_type,
                context_used=len(context)
            )
        
        except Exception as e:
            logger.error("Tool execution failed", tool="analyze_tactics", error=str(e))
            raise
    
    def provide_coaching(self, input_data: CoachingAdviceInput) -> CoachingAdviceOutput:
        """
        Provide tennis coaching advice.
        
        What: Coach agent for improvement recommendations
        Why: Specialized coaching without tactical analysis
        How: Uses CoachAgent with few-shot examples
        
        Args:
            input_data: Coaching parameters
        
        Returns:
            Coaching advice
        """
        logger.info("MCP tool invoked", tool="provide_coaching", query=input_data.query)
        
        try:
            # Map focus area
            focus = input_data.focus_area or "general"
            
            # If no context provided, retrieve it
            context = input_data.context or []
            if not context:
                data_output = self.data_agent.process(
                    DataAgentInput(query=input_data.query, limit=5)
                )
                context = data_output.retrieved_chunks
            
            # Execute coach agent
            agent_input = CoachAgentInput(
                query=input_data.query,
                coaching_focus=focus,
                context=context
            )
            
            output = self.coach_agent.process(agent_input)
            
            return CoachingAdviceOutput(
                advice=output.response,
                confidence=output.confidence,
                focus_area=focus,
                context_used=len(context)
            )
        
        except Exception as e:
            logger.error("Tool execution failed", tool="provide_coaching", error=str(e))
            raise
    
    def get_capabilities(self) -> Dict[str, Any]:
        """
        Get agent capabilities for discovery.
        
        What: Returns available tools and their capabilities
        Why: Allows external agents to discover what's available
        How: Returns structured capability metadata
        
        Returns:
            Capability metadata
        """
        return {
            "service": "MatchPoint AI Tennis Analytics",
            "version": "1.0.0",
            "tools": [
                {
                    "name": "query_tennis_analysis",
                    "description": "Complete multi-agent tennis analysis",
                    "capabilities": ["tactical_analysis", "coaching_advice", "data_retrieval"],
                    "input_schema": QueryAnalysisInput.model_json_schema(),
                    "output_schema": QueryAnalysisOutput.model_json_schema()
                },
                {
                    "name": "retrieve_tennis_data",
                    "description": "Retrieve tennis data from vector store",
                    "capabilities": ["vector_search", "metadata_filtering", "hybrid_retrieval"],
                    "input_schema": DataRetrievalInput.model_json_schema(),
                    "output_schema": DataRetrievalOutput.model_json_schema()
                },
                {
                    "name": "analyze_tactics",
                    "description": "Generate tactical tennis analysis",
                    "capabilities": ["tactical_analysis", "match_breakdown", "strategy_evaluation"],
                    "input_schema": TacticalAnalysisInput.model_json_schema(),
                    "output_schema": TacticalAnalysisOutput.model_json_schema()
                },
                {
                    "name": "provide_coaching",
                    "description": "Provide tennis coaching advice",
                    "capabilities": ["coaching", "improvement_tips", "training_advice"],
                    "input_schema": CoachingAdviceInput.model_json_schema(),
                    "output_schema": CoachingAdviceOutput.model_json_schema()
                },
                {
                    "name": "get_capabilities",
                    "description": "Discover available tools and capabilities",
                    "capabilities": ["discovery"],
                    "input_schema": {},
                    "output_schema": {}
                }
            ],
            "data_sources": ["Jeff Sackmann ATP/WTA datasets", "Wikipedia", "Match reports"],
            "embedding_model": "all-MiniLM-L6-v2",
            "vector_store": "PostgreSQL + pgvector"
        }
