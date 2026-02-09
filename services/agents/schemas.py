"""
Agent Schemas — Strict I/O Contracts for LangGraph Agents

Production-grade Pydantic schemas for agent state and messages.

What this does:
    - Defines strict input/output schemas for all agents
    - Provides shared state structure for LangGraph
    - Ensures type safety across agent boundaries

Why this exists:
    - Agents must have explicit, validated inputs/outputs
    - State must be typed and traceable
    - No untyped dictionaries crossing agent boundaries
    - Enables proper orchestration and debugging

How agents work in this system:
    1. User query arrives
    2. Orchestrator determines which agent(s) to invoke
    3. Each agent receives AgentInput (strict schema)
    4. Agent processes and returns AgentOutput (strict schema)
    5. Orchestrator updates shared GraphState
    6. Results returned to user

Architecture:
    GraphState (shared across all agents)
        ↓
    AgentInput (what each agent receives)
        ↓
    Agent Processing (analyst/coach/data)
        ↓
    AgentOutput (what each agent returns)
        ↓
    GraphState (updated)

Debugging:
    - All schemas validate automatically via Pydantic
    - Check logs for validation errors
    - Use .model_dump() to inspect state at any point
"""

from typing import List, Dict, Optional, Any, Literal
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum


class AgentType(str, Enum):
    """Types of agents in the system."""
    ANALYST = "analyst"
    COACH = "coach"
    DATA = "data"
    ORCHESTRATOR = "orchestrator"


class MessageRole(str, Enum):
    """Message roles in conversation."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class Message(BaseModel):
    """
    Conversation message.
    
    Attributes:
        role: Who sent the message
        content: Message text
        timestamp: When message was created
        metadata: Additional context
    """
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AgentInput(BaseModel):
    """
    Strict input schema for all agents.
    
    What agents receive:
        - query: User's question
        - context: Retrieved chunks from vector store
        - conversation_history: Previous messages
        - metadata: Additional parameters
    
    This ensures every agent gets exactly what it needs.
    """
    query: str = Field(..., description="User's question or request")
    context: List[str] = Field(default_factory=list, description="Retrieved context chunks")
    conversation_history: List[Message] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "How did Djokovic win against Alcaraz?",
                "context": ["Match chunk 1...", "Match chunk 2..."],
                "conversation_history": [],
                "metadata": {"surface": "Hard"}
            }
        }


class AgentOutput(BaseModel):
    """
    Strict output schema for all agents.
    
    What agents return:
        - response: Agent's answer
        - confidence: How confident (0-1)
        - sources: Which context chunks were used
        - reasoning: Why agent gave this answer
        - next_action: What should happen next (optional)
    
    This ensures traceable, validated outputs.
    """
    response: str = Field(..., description="Agent's response text")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score 0-1")
    sources: List[int] = Field(default_factory=list, description="Indices of used context chunks")
    reasoning: Optional[str] = Field(None, description="Agent's reasoning process")
    next_action: Optional[str] = Field(None, description="Suggested next step")
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        json_schema_extra = {
            "example": {
                "response": "Djokovic won by neutralizing Alcaraz's serve...",
                "confidence": 0.85,
                "sources": [0, 1, 2],
                "reasoning": "Based on serve statistics and tactical analysis",
                "next_action": None,
                "metadata": {}
            }
        }


class GraphState(BaseModel):
    """
    Shared state across all agents in LangGraph.
    
    What: The "memory" of the graph during execution
    Why: Agents need to share information and track progress
    How: LangGraph passes this state to each node
    
    State flow:
        1. User query initializes state
        2. Data agent retrieves context → updates state
        3. Analyst/Coach processes → updates state
        4. Final response compiled from state
    
    Attributes:
        query: Original user question
        messages: Conversation history
        retrieved_context: Chunks from vector store
        agent_outputs: Responses from each agent
        current_agent: Which agent is active
        next_agent: Which agent should run next
        final_response: Compiled answer
        metadata: Runtime information
    """
    query: str = Field(..., description="User's original query")
    messages: List[Message] = Field(default_factory=list)
    retrieved_context: List[str] = Field(default_factory=list)
    agent_outputs: Dict[AgentType, AgentOutput] = Field(default_factory=dict)
    current_agent: Optional[AgentType] = None
    next_agent: Optional[AgentType] = None
    final_response: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        """Pydantic config for proper enum handling."""
        use_enum_values = True


class DataAgentInput(AgentInput):
    """
    Specialized input for Data Agent.
    
    Data agent retrieves information from vector store.
    """
    retrieval_strategy: str = Field(default="balanced", description="Retrieval strategy to use")
    limit: int = Field(default=5, description="Max results to retrieve")


class DataAgentOutput(AgentOutput):
    """
    Specialized output for Data Agent.
    
    Returns retrieved chunks with metadata.
    """
    retrieved_chunks: List[str] = Field(default_factory=list)
    chunk_count: int = Field(default=0)
    retrieval_time_ms: float = Field(default=0.0)


class AnalystAgentInput(AgentInput):
    """
    Specialized input for Analyst Agent.
    
    Analyst provides tactical analysis.
    """
    analysis_type: Literal["tactical", "statistical", "general"] = Field(default="tactical")


class CoachAgentInput(AgentInput):
    """
    Specialized input for Coach Agent.
    
    Coach provides actionable advice.
    """
    coaching_focus: Literal["strategy", "technique", "mental", "general"] = Field(default="general")


class AgentCapabilities(BaseModel):
    """
    Describes what an agent can do.
    
    Used by orchestrator to route queries.
    """
    agent_type: AgentType
    description: str
    expertise: List[str]
    can_handle: List[str]  # Query patterns this agent handles


# Pre-defined agent capabilities
AGENT_CAPABILITIES = {
    AgentType.DATA: AgentCapabilities(
        agent_type=AgentType.DATA,
        description="Retrieves match data and statistics from vector store",
        expertise=["data retrieval", "search", "statistics lookup"],
        can_handle=["find", "show", "get", "retrieve", "search"]
    ),
    AgentType.ANALYST: AgentCapabilities(
        agent_type=AgentType.ANALYST,
        description="Provides tactical and strategic match analysis",
        expertise=["tactical analysis", "match breakdown", "strategy evaluation"],
        can_handle=["analyze", "explain", "how", "why", "tactics", "strategy"]
    ),
    AgentType.COACH: AgentCapabilities(
        agent_type=AgentType.COACH,
        description="Gives coaching advice and recommendations",
        expertise=["coaching", "improvement", "recommendations", "training"],
        can_handle=["should", "recommend", "advice", "improve", "help", "coach"]
    )
}
