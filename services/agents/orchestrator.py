"""
Agent Orchestrator — LangGraph State Graph Controller

Production-grade orchestrator that coordinates all agents using LangGraph.

What this does:
    - Routes queries to appropriate agents
    - Manages shared GraphState
    - Controls execution flow (no autonomous loops)
    - Combines multi-agent results
    - Handles errors and fallbacks

Why it exists:
    - Agents cannot call each other directly
    - Centralized routing and state management
    - Enforces deterministic workflow
    - Enables complex multi-agent coordination

How it works:
    User Query
        ↓
    Initialize GraphState
        ↓
    Route to Data Agent (retrieve context)
        ↓
    Route to reasoning agent(s) based on query
        ↓
    Combine results
        ↓
    Return final response

Architecture:
    LangGraph StateGraph with nodes:
    - route_query: Determines which agents to call
    - data_agent: Retrieves context
    - analyst_agent: Tactical analysis
    - coach_agent: Coaching advice
    - combine_results: Merges outputs

Debugging:
    - Check logs for routing decisions
    - Inspect GraphState at each step
    - Verify agent outputs in state
    - Review final_response compilation

Integration:
    - Input: User query string
    - Uses: All 3 agents (Data, Analyst, Coach)
    - Output: Compiled response from agent outputs
    - State: GraphState tracks entire execution
"""

from typing import Literal, Optional
from langgraph.graph import StateGraph, END

from services.agents.data_agent import DataAgent
from services.agents.analyst_agent import AnalystAgent
from services.agents.coach_agent import CoachAgent
from services.agents.schemas import (
    GraphState,
    Message,
    MessageRole,
    AgentType,
    DataAgentInput,
    AnalystAgentInput,
    CoachAgentInput
)
from services.retrieval.query_service import QueryService
from shared.logging import get_logger

logger = get_logger(__name__)


class AgentOrchestrator:
    """
    LangGraph-based orchestrator for multi-agent coordination.
    
    Controls agent execution with strict state management.
    No autonomous loops - all routing is deterministic.
    """
    
    def __init__(
        self,
        query_service: Optional[QueryService] = None
    ):
        """
        Initialize orchestrator with agents.
        
        Args:
            query_service: Shared QueryService for all agents
        """
        # Initialize shared query service (avoid reloading embeddings)
        self.query_service = query_service or QueryService()
        
        # Initialize agents
        self.data_agent = DataAgent(query_service=self.query_service)
        self.analyst_agent = AnalystAgent()
        self.coach_agent = CoachAgent()
        
        # Build LangGraph state graph
        self.graph = self._build_graph()
        
        logger.info(
            "AgentOrchestrator initialized",
            agents=["data", "analyst", "coach"]
        )
    
    def _build_graph(self) -> StateGraph:
        """
        Build LangGraph StateGraph with agent nodes.
        
        What: Creates directed graph of agent execution
        Why: Enforces deterministic, controlled agent flow
        How: Defines nodes and conditional edges
        
        Graph structure:
            START
              ↓
            route_query (decides which agents to call)
              ↓
            data_agent (retrieve context)
              ↓
            [analyst_agent OR coach_agent OR both]
              ↓
            combine_results
              ↓
            END
        
        Returns:
            Compiled StateGraph
        """
        # Create state graph
        workflow = StateGraph(GraphState)
        
        # Add nodes
        workflow.add_node("route_query", self._route_query)
        workflow.add_node("data_agent", self._run_data_agent)
        workflow.add_node("analyst_agent", self._run_analyst_agent)
        workflow.add_node("coach_agent", self._run_coach_agent)
        workflow.add_node("combine_results", self._combine_results)
        
        # Set entry point
        workflow.set_entry_point("route_query")
        
        # Define edges
        # After routing, always get data first
        workflow.add_edge("route_query", "data_agent")
        
        # After data retrieval, route to reasoning agent(s)
        workflow.add_conditional_edges(
            "data_agent",
            self._route_to_reasoning_agent,
            {
                "analyst": "analyst_agent",
                "coach": "coach_agent",
                "both": "analyst_agent",  # Will route to coach after
                "end": "combine_results"
            }
        )
        
        # After analyst, check if we need coach too
        workflow.add_conditional_edges(
            "analyst_agent",
            self._check_if_coach_needed,
            {
                "coach": "coach_agent",
                "end": "combine_results"
            }
        )
        
        # Coach always goes to combine
        workflow.add_edge("coach_agent", "combine_results")
        
        # Combine results then end
        workflow.add_edge("combine_results", END)
        
        # Compile graph
        return workflow.compile()
    
    def process(self, query: str) -> str:
        """
        Process user query through agent graph.
        
        What: Main entry point for orchestrator
        Why: Provides clean interface for multi-agent system
        How: Initializes state, runs graph, returns result
        
        Args:
            query: User's question
        
        Returns:
            Final response string
        
        Example:
            >>> orchestrator = AgentOrchestrator()
            >>> response = orchestrator.process("How did Djokovic win?")
            >>> print(response)
        """
        logger.info("Processing query", query=query, query_length=len(query))
        
        # Initialize graph state
        initial_state = GraphState(
            query=query,
            messages=[
                Message(
                    role=MessageRole.USER,
                    content=query
                )
            ]
        )
        
        # Run graph
        try:
            final_state = self.graph.invoke(initial_state)
            
            # Extract final response
            response = final_state.get("final_response") or "Unable to generate response."
            
            logger.info(
                "Query processed",
                agents_used=list(final_state.get("agent_outputs", {}).keys()),
                response_length=len(response)
            )
            
            return response
            
        except Exception as e:
            logger.error("Graph execution failed", error=str(e))
            return f"Error processing query: {str(e)}"
    
    def _route_query(self, state: GraphState) -> GraphState:
        """
        Route query to appropriate agents.
        
        What: Analyzes query to determine which agents to call
        Why: Different queries need different agent combinations
        How: Keyword matching + query pattern analysis
        
        Args:
            state: Current graph state
        
        Returns:
            Updated state with routing metadata
        """
        query = state.query.lower()
        
        # Determine which agents to call
        needs_analyst = any(kw in query for kw in [
            "how", "why", "analyze", "tactics", "strategy", "explain"
        ])
        
        needs_coach = any(kw in query for kw in [
            "should", "advice", "recommend", "improve", "help", "coach"
        ])
        
        # Default: if unclear, use analyst
        if not needs_analyst and not needs_coach:
            needs_analyst = True
        
        # Update metadata
        state.metadata["route_decision"] = {
            "analyst": needs_analyst,
            "coach": needs_coach
        }
        
        logger.info(
            "Query routed",
            analyst=needs_analyst,
            coach=needs_coach,
            query=state.query[:50]
        )
        
        return state
    
    def _run_data_agent(self, state: GraphState) -> GraphState:
        """
        Execute data retrieval agent.
        
        Args:
            state: Current graph state
        
        Returns:
            Updated state with retrieved context
        """
        state.current_agent = AgentType.DATA
        
        # Prepare input
        data_input = DataAgentInput(
            query=state.query,
            limit=5,
            metadata=state.metadata
        )
        
        # Execute agent
        output = self.data_agent.process(data_input)
        
        # Update state
        state.retrieved_context = output.retrieved_chunks
        state.agent_outputs[AgentType.DATA] = output
        
        logger.info(
            "Data agent completed",
            chunks=len(output.retrieved_chunks),
            confidence=output.confidence
        )
        
        return state
    
    def _run_analyst_agent(self, state: GraphState) -> GraphState:
        """
        Execute analyst agent.
        
        Args:
            state: Current graph state
        
        Returns:
            Updated state with analysis
        """
        state.current_agent = AgentType.ANALYST
        
        # Prepare input
        analyst_input = AnalystAgentInput(
            query=state.query,
            context=state.retrieved_context,
            conversation_history=state.messages,
            analysis_type="tactical"
        )
        
        # Execute agent
        output = self.analyst_agent.process(analyst_input)
        
        # Update state
        state.agent_outputs[AgentType.ANALYST] = output
        
        logger.info(
            "Analyst agent completed",
            confidence=output.confidence
        )
        
        return state
    
    def _run_coach_agent(self, state: GraphState) -> GraphState:
        """
        Execute coach agent.
        
        Args:
            state: Current graph state
        
        Returns:
            Updated state with coaching advice
        """
        state.current_agent = AgentType.COACH
        
        # Prepare input
        coach_input = CoachAgentInput(
            query=state.query,
            context=state.retrieved_context,
            conversation_history=state.messages,
            coaching_focus="general"
        )
        
        # Execute agent
        output = self.coach_agent.process(coach_input)
        
        # Update state
        state.agent_outputs[AgentType.COACH] = output
        
        logger.info(
            "Coach agent completed",
            confidence=output.confidence
        )
        
        return state
    
    def _route_to_reasoning_agent(self, state: GraphState) -> str:
        """
        Conditional edge: Route to analyst, coach, or both.
        
        Args:
            state: Current graph state
        
        Returns:
            Next node name
        """
        route = state.metadata.get("route_decision", {})
        
        needs_analyst = route.get("analyst", True)
        needs_coach = route.get("coach", False)
        
        # Check if we got any data
        if not state.retrieved_context:
            return "end"  # No data, skip to combine
        
        if needs_analyst and needs_coach:
            return "both"
        elif needs_coach:
            return "coach"
        else:
            return "analyst"
    
    def _check_if_coach_needed(self, state: GraphState) -> str:
        """
        Conditional edge: After analyst, check if coach is also needed.
        
        Args:
            state: Current graph state
        
        Returns:
            Next node name
        """
        route = state.metadata.get("route_decision", {})
        needs_coach = route.get("coach", False)
        
        if needs_coach:
            return "coach"
        else:
            return "end"
    
    def _combine_results(self, state: GraphState) -> GraphState:
        """
        Combine outputs from all agents into final response.
        
        What: Merges agent outputs intelligently
        Why: User needs single coherent response
        How: Combines based on confidence and agent types used
        
        Args:
            state: Current graph state
        
        Returns:
            Updated state with final_response
        """
        outputs = state.agent_outputs
        
        # Build final response
        response_parts = []
        
        # Add data retrieval summary if available
        if AgentType.DATA in outputs:
            data_out = outputs[AgentType.DATA]
            if data_out.chunk_count > 0:
                response_parts.append(
                    f"**Data Retrieved:** {data_out.chunk_count} relevant chunks "
                    f"(confidence: {data_out.confidence})\n"
                )
        
        # Add analyst response if available
        if AgentType.ANALYST in outputs:
            analyst_out = outputs[AgentType.ANALYST]
            response_parts.append(f"**Tactical Analysis:**\n{analyst_out.response}\n")
        
        # Add coach response if available
        if AgentType.COACH in outputs:
            coach_out = outputs[AgentType.COACH]
            response_parts.append(f"**Coaching Advice:**\n{coach_out.response}\n")
        
        # Fallback if no agents produced output
        if not response_parts:
            response_parts.append(
                "Unable to generate response. Please try rephrasing your query."
            )
        
        state.final_response = "\n".join(response_parts)
        
        logger.info(
            "Results combined",
            agents_used=len(outputs),
            response_length=len(state.final_response)
        )
        
        return state
    
    def get_graph_visualization(self) -> str:
        """
        Get text representation of graph structure.
        
        Returns:
            Graph description
        """
        return """
        LangGraph Agent Orchestrator
        
        START
          ↓
        route_query (analyze query)
          ↓
        data_agent (retrieve context)
          ↓
        [conditional routing]
          ↓
        analyst_agent (tactical analysis)
          AND/OR
        coach_agent (coaching advice)
          ↓
        combine_results (merge outputs)
          ↓
        END
        """
