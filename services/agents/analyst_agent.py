"""
Analyst Agent — Tactical Analysis Specialist

Stateless agent that provides tactical and strategic analysis of tennis matches.

What this agent does:
    - Receives query + context chunks
    - Formats prompts using PromptManager
    - Analyzes tactics, strategies, and patterns
    - Returns structured analysis with confidence

Why it exists:
    - Separates analysis reasoning from data retrieval
    - Uses production prompt templates
    - Provides expert-level tactical insights
    - Ensures consistent analysis quality

How it works:
    Input: AnalystAgentInput (query + context)
        ↓
    Select appropriate prompt template
        ↓
    Format prompt with context
        ↓
    Generate analysis (would call LLM in production)
        ↓
    Return AnalystAgentOutput with reasoning

Debugging:
    - Check logs for prompt template selection
    - Verify context chunks are included
    - Inspect confidence calculation
    - Review reasoning for transparency

Integration:
    - Called by: Orchestrator (after Data Agent)
    - Uses: PromptManager (Phase 2)
    - Receives: Context from Data Agent
    - Returns: Analysis to GraphState

Note: In production, this would call an LLM (GPT-4, Claude, etc.)
For now, it demonstrates the structure and returns placeholder analysis.
"""

from typing import Optional

from services.retrieval.prompt_templates import PromptManager, PromptType
from services.agents.schemas import (
    AnalystAgentInput,
    AgentOutput,
    AgentType,
    AGENT_CAPABILITIES
)
from services.agents.llm_client import get_llm_client, LLMClient
from shared.logging import get_logger

logger = get_logger(__name__)


class AnalystAgent:
    """
    Tactical analysis agent.
    
    Stateless processor that analyzes tennis tactics and strategies.
    No memory, no side effects, pure function.
    """
    
    def __init__(
        self,
        prompt_manager: Optional[PromptManager] = None,
        llm_client: Optional[LLMClient] = None,
        use_llm: bool = True
    ):
        """
        Initialize analyst agent.
        
        Args:
            prompt_manager: PromptManager instance (creates new if None)
            llm_client: LLM client for inference (creates new if None)
            use_llm: Whether to use actual LLM (False = placeholder mode)
        """
        self.prompt_manager = prompt_manager or PromptManager()
        self.llm_client = llm_client or (get_llm_client() if use_llm else None)
        self.use_llm = use_llm and (self.llm_client is not None)
        self.capabilities = AGENT_CAPABILITIES[AgentType.ANALYST]
        
        logger.info(
            "AnalystAgent initialized",
            expertise=self.capabilities.expertise,
            use_llm=self.use_llm
        )
    
    def process(self, agent_input: AnalystAgentInput) -> AgentOutput:
        """
        Process tactical analysis request.
        
        What happens:
            1. Select appropriate prompt template
            2. Format prompt with retrieved context
            3. Generate analysis (simulated for now)
            4. Calculate confidence
            5. Return structured output
        
        Args:
            agent_input: Validated input with query and context
        
        Returns:
            AgentOutput with analysis and metadata
        
        Example:
            >>> agent = AnalystAgent()
            >>> result = agent.process(AnalystAgentInput(
            ...     query="How did Djokovic win?",
            ...     context=["Match chunk 1...", "Match chunk 2..."],
            ...     analysis_type="tactical"
            ... ))
            >>> print(result.response)
        """
        logger.info(
            "AnalystAgent processing query",
            query=agent_input.query,
            analysis_type=agent_input.analysis_type,
            context_chunks=len(agent_input.context)
        )
        
        # Validate we have context
        if not agent_input.context:
            return AgentOutput(
                response="Unable to provide analysis without context. Please retrieve match data first.",
                confidence=0.0,
                sources=[],
                reasoning="No context provided for analysis",
                next_action="retrieve_data"
            )
        
        # Select prompt template based on analysis type
        prompt_type = self._select_prompt_type(agent_input.analysis_type)
        
        # Format prompt with context
        formatted_prompt = self.prompt_manager.format_prompt(
            prompt_type=prompt_type,
            query=agent_input.query,
            context=agent_input.context
        )
        
        # In production: Call LLM with formatted prompt
        # For now: Generate structured placeholder response
        analysis = self._generate_analysis(
            agent_input,
            formatted_prompt
        )
        
        # Calculate confidence
        confidence = self._calculate_confidence(
            agent_input.context,
            agent_input.query
        )
        
        # Build reasoning
        reasoning = (
            f"Analyzed {len(agent_input.context)} context chunks using "
            f"{prompt_type.value} template. "
            f"Template version: {formatted_prompt['metadata']['template_version']}"
        )
        
        # Identify which sources were used
        sources = list(range(min(3, len(agent_input.context))))
        
        output = AgentOutput(
            response=analysis,
            confidence=confidence,
            sources=sources,
            reasoning=reasoning,
            next_action=None,
            metadata={
                "prompt_type": prompt_type.value,
                "template_version": formatted_prompt['metadata']['template_version'],
                "analysis_type": agent_input.analysis_type,
                "system_message_length": len(formatted_prompt['system']),
                "user_message_length": len(formatted_prompt['user'])
            }
        )
        
        logger.info(
            "AnalystAgent completed",
            confidence=confidence,
            response_length=len(analysis),
            prompt_type=prompt_type.value
        )
        
        return output
    
    def _select_prompt_type(self, analysis_type: str) -> PromptType:
        """
        Select appropriate prompt template.
        
        Args:
            analysis_type: Type of analysis requested
        
        Returns:
            PromptType enum
        """
        type_map = {
            "tactical": PromptType.TACTICAL_ANALYSIS,
            "statistical": PromptType.STATISTICAL_INSIGHT,
            "general": PromptType.GENERAL_QUERY
        }
        
        return type_map.get(analysis_type, PromptType.TACTICAL_ANALYSIS)
    
    def _generate_analysis(
        self,
        agent_input: AnalystAgentInput,
        formatted_prompt: dict
    ) -> str:
        """
        Generate tactical analysis.
        
        What: Produces analysis response
        Why: Calls LLM for intelligent analysis or uses placeholder
        How: Uses LLM client with formatted prompts
        
        Args:
            agent_input: Input with query and context
            formatted_prompt: Formatted prompt from PromptManager
        
        Returns:
            Analysis text
        """
        # Use actual LLM if available
        if self.use_llm and self.llm_client:
            try:
                logger.info(
                    "Calling LLM for analysis",
                    model=self.llm_client.model,
                    query=agent_input.query[:50]
                )
                
                response = self.llm_client.generate(
                    system=formatted_prompt['system'],
                    user=formatted_prompt['user'],
                    temperature=0.7,  # Creative but focused analysis
                    max_tokens=2000
                )
                
                logger.info(
                    "LLM analysis generated",
                    tokens=response.tokens_used,
                    latency_ms=response.latency_ms
                )
                
                return response.content
                
            except Exception as e:
                logger.error(
                    "LLM generation failed, using placeholder",
                    error=str(e)
                )
                # Fall through to placeholder
        
        # Placeholder mode (no LLM or LLM failed)
        context_summary = f"{len(agent_input.context)} match chunks"
        
        analysis = f"""Based on the available data ({context_summary}), here's the tactical analysis:

**Query:** {agent_input.query}

**Key Insights:**
- Analysis based on {len(agent_input.context)} context chunks
- Prompt template: {formatted_prompt['metadata']['template_name']}
- Analysis type: {agent_input.analysis_type}

**Context Summary:**
{self._summarize_context(agent_input.context)}

**Tactical Assessment:**
The match data shows specific tactical patterns and strategic decisions. 
The analysis considers serve statistics, court positioning, and key moments.

**Note:** This is a placeholder response. Configure OPENAI_API_KEY to enable LLM analysis.

**Formatted Prompt Ready For LLM:**
- System message: {len(formatted_prompt['system'])} characters
- User message: {len(formatted_prompt['user'])} characters
- Template version: {formatted_prompt['metadata']['template_version']}
"""
        
        return analysis.strip()
    
    def _summarize_context(self, context: list) -> str:
        """
        Create brief summary of context chunks.
        
        Args:
            context: List of context strings
        
        Returns:
            Summary text
        """
        summaries = []
        for i, chunk in enumerate(context[:3], 1):
            preview = chunk[:100] + "..." if len(chunk) > 100 else chunk
            summaries.append(f"[{i}] {preview}")
        
        return "\n".join(summaries)
    
    def _calculate_confidence(self, context: list, query: str) -> float:
        """
        Calculate confidence in analysis.
        
        What: Scores analysis reliability
        Why: Downstream systems need to know trustworthiness
        How: Based on context quality and query specificity
        
        Args:
            context: Retrieved context chunks
            query: User query
        
        Returns:
            Confidence score 0.0-1.0
        """
        # Base confidence on context availability
        if len(context) >= 5:
            confidence = 0.85
        elif len(context) >= 3:
            confidence = 0.7
        elif len(context) >= 1:
            confidence = 0.55
        else:
            confidence = 0.0
        
        # Adjust for query complexity
        query_words = len(query.split())
        if query_words > 15:
            confidence *= 0.9  # Complex queries harder to answer
        
        # Boost if context has good length (more detail)
        avg_context_length = sum(len(c) for c in context) / max(len(context), 1)
        if avg_context_length > 200:
            confidence = min(1.0, confidence + 0.05)
        
        return round(confidence, 2)
    
    def get_capabilities(self):
        """
        Return agent capabilities.
        
        Returns:
            AgentCapabilities describing what this agent can do
        """
        return self.capabilities
