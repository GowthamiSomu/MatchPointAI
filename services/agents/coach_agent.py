"""
Coach Agent — Tennis Coaching Specialist

Stateless agent that provides actionable coaching advice and recommendations.

What this agent does:
    - Receives query + context about matches/players
    - Formats coaching prompts
    - Generates actionable advice
    - Returns structured recommendations with reasoning

Why it exists:
    - Separates coaching logic from analysis
    - Provides practical, actionable advice
    - Uses coaching-specific prompt templates
    - Ensures consistent coaching quality

How it works:
    Input: CoachAgentInput (query + context + focus area)
        ↓
    Select coaching prompt template
        ↓
    Format with few-shot examples
        ↓
    Generate coaching advice (would call LLM)
        ↓
    Return AgentOutput with recommendations

Debugging:
    - Check logs for focus area selection
    - Verify few-shot examples are included
    - Inspect confidence based on context
    - Review actionability of advice

Integration:
    - Called by: Orchestrator (parallel with Analyst)
    - Uses: PromptManager with COACHING_ADVICE template
    - Receives: Context from Data Agent
    - Returns: Advice to GraphState

Note: Like Analyst, this demonstrates structure. 
Production would call LLM for personalized coaching.
"""

from typing import Optional

from services.retrieval.prompt_templates import PromptManager, PromptType
from services.agents.schemas import (
    CoachAgentInput,
    AgentOutput,
    AgentType,
    AGENT_CAPABILITIES
)
from services.agents.llm_client import get_llm_client, LLMClient
from shared.logging import get_logger

logger = get_logger(__name__)


class CoachAgent:
    """
    Coaching advice agent.
    
    Stateless processor that provides tennis coaching recommendations.
    No memory, no side effects, pure function.
    """
    
    def __init__(
        self,
        prompt_manager: Optional[PromptManager] = None,
        llm_client: Optional[LLMClient] = None,
        use_llm: bool = True
    ):
        """
        Initialize coach agent.
        
        Args:
            prompt_manager: PromptManager instance (creates new if None)
            llm_client: LLM client for inference (creates new if None)
            use_llm: Whether to use actual LLM (False = placeholder mode)
        """
        self.prompt_manager = prompt_manager or PromptManager()
        self.llm_client = llm_client or (get_llm_client() if use_llm else None)
        self.use_llm = use_llm and (self.llm_client is not None)
        self.capabilities = AGENT_CAPABILITIES[AgentType.COACH]
        
        logger.info(
            "CoachAgent initialized",
            expertise=self.capabilities.expertise,
            use_llm=self.use_llm
        )
    
    def process(self, agent_input: CoachAgentInput) -> AgentOutput:
        """
        Process coaching advice request.
        
        What happens:
            1. Validate context availability
            2. Select coaching prompt template
            3. Include few-shot examples
            4. Generate recommendations (simulated)
            5. Return structured advice
        
        Args:
            agent_input: Validated input with query and context
        
        Returns:
            AgentOutput with coaching advice
        
        Example:
            >>> agent = CoachAgent()
            >>> result = agent.process(CoachAgentInput(
            ...     query="How should I improve my serve?",
            ...     context=["Serve stats...", "Technique tips..."],
            ...     coaching_focus="technique"
            ... ))
            >>> print(result.response)
        """
        logger.info(
            "CoachAgent processing query",
            query=agent_input.query,
            focus=agent_input.coaching_focus,
            context_chunks=len(agent_input.context)
        )
        
        # Validate we have context
        if not agent_input.context:
            return AgentOutput(
                response="I need match data or player information to provide coaching advice. Let's retrieve some relevant examples first.",
                confidence=0.0,
                sources=[],
                reasoning="No context provided for coaching recommendations",
                next_action="retrieve_data"
            )
        
        # Format coaching prompt (includes few-shot examples)
        formatted_prompt = self.prompt_manager.format_prompt(
            prompt_type=PromptType.COACHING_ADVICE,
            query=agent_input.query,
            context=agent_input.context
        )
        
        # Generate coaching advice (LLM or placeholder)
        advice = self._generate_coaching_advice(
            agent_input,
            formatted_prompt
        )
        
        # Calculate confidence
        confidence = self._calculate_confidence(
            agent_input.context,
            agent_input.coaching_focus
        )
        
        # Build reasoning
        reasoning = (
            f"Generated coaching advice using {len(agent_input.context)} context examples. "
            f"Focus area: {agent_input.coaching_focus}. "
            f"Template includes few-shot examples for better recommendations."
        )
        
        # Identify sources used
        sources = list(range(min(2, len(agent_input.context))))
        
        output = AgentOutput(
            response=advice,
            confidence=confidence,
            sources=sources,
            reasoning=reasoning,
            next_action=None,
            metadata={
                "prompt_type": "coaching_advice",
                "coaching_focus": agent_input.coaching_focus,
                "template_version": formatted_prompt['metadata']['template_version'],
                "few_shot_examples": "included"
            }
        )
        
        logger.info(
            "CoachAgent completed",
            confidence=confidence,
            response_length=len(advice),
            focus=agent_input.coaching_focus
        )
        
        return output
    
    def _generate_coaching_advice(
        self,
        agent_input: CoachAgentInput,
        formatted_prompt: dict
    ) -> str:
        """
        Generate coaching recommendations.
        
        What: Produces actionable coaching advice
        Why: Calls LLM for personalized coaching or uses placeholder
        How: Uses LLM client with formatted prompts
        
        Args:
            agent_input: Input with query and context
            formatted_prompt: Formatted prompt from PromptManager
        
        Returns:
            Coaching advice text
        """
        # Use actual LLM if available
        if self.use_llm and self.llm_client:
            try:
                logger.info(
                    "Calling LLM for coaching advice",
                    model=self.llm_client.model,
                    query=agent_input.query[:50],
                    focus=agent_input.coaching_focus
                )
                
                response = self.llm_client.generate(
                    system=formatted_prompt['system'],
                    user=formatted_prompt['user'],
                    temperature=0.8,  # More creative for coaching
                    max_tokens=2000
                )
                
                logger.info(
                    "LLM coaching advice generated",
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
        focus_tips = {
            "strategy": "tactical game plans and match strategy",
            "technique": "stroke mechanics and technical execution",
            "mental": "mental toughness and psychological preparation",
            "general": "overall game improvement"
        }
        
        focus_desc = focus_tips.get(agent_input.coaching_focus, "tennis development")
        
        advice = f"""**Coaching Advice: {agent_input.query}**

**Focus Area:** {agent_input.coaching_focus.capitalize()} - {focus_desc}

**Based on Match Examples:** {len(agent_input.context)} relevant situations analyzed

**Key Recommendations:**

1. **Immediate Actions**
   - Review the match examples provided in context
   - Identify patterns from successful players
   - Focus on repeatable techniques

2. **Technical Points**
   - Context shows specific tactical situations
   - Study how top players handle similar scenarios
   - Practice under match-like conditions

3. **Strategic Approach**
   - Adapt tactics based on opponent and surface
   - Build points systematically
   - Maintain consistency in execution

**Practice Drills:**
Based on the match data, I recommend:
- Drills that simulate the situations shown in context
- Progressive difficulty to build confidence
- Match play to test improvements

**Mindset:**
- Stay patient and trust the process
- Focus on controllables (your preparation, effort, attitude)
- Learn from both wins and losses in the examples

**Next Steps:**
- Apply these principles in practice
- Track progress with specific metrics
- Adjust based on results

**Note:** This is a placeholder response demonstrating the coaching framework. 
In production, this would be personalized advice from an LLM based on:
- System message: {len(formatted_prompt['system'])} chars (coaching expertise)
- User message: {len(formatted_prompt['user'])} chars (your specific situation)
- Few-shot examples: Included for better recommendations
- Template: {formatted_prompt['metadata']['template_name']}
"""
        
        return advice.strip()
    
    def _calculate_confidence(self, context: list, focus: str) -> float:
        """
        Calculate confidence in coaching advice.
        
        What: Scores advice reliability
        Why: Users need to know how solid the recommendations are
        How: Based on context quality and focus specificity
        
        Args:
            context: Retrieved context chunks
            focus: Coaching focus area
        
        Returns:
            Confidence score 0.0-1.0
        """
        # Base confidence on context
        if len(context) >= 4:
            confidence = 0.8
        elif len(context) >= 2:
            confidence = 0.65
        elif len(context) >= 1:
            confidence = 0.5
        else:
            confidence = 0.0
        
        # Boost for specific focus (easier to give targeted advice)
        if focus in ["technique", "strategy"]:
            confidence = min(1.0, confidence + 0.1)
        
        return round(confidence, 2)
    
    def get_capabilities(self):
        """
        Return agent capabilities.
        
        Returns:
            AgentCapabilities describing what this agent can do
        """
        return self.capabilities
