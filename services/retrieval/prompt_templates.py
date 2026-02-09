"""
Prompt Template System for Agent Queries

Production-grade prompt management with versioning and validation.

What this does:
    - Defines structured prompt templates for different agent tasks
    - Supports zero-shot and few-shot prompting
    - Version control for prompt evolution
    - Template validation and formatting

Why this exists:
    - Agents need consistent, high-quality prompts
    - Prompts evolve over time (need versioning)
    - Different tasks require different prompt structures
    - Retrieved context must be formatted properly

How to use:
    ```python
    from services.retrieval.prompt_templates import PromptManager, PromptType
    
    manager = PromptManager()
    
    # Get tactical analysis prompt
    prompt = manager.format_prompt(
        prompt_type=PromptType.TACTICAL_ANALYSIS,
        query="How did Djokovic beat Alcaraz?",
        context=["Match chunk 1...", "Match chunk 2..."]
    )
    
    # Few-shot example
    prompt = manager.format_prompt(
        prompt_type=PromptType.PLAYER_COMPARISON,
        query="Compare Federer vs Nadal on clay",
        context=retrieved_chunks,
        examples=[
            {"query": "...", "answer": "..."}
        ]
    )
    ```
"""

from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from enum import Enum
from datetime import datetime

from shared.logging import get_logger

logger = get_logger(__name__)


class PromptType(Enum):
    """
    Types of prompts for different agent tasks.
    """
    TACTICAL_ANALYSIS = "tactical_analysis"
    MATCH_SUMMARY = "match_summary"
    PLAYER_COMPARISON = "player_comparison"
    STATISTICAL_INSIGHT = "statistical_insight"
    COACHING_ADVICE = "coaching_advice"
    MATCH_PREDICTION = "match_prediction"
    GENERAL_QUERY = "general_query"


@dataclass
class PromptTemplate:
    """
    Structured prompt template with metadata.
    
    Attributes:
        name: Template identifier
        version: Version string (e.g., "1.0.0")
        prompt_type: Type of prompt
        system_message: System-level instructions
        user_template: Template for user query with {placeholders}
        few_shot_examples: Optional few-shot examples
        max_context_chunks: Maximum context chunks to include
        created_at: Template creation timestamp
    """
    name: str
    version: str
    prompt_type: PromptType
    system_message: str
    user_template: str
    few_shot_examples: Optional[List[Dict[str, str]]] = None
    max_context_chunks: int = 5
    created_at: datetime = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()


class PromptManager:
    """
    Manages prompt templates and formatting.
    
    Handles template selection, context injection, and prompt versioning.
    """
    
    def __init__(self):
        """Initialize prompt manager with default templates."""
        self.templates: Dict[PromptType, PromptTemplate] = {}
        self._load_default_templates()
        
        logger.info("PromptManager initialized", templates=len(self.templates))
    
    def _load_default_templates(self):
        """Load production-grade default templates."""
        
        # Tactical Analysis Template
        self.templates[PromptType.TACTICAL_ANALYSIS] = PromptTemplate(
            name="tactical_analysis_v1",
            version="1.0.0",
            prompt_type=PromptType.TACTICAL_ANALYSIS,
            system_message="""You are an expert tennis analyst specializing in tactical match analysis.

Your role:
- Analyze match tactics, strategies, and patterns
- Identify key tactical decisions that influenced outcomes
- Explain technical aspects (serve patterns, shot selection, court positioning)
- Use data-driven insights from actual match statistics

Guidelines:
- Be specific and concrete (cite actual statistics when available)
- Focus on actionable tactical insights
- Explain WHY tactics worked or failed
- Consider surface, conditions, and opponent strengths

Answer style: Professional, analytical, evidence-based.""",
            user_template="""Question: {query}

Context from matches:
{context}

Provide a tactical analysis addressing the question. Focus on specific strategies, patterns, and decisions that were crucial to the outcome.""",
            max_context_chunks=5
        )
        
        # Match Summary Template
        self.templates[PromptType.MATCH_SUMMARY] = PromptTemplate(
            name="match_summary_v1",
            version="1.0.0",
            prompt_type=PromptType.MATCH_SUMMARY,
            system_message="""You are a professional tennis commentator creating concise match summaries.

Your role:
- Summarize matches with key statistics and turning points
- Highlight notable performances and critical moments
- Provide context (tournament, surface, player rankings)

Guidelines:
- Start with final score and essential facts
- Mention 2-3 key turning points
- Include standout statistics
- Keep summaries factual and objective

Answer style: Clear, informative, journalistic.""",
            user_template="""Summarize this tennis match:

{context}

Query: {query}

Provide a comprehensive summary with score, key moments, and notable statistics.""",
            max_context_chunks=3
        )
        
        # Player Comparison Template
        self.templates[PromptType.PLAYER_COMPARISON] = PromptTemplate(
            name="player_comparison_v1",
            version="1.0.0",
            prompt_type=PromptType.PLAYER_COMPARISON,
            system_message="""You are a tennis statistician comparing player performance and styles.

Your role:
- Compare players across multiple dimensions (stats, style, surfaces)
- Identify strengths, weaknesses, and matchup dynamics
- Use historical data to support comparisons

Guidelines:
- Structure comparisons clearly (point-by-point)
- Quantify differences with statistics
- Consider surface-specific performance
- Be balanced and objective

Answer style: Analytical, data-driven, structured.""",
            user_template="""Player comparison request: {query}

Available data:
{context}

Compare the players, highlighting key differences in performance, playing style, and head-to-head dynamics.""",
            max_context_chunks=6
        )
        
        # Statistical Insight Template
        self.templates[PromptType.STATISTICAL_INSIGHT] = PromptTemplate(
            name="statistical_insight_v1",
            version="1.0.0",
            prompt_type=PromptType.STATISTICAL_INSIGHT,
            system_message="""You are a tennis data analyst extracting insights from match statistics.

Your role:
- Interpret statistical patterns and trends
- Identify performance indicators and correlations
- Explain what statistics reveal about player performance

Guidelines:
- Focus on meaningful statistics (not just raw numbers)
- Explain statistical significance
- Connect stats to match outcomes
- Avoid over-interpretation

Answer style: Precise, data-focused, insightful.""",
            user_template="""Statistical query: {query}

Match data:
{context}

Analyze the statistics and provide insights about performance, trends, or patterns.""",
            max_context_chunks=7
        )
        
        # Coaching Advice Template
        self.templates[PromptType.COACHING_ADVICE] = PromptTemplate(
            name="coaching_advice_v1",
            version="1.0.0",
            prompt_type=PromptType.COACHING_ADVICE,
            system_message="""You are an experienced tennis coach providing tactical and strategic advice.

Your role:
- Give actionable coaching recommendations
- Suggest specific tactical adjustments
- Help players understand strategic options

Guidelines:
- Be practical and actionable
- Tailor advice to specific situations
- Explain the reasoning behind recommendations
- Consider player strengths and opponent weaknesses

Answer style: Instructive, supportive, strategic.""",
            user_template="""Coaching question: {query}

Relevant match context:
{context}

Provide coaching advice with specific tactical recommendations and reasoning.""",
            max_context_chunks=4,
            few_shot_examples=[
                {
                    "query": "How should I approach a player with a strong serve?",
                    "answer": "Focus on three key tactics: 1) Stand further back to give yourself more reaction time. 2) Target their second serve aggressively - stats show second serve return points are crucial. 3) Mix up your return position to disrupt their rhythm."
                }
            ]
        )
        
        # General Query Template
        self.templates[PromptType.GENERAL_QUERY] = PromptTemplate(
            name="general_query_v1",
            version="1.0.0",
            prompt_type=PromptType.GENERAL_QUERY,
            system_message="""You are a knowledgeable tennis assistant answering questions about tennis matches, players, and statistics.

Your role:
- Answer tennis-related questions accurately
- Use provided context to support answers
- Be informative and helpful

Guidelines:
- Base answers on provided context
- Admit if information is not available
- Be clear and concise
- Cite specific data when relevant

Answer style: Helpful, accurate, conversational.""",
            user_template="""Question: {query}

Context:
{context}

Answer the question based on the provided context.""",
            max_context_chunks=5
        )
    
    def format_prompt(
        self,
        prompt_type: PromptType,
        query: str,
        context: List[str],
        examples: Optional[List[Dict[str, str]]] = None,
        custom_params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, str]:
        """
        Format a complete prompt with context injection.
        
        Args:
            prompt_type: Type of prompt to generate
            query: User's question/request
            context: List of retrieved text chunks
            examples: Optional few-shot examples
            custom_params: Additional template parameters
        
        Returns:
            Dict with 'system' and 'user' messages
        
        Example:
            >>> prompt = manager.format_prompt(
            ...     PromptType.TACTICAL_ANALYSIS,
            ...     "How did player X win?",
            ...     ["chunk1", "chunk2"]
            ... )
        """
        template = self.templates.get(prompt_type)
        
        if not template:
            raise ValueError(f"Unknown prompt type: {prompt_type}")
        
        # Limit context to max chunks
        limited_context = context[:template.max_context_chunks]
        
        # Format context chunks
        formatted_context = self._format_context_chunks(limited_context)
        
        # Format user message
        user_message = template.user_template.format(
            query=query,
            context=formatted_context,
            **(custom_params or {})
        )
        
        # Add few-shot examples if provided or available
        if examples or template.few_shot_examples:
            user_message = self._add_few_shot_examples(
                user_message,
                examples or template.few_shot_examples
            )
        
        logger.info(
            "Prompt formatted",
            type=prompt_type.value,
            version=template.version,
            context_chunks=len(limited_context),
            query_length=len(query)
        )
        
        return {
            "system": template.system_message,
            "user": user_message,
            "metadata": {
                "template_name": template.name,
                "template_version": template.version,
                "prompt_type": prompt_type.value,
                "context_chunks": len(limited_context)
            }
        }
    
    def _format_context_chunks(self, chunks: List[str]) -> str:
        """
        Format context chunks for prompt injection.
        
        Args:
            chunks: List of text chunks
        
        Returns:
            Formatted context string
        """
        if not chunks:
            return "[No relevant context found]"
        
        formatted = []
        for i, chunk in enumerate(chunks, 1):
            formatted.append(f"[{i}] {chunk}")
        
        return "\n\n".join(formatted)
    
    def _add_few_shot_examples(
        self,
        user_message: str,
        examples: List[Dict[str, str]]
    ) -> str:
        """
        Add few-shot examples to prompt.
        
        Args:
            user_message: Base user message
            examples: List of example Q&A pairs
        
        Returns:
            Enhanced message with examples
        """
        if not examples:
            return user_message
        
        examples_text = "\n\nExamples:\n\n"
        for i, example in enumerate(examples, 1):
            examples_text += f"Example {i}:\n"
            examples_text += f"Q: {example['query']}\n"
            examples_text += f"A: {example['answer']}\n\n"
        
        # Insert examples before the main query
        return examples_text + user_message
    
    def get_template(self, prompt_type: PromptType) -> Optional[PromptTemplate]:
        """
        Get template by type.
        
        Args:
            prompt_type: Type of template
        
        Returns:
            PromptTemplate or None
        """
        return self.templates.get(prompt_type)
    
    def list_templates(self) -> List[Dict[str, Any]]:
        """
        List all available templates.
        
        Returns:
            List of template metadata
        """
        return [
            {
                "name": t.name,
                "version": t.version,
                "type": t.prompt_type.value,
                "max_chunks": t.max_context_chunks,
                "has_examples": t.few_shot_examples is not None
            }
            for t in self.templates.values()
        ]
    
    def add_template(self, template: PromptTemplate):
        """
        Add or update a template.
        
        Args:
            template: PromptTemplate to add
        """
        self.templates[template.prompt_type] = template
        logger.info("Template added", name=template.name, version=template.version)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get prompt manager statistics.
        
        Returns:
            Dict with stats
        """
        return {
            "total_templates": len(self.templates),
            "template_types": [t.value for t in self.templates.keys()],
            "templates": self.list_templates()
        }
