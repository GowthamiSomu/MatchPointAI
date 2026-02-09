"""
Agent Response Evaluator

WHAT: Evaluation hooks for agent quality assessment
WHY: 
  - Need objective metrics to measure agent performance
  - Track improvements after fine-tuning or prompt changes
  - Identify failure modes and areas for improvement
  
HOW:
  - Implements RAGAS-style metrics (faithfulness, relevance, precision)
  - Also includes custom tennis-specific metrics
  - Stores evaluation results for analysis

RAGAS METRICS EXPLAINED:
  1. Faithfulness: Does response align with retrieved context?
     - Checks if agent "hallucinated" facts not in context
     
  2. Answer Relevance: Does response address the query?
     - Measures semantic similarity between query and response
     
  3. Context Precision: Is retrieved context actually useful?
     - Checks if top results are more relevant than lower results
     
  4. Context Recall: Did we retrieve all necessary context?
     - Checks if ground truth facts are in retrieved context

USAGE:
    evaluator = ResponseEvaluator()
    
    # Evaluate agent response
    metrics = evaluator.evaluate(
        query="What is Djokovic's serve pattern?",
        response="Djokovic targets opponent's backhand...",
        retrieved_context=[doc1, doc2, doc3],
        ground_truth="Djokovic primarily serves to backhand..."
    )
    
    print(f"Faithfulness: {metrics.faithfulness:.2f}")
    print(f"Relevance: {metrics.relevance:.2f}")

DEBUGGING:
    - Low faithfulness → Agent hallucinating
    - Low relevance → Prompt engineering issue
    - Low context precision → Retrieval strategy problem
"""

import hashlib
import json
import re
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional, Any

import structlog

try:
    from sentence_transformers import SentenceTransformer, util
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

logger = structlog.get_logger()


@dataclass
class EvaluationMetrics:
    """
    Comprehensive evaluation metrics for agent responses
    
    Based on RAGAS framework with tennis-specific additions.
    """
    # RAGAS metrics
    faithfulness: float  # 0.0 - 1.0
    answer_relevance: float  # 0.0 - 1.0
    context_precision: float  # 0.0 - 1.0
    context_recall: float  # 0.0 - 1.0
    
    # Custom metrics
    has_player_names: bool  # Does response mention relevant players?
    has_statistics: bool  # Does response include stats/numbers?
    has_tactical_keywords: bool  # Uses tennis tactical terms?
    response_length: int  # Character count
    
    # Metadata
    query: str
    timestamp: str
    
    @property
    def overall_score(self) -> float:
        """
        Combined score (0.0 - 1.0)
        
        Weighted average of RAGAS metrics.
        """
        weights = {
            "faithfulness": 0.3,
            "answer_relevance": 0.3,
            "context_precision": 0.2,
            "context_recall": 0.2
        }
        
        return (
            weights["faithfulness"] * self.faithfulness +
            weights["answer_relevance"] * self.answer_relevance +
            weights["context_precision"] * self.context_precision +
            weights["context_recall"] * self.context_recall
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)
    
    def __str__(self) -> str:
        return (
            f"EvaluationMetrics(\n"
            f"  Overall: {self.overall_score:.2f}\n"
            f"  Faithfulness: {self.faithfulness:.2f}\n"
            f"  Relevance: {self.answer_relevance:.2f}\n"
            f"  Context Precision: {self.context_precision:.2f}\n"
            f"  Context Recall: {self.context_recall:.2f}\n"
            f")"
        )


class ResponseEvaluator:
    """
    Evaluates agent response quality
    
    Uses semantic similarity and rule-based checks.
    Can integrate with LLM for more sophisticated evaluation.
    """
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        use_llm_judge: bool = False
    ):
        """
        Args:
            model_name: SentenceTransformer model for embeddings
            use_llm_judge: Use LLM for faithfulness assessment (expensive)
        """
        self.model_name = model_name
        self.use_llm_judge = use_llm_judge
        
        # Load embedding model
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            self.model = SentenceTransformer(model_name)
            logger.info(
                "ResponseEvaluator initialized",
                model=model_name,
                use_llm_judge=use_llm_judge
            )
        else:
            logger.warning(
                "sentence-transformers not available, "
                "using rule-based evaluation only"
            )
            self.model = None
        
        # Tennis tactical keywords
        self.tactical_keywords = {
            "serve", "return", "forehand", "backhand", "slice",
            "topspin", "volley", "smash", "lob", "dropshot",
            "baseline", "net", "approach", "passing shot",
            "cross-court", "down-the-line", "inside-out",
            "first serve", "second serve", "break point",
            "rally", "winner", "unforced error"
        }
    
    def evaluate(
        self,
        query: str,
        response: str,
        retrieved_context: List[Dict[str, Any]],
        ground_truth: Optional[str] = None
    ) -> EvaluationMetrics:
        """
        Evaluate agent response
        
        Args:
            query: Original user query
            response: Agent's response
            retrieved_context: List of retrieved documents
            ground_truth: Expected answer (optional, for context recall)
            
        Returns:
            Evaluation metrics
        """
        logger.info("Evaluating response", query=query[:50])
        
        # Calculate RAGAS metrics
        faithfulness = self._calculate_faithfulness(
            response, retrieved_context
        )
        answer_relevance = self._calculate_answer_relevance(
            query, response
        )
        context_precision = self._calculate_context_precision(
            query, retrieved_context
        )
        context_recall = self._calculate_context_recall(
            ground_truth, retrieved_context
        ) if ground_truth else 0.0
        
        # Calculate custom metrics
        has_player_names = self._check_player_names(response)
        has_statistics = self._check_statistics(response)
        has_tactical_keywords = self._check_tactical_keywords(response)
        
        metrics = EvaluationMetrics(
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            context_precision=context_precision,
            context_recall=context_recall,
            has_player_names=has_player_names,
            has_statistics=has_statistics,
            has_tactical_keywords=has_tactical_keywords,
            response_length=len(response),
            query=query,
            timestamp=datetime.now().isoformat()
        )
        
        logger.info(
            "Evaluation complete",
            overall_score=metrics.overall_score,
            faithfulness=faithfulness,
            relevance=answer_relevance
        )
        
        return metrics
    
    def _calculate_faithfulness(
        self,
        response: str,
        context: List[Dict[str, Any]]
    ) -> float:
        """
        Faithfulness: Does response align with context?
        
        Checks if claims in response are supported by context.
        Uses semantic similarity between response sentences and context.
        """
        if not context or not response:
            return 0.0
        
        if not self.model:
            # Fallback: simple keyword overlap
            context_text = " ".join(
                [doc.get("content", "") for doc in context]
            )
            response_words = set(response.lower().split())
            context_words = set(context_text.lower().split())
            overlap = len(response_words & context_words)
            return min(1.0, overlap / max(1, len(response_words)))
        
        # Split response into sentences
        response_sentences = [
            s.strip()
            for s in re.split(r'[.!?]', response)
            if s.strip()
        ]
        
        if not response_sentences:
            return 0.0
        
        # Get context text
        context_text = " ".join(
            [doc.get("content", "") for doc in context]
        )
        
        # Calculate similarity for each sentence
        response_embeddings = self.model.encode(
            response_sentences,
            convert_to_tensor=True
        )
        context_embedding = self.model.encode(
            context_text,
            convert_to_tensor=True
        )
        
        # Check if each sentence is supported by context
        similarities = util.cos_sim(
            response_embeddings,
            context_embedding.unsqueeze(0)
        )
        
        # Faithfulness = % of sentences with high similarity to context
        supported_count = sum(
            1 for sim in similarities
            if sim.item() > 0.5  # Threshold for "supported"
        )
        
        faithfulness = supported_count / len(response_sentences)
        return float(faithfulness)
    
    def _calculate_answer_relevance(
        self,
        query: str,
        response: str
    ) -> float:
        """
        Answer Relevance: Does response address the query?
        
        Measures semantic similarity between query and response.
        """
        if not query or not response:
            return 0.0
        
        if not self.model:
            # Fallback: keyword overlap
            query_words = set(query.lower().split())
            response_words = set(response.lower().split())
            overlap = len(query_words & response_words)
            return min(1.0, overlap / max(1, len(query_words)))
        
        # Calculate semantic similarity
        query_embedding = self.model.encode(
            query,
            convert_to_tensor=True
        )
        response_embedding = self.model.encode(
            response,
            convert_to_tensor=True
        )
        
        similarity = util.cos_sim(
            query_embedding,
            response_embedding
        )
        
        return float(similarity.item())
    
    def _calculate_context_precision(
        self,
        query: str,
        context: List[Dict[str, Any]]
    ) -> float:
        """
        Context Precision: Is retrieved context useful?
        
        Checks if top-ranked results are more relevant than lower ones.
        Good retrieval should have precision@K decreasing as K increases.
        """
        if not context or not self.model:
            return 0.0
        
        # Get context texts
        context_texts = [
            doc.get("content", "")
            for doc in context
            if doc.get("content")
        ]
        
        if not context_texts:
            return 0.0
        
        # Calculate relevance for each context
        query_embedding = self.model.encode(
            query,
            convert_to_tensor=True
        )
        context_embeddings = self.model.encode(
            context_texts,
            convert_to_tensor=True
        )
        
        similarities = util.cos_sim(
            query_embedding.unsqueeze(0),
            context_embeddings
        )[0]
        
        # Precision: Are top results more relevant?
        # Check if similarities are descending
        is_descending = all(
            similarities[i] >= similarities[i+1]
            for i in range(len(similarities) - 1)
        )
        
        if is_descending:
            precision = 1.0
        else:
            # Calculate rank correlation
            ideal_order = sorted(range(len(similarities)), key=lambda i: -similarities[i])
            actual_order = list(range(len(similarities)))
            
            # Kendall tau distance
            inversions = sum(
                1 for i in range(len(ideal_order))
                for j in range(i + 1, len(ideal_order))
                if (ideal_order[i] > ideal_order[j]) != (actual_order[i] > actual_order[j])
            )
            max_inversions = len(ideal_order) * (len(ideal_order) - 1) // 2
            precision = 1.0 - (inversions / max(1, max_inversions))
        
        return float(precision)
    
    def _calculate_context_recall(
        self,
        ground_truth: Optional[str],
        context: List[Dict[str, Any]]
    ) -> float:
        """
        Context Recall: Did we retrieve all necessary context?
        
        Checks if ground truth facts are present in retrieved context.
        Requires labeled ground truth data.
        """
        if not ground_truth or not context:
            return 0.0
        
        if not self.model:
            # Fallback: keyword overlap
            context_text = " ".join(
                [doc.get("content", "") for doc in context]
            )
            gt_words = set(ground_truth.lower().split())
            context_words = set(context_text.lower().split())
            overlap = len(gt_words & context_words)
            return min(1.0, overlap / max(1, len(gt_words)))
        
        # Get context text
        context_text = " ".join(
            [doc.get("content", "") for doc in context]
        )
        
        # Calculate similarity
        gt_embedding = self.model.encode(
            ground_truth,
            convert_to_tensor=True
        )
        context_embedding = self.model.encode(
            context_text,
            convert_to_tensor=True
        )
        
        similarity = util.cos_sim(
            gt_embedding,
            context_embedding
        )
        
        return float(similarity.item())
    
    def _check_player_names(self, text: str) -> bool:
        """Check if response mentions player names"""
        # Common tennis player name patterns
        player_patterns = [
            r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',  # First Last
            r'\b(Djokovic|Nadal|Federer|Murray|Thiem|Tsitsipas)\b',
            r'\b(Williams|Osaka|Halep|Swiatek|Barty)\b'
        ]
        
        for pattern in player_patterns:
            if re.search(pattern, text):
                return True
        return False
    
    def _check_statistics(self, text: str) -> bool:
        """Check if response includes statistics/numbers"""
        # Look for percentages, numbers with units, stats
        stat_patterns = [
            r'\d+%',  # 65%
            r'\d+\s*mph',  # 120 mph
            r'\d+\s*km/h',  # 200 km/h
            r'\d+-\d+',  # 6-4, 7-5
            r'\b\d+\.\d+\b'  # 2.5
        ]
        
        for pattern in stat_patterns:
            if re.search(pattern, text):
                return True
        return False
    
    def _check_tactical_keywords(self, text: str) -> bool:
        """Check if response uses tennis tactical terminology"""
        text_lower = text.lower()
        return any(
            keyword in text_lower
            for keyword in self.tactical_keywords
        )


class EvaluationLogger:
    """
    Logs evaluation results for analysis
    
    Stores metrics to file for later analysis and visualization.
    """
    
    def __init__(self, log_file: str = "evaluation_results.jsonl"):
        """
        Args:
            log_file: Path to JSONL log file
        """
        self.log_file = log_file
        logger.info("EvaluationLogger initialized", log_file=log_file)
    
    def log(self, metrics: EvaluationMetrics) -> None:
        """
        Log evaluation metrics
        
        Args:
            metrics: Metrics to log
        """
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics.to_dict()) + "\n")
        
        logger.debug("Metrics logged", query=metrics.query[:50])
    
    def load_all(self) -> List[EvaluationMetrics]:
        """Load all logged metrics"""
        metrics = []
        
        try:
            with open(self.log_file, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    # Reconstruct metrics object
                    metric = EvaluationMetrics(**data)
                    metrics.append(metric)
        except FileNotFoundError:
            logger.warning("Log file not found", log_file=self.log_file)
        
        return metrics
    
    def get_average_scores(self) -> Dict[str, float]:
        """Calculate average scores across all evaluations"""
        metrics = self.load_all()
        
        if not metrics:
            return {}
        
        return {
            "overall": sum(m.overall_score for m in metrics) / len(metrics),
            "faithfulness": sum(m.faithfulness for m in metrics) / len(metrics),
            "relevance": sum(m.answer_relevance for m in metrics) / len(metrics),
            "precision": sum(m.context_precision for m in metrics) / len(metrics),
            "recall": sum(m.context_recall for m in metrics) / len(metrics),
        }


# Example usage
if __name__ == "__main__":
    # Configure logging
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer()
        ]
    )
    
    print("=" * 70)
    print("Response Evaluator Demo")
    print("=" * 70)
    
    # Create evaluator
    evaluator = ResponseEvaluator()
    
    # Mock data
    query = "What is Djokovic's serve pattern on break points?"
    
    response = """
    Djokovic typically targets the opponent's backhand on break points,
    serving at 65% first serve percentage with an average speed of 120 mph.
    He uses a mix of slice and topspin serves to keep opponents off balance.
    """
    
    retrieved_context = [
        {
            "content": "Djokovic's serve strategy focuses on the backhand side, "
                      "especially in pressure situations. His first serve percentage "
                      "on break points is 65%.",
            "metadata": {"player": "Djokovic", "category": "serve"}
        },
        {
            "content": "Against right-handed opponents, Djokovic serves wide to "
                      "the backhand to set up his forehand. Average speed 120 mph.",
            "metadata": {"player": "Djokovic", "category": "tactics"}
        }
    ]
    
    ground_truth = "Djokovic serves to the backhand on break points with 65% first serve rate."
    
    # Evaluate
    print("\nEvaluating response...")
    metrics = evaluator.evaluate(
        query=query,
        response=response,
        retrieved_context=retrieved_context,
        ground_truth=ground_truth
    )
    
    print(f"\n{metrics}")
    
    # Log results
    logger_inst = EvaluationLogger(log_file="demo_eval.jsonl")
    logger_inst.log(metrics)
    
    print(f"\n✓ Metrics logged to demo_eval.jsonl")
