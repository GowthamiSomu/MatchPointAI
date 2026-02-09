"""
Vector Store Schemas

WHAT: Pydantic models for vector storage and retrieval
WHY: Type-safe data structures for PostgreSQL + pgvector
HOW: Define models for documents, search results, and filters
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum


class VectorDocument(BaseModel):
    """Document to be stored in vector database."""
    id: Optional[str] = None
    text: str
    embedding: List[float]
    metadata: Dict[str, Any]
    chunk_type: str
    source_match_id: Optional[str] = None
    embedding_model: str
    token_count: int
    created_at: datetime = Field(default_factory=datetime.utcnow)


class SearchFilter(BaseModel):
    """Metadata filters for vector search."""
    tournament_name: Optional[str] = None
    tournament_level: Optional[str] = None
    surface: Optional[str] = None
    round: Optional[str] = None
    winner_name: Optional[str] = None
    loser_name: Optional[str] = None
    min_winner_rank: Optional[int] = None
    max_winner_rank: Optional[int] = None
    min_loser_rank: Optional[int] = None
    max_loser_rank: Optional[int] = None
    year: Optional[int] = None
    has_stats: Optional[bool] = None
    chunk_type: Optional[str] = None


class SimilarityMetric(str, Enum):
    """Vector similarity metrics."""
    COSINE = "cosine"
    L2 = "l2"
    DOT_PRODUCT = "dot_product"
    
    def to_operator(self) -> str:
        """Convert to pgvector operator."""
        operators = {
            "cosine": "<=>",
            "l2": "<->",
            "dot_product": "<#>"
        }
        return operators[self.value]


class SearchResult(BaseModel):
    """Single search result with similarity score."""
    document: VectorDocument
    similarity_score: float
    rank: int


class SearchQuery(BaseModel):
    """Vector search query with parameters."""
    query_embedding: List[float]
    filters: Optional[SearchFilter] = None
    limit: int = Field(default=10, ge=1, le=100)
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    similarity_metric: SimilarityMetric = SimilarityMetric.COSINE


class SearchResponse(BaseModel):
    """Complete search response with metadata."""
    results: List[SearchResult]
    total_results: int
    query_time_ms: float
    filters_applied: Optional[Dict[str, Any]] = None


class InsertStats(BaseModel):
    """Statistics for bulk insertion."""
    total_inserted: int = 0
    total_failed: int = 0
    insertion_time_ms: float = 0.0
    avg_time_per_doc_ms: float = 0.0
