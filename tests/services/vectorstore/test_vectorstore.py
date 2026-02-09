"""
Test suite for Vector Store (PostgreSQL + pgvector)

Tests the complete embedding storage and retrieval pipeline.

What it tests:
1. Database connection and pgvector extension
2. Document insertion with embeddings
3. Semantic similarity search
4. Metadata filtering (hybrid search)
5. Database statistics

Prerequisites:
    - PostgreSQL installed and running
    - pgvector extension enabled
    - .env configured with database credentials

How to run:
    # Run all tests
    pytest tests/services/vectorstore/test_vectorstore.py -v
    
    # Skip database tests if PostgreSQL not available
    pytest tests/services/vectorstore/test_vectorstore.py -v -m "not integration"
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import numpy as np
from pathlib import Path

from services.ingestion.parsers.csv_parser import MatchRecord
from services.ingestion.normalizer import MatchNormalizer, DocumentChunk
from services.embeddings.embedder import Embedder, EmbeddedChunk
from services.vectorstore.pgvector_client import PgVectorClient
from services.vectorstore.schemas import InsertStats, SearchResponse, SearchResult, VectorDocument


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture
def sample_match():
    """Create a sample match record for testing."""
    return MatchRecord(
        tourney_id="2024-M001",
        tourney_name="Australian Open",
        surface="Hard",
        draw_size=128,
        tourney_level="G",
        tourney_date="20240101",
        match_num=1,
        winner_id="12345",
        winner_seed=1,
        winner_entry="",
        winner_name="Roger Federer",
        winner_hand="R",
        winner_ht=185,
        winner_ioc="SUI",
        winner_age=42.5,
        loser_id="67890",
        loser_seed=10,
        loser_entry="",
        loser_name="Rafael Nadal",
        loser_hand="L",
        loser_ht=185,
        loser_ioc="ESP",
        loser_age=37.5,
        score="6-4 6-3 6-2",
        best_of=5,
        round="F",
        minutes=120,
        w_ace=12,
        w_df=2,
        w_svpt=100,
        w_1stIn=70,
        w_1stWon=60,
        w_2ndWon=25,
        w_SvGms=15,
        w_bpSaved=5,
        w_bpFaced=7,
        l_ace=8,
        l_df=3,
        l_svpt=95,
        l_1stIn=65,
        l_1stWon=50,
        l_2ndWon=20,
        l_SvGms=14,
        l_bpSaved=3,
        l_bpFaced=8,
        winner_rank=1,
        winner_rank_points=10000,
        loser_rank=5,
        loser_rank_points=7500
    )


@pytest.fixture
def sample_chunks(sample_match):
    """Create normalized document chunks from sample match."""
    normalizer = MatchNormalizer()
    return normalizer.normalize_match(sample_match)


@pytest.fixture
def sample_embedded_chunks(sample_chunks):
    """Create embedded chunks with mock vectors."""
    embedded = []
    for i, chunk in enumerate(sample_chunks):
        embedded.append(EmbeddedChunk(
            text=chunk.text,
            chunk_type=chunk.chunk_type,
            metadata=chunk.metadata,
            embedding=np.random.rand(384).tolist(),  # Mock embedding
            embedding_model="test-model",
            token_count=len(chunk.text.split())
        ))
    return embedded


@pytest.fixture
def mock_client():
    """Create a mock PgVectorClient for unit tests."""
    client = Mock(spec=PgVectorClient)
    
    # Mock test_connection
    client.test_connection.return_value = True
    
    # Mock insert_documents
    client.insert_documents.return_value = InsertStats(
        total_inserted=10,
        total_failed=0,
        insertion_time_ms=100.0,
        avg_time_per_doc_ms=10.0
    )
    
    # Mock search
    mock_doc = VectorDocument(
        id="test-123",
        text="Test match text",
        embedding=[0.1] * 384,
        metadata={"tournament_name": "Test Tournament", "surface": "Hard"},
        chunk_type="statistical",
        embedding_model="test-model",
        token_count=10
    )
    
    mock_result = Mock(spec=SearchResult)
    mock_result.rank = 1
    mock_result.similarity_score = 0.95
    mock_result.document = mock_doc
    
    client.search.return_value = SearchResponse(
        results=[mock_result],
        total_results=1,
        query_time_ms=50.0
    )
    
    # Mock get_stats
    client.get_stats.return_value = {
        'total_documents': 100,
        'embedding_dimension': 384,
        'table_size': '1 MB',
        'chunk_types': {
            'statistical': 50,
            'tactical': 30,
            'context': 20
        }
    }
    
    return client


@pytest.fixture
def client():
    """
    Create a real PgVectorClient for integration tests.
    
    This fixture requires PostgreSQL with pgvector to be running.
    Tests using this fixture should be marked with @pytest.mark.integration
    """
    try:
        client = PgVectorClient()
        if not client.test_connection():
            pytest.skip("PostgreSQL with pgvector is not available")
        yield client
    except Exception as e:
        pytest.skip(f"Cannot connect to PostgreSQL: {e}")


# ============================================================================
# UNIT TESTS (using mocks)
# ============================================================================

def test_mock_insertion(mock_client, sample_embedded_chunks):
    """Test insertion with mocked database."""
    stats = mock_client.insert_documents(sample_embedded_chunks, batch_size=50)
    
    assert stats.total_inserted == 10
    assert stats.total_failed == 0
    assert stats.insertion_time_ms > 0
    mock_client.insert_documents.assert_called_once()


def test_mock_basic_search(mock_client):
    """Test basic search with mocked database."""
    query_embedding = np.random.rand(384).tolist()
    
    response = mock_client.search(
        query_embedding=query_embedding,
        limit=3
    )
    
    assert response.total_results == 1
    assert len(response.results) == 1
    assert response.results[0].similarity_score == 0.95
    mock_client.search.assert_called_once()


def test_mock_filtered_search(mock_client):
    """Test filtered search with mocked database."""
    query_embedding = np.random.rand(384).tolist()
    
    response = mock_client.search(
        query_embedding=query_embedding,
        limit=5,
        filters={"surface": "Hard"}
    )
    
    assert response.total_results > 0
    assert response.results[0].document.metadata["surface"] == "Hard"


def test_mock_stats(mock_client):
    """Test database statistics with mocked database."""
    stats = mock_client.get_stats()
    
    assert stats['total_documents'] == 100
    assert stats['embedding_dimension'] == 384
    assert 'chunk_types' in stats
    assert stats['chunk_types']['statistical'] == 50


# ============================================================================
# INTEGRATION TESTS (require PostgreSQL)
# ============================================================================

@pytest.mark.integration
def test_insertion(client, sample_embedded_chunks):
    """Test bulk insertion of embeddings (requires PostgreSQL)."""
    stats = client.insert_documents(sample_embedded_chunks, batch_size=50)
    
    assert stats.total_inserted > 0
    assert stats.total_failed == 0
    assert stats.insertion_time_ms > 0
    assert stats.avg_time_per_doc_ms > 0


@pytest.mark.integration  
def test_basic_search(client):
    """Test basic semantic search (requires PostgreSQL)."""
    # Generate query embedding
    embedder = Embedder(provider="local")
    query_embedding = embedder.embed_text("Find matches with dominant serving performance")
    
    # Search
    response = client.search(
        query_embedding=query_embedding,
        limit=3
    )
    
    assert response.total_results > 0
    assert len(response.results) <= 3
    assert response.query_time_ms > 0
    
    # Verify result structure
    for result in response.results:
        assert hasattr(result, 'rank')
        assert hasattr(result, 'similarity_score')
        assert hasattr(result, 'document')
        assert 0 <= result.similarity_score <= 1


@pytest.mark.integration
def test_filtered_search(client):
    """Test hybrid search with metadata filters (requires PostgreSQL)."""
    embedder = Embedder(provider="local")
    query_embedding = embedder.embed_text("tennis match statistics")
    
    # Test with surface filter
    response = client.search(
        query_embedding=query_embedding,
        limit=5,
        filters={"surface": "Hard"}
    )
    
    assert response.total_results >= 0
    for result in response.results:
        # If surface in metadata, it should be "Hard"
        if 'surface' in result.document.metadata:
            assert result.document.metadata['surface'] == "Hard"


@pytest.mark.integration
def test_stats(client):
    """Test database statistics retrieval (requires PostgreSQL)."""
    stats = client.get_stats()
    
    assert 'total_documents' in stats
    assert 'embedding_dimension' in stats
    assert 'table_size' in stats
    assert 'chunk_types' in stats
    
    assert stats['total_documents'] >= 0
    assert stats['embedding_dimension'] > 0
    assert isinstance(stats['chunk_types'], dict)
