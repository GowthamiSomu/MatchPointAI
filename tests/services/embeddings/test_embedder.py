"""
Unit tests for Embeddings Service

Tests embedding generation with OpenAI and local models.
Validates batching, token counting, and stats tracking.

Run:
    pytest tests/services/embeddings/test_embedder.py -v
    pytest tests/services/embeddings/test_embedder.py::TestEmbedderLocal -v
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from services.embeddings.embedder import (
    Embedder,
    EmbeddedChunk,
    EmbeddingStats
)
from services.ingestion.normalizer import DocumentChunk


class TestEmbeddedChunk:
    """Tests for EmbeddedChunk model"""
    
    def test_embedded_chunk_creation(self):
        """Test EmbeddedChunk can be created with required fields"""
        chunk = EmbeddedChunk(
            text="Test match analysis",
            embedding=[0.1, 0.2, 0.3],
            metadata={"tournament": "Australian Open"},
            chunk_type="tactical",
            embedding_model="test-model",
            token_count=5
        )
        
        assert chunk.text == "Test match analysis"
        assert len(chunk.embedding) == 3
        assert chunk.metadata["tournament"] == "Australian Open"
        assert chunk.chunk_type == "tactical"
        assert chunk.token_count == 5
    
    def test_embedded_chunk_with_numpy_array(self):
        """Test embedding can be numpy array"""
        embedding_array = np.array([0.5, 0.6, 0.7])
        
        chunk = EmbeddedChunk(
            text="Test",
            embedding=embedding_array.tolist(),
            metadata={},
            chunk_type="stat",
            embedding_model="model",
            token_count=1
        )
        
        assert isinstance(chunk.embedding, list)
        assert len(chunk.embedding) == 3


class TestEmbeddingStats:
    """Tests for EmbeddingStats model"""
    
    def test_stats_initialization(self):
        """Test stats can be created"""
        stats = EmbeddingStats(
            total_chunks=10,
            total_tokens=500,
            model_name="test-model",
            embedding_dimension=384
        )
        
        assert stats.total_chunks == 10
        assert stats.total_tokens == 500
        assert stats.model_name == "test-model"
        assert stats.embedding_dimension == 384


class TestEmbedderInitialization:
    """Tests for Embedder initialization"""
    
    @patch('sentence_transformers.SentenceTransformer')
    def test_local_embedder_initialization(self, mock_st):
        """Test local embedder loads sentence-transformers model"""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_st.return_value = mock_model
        
        embedder = Embedder(provider="local", model_name="all-MiniLM-L6-v2")
        
        assert embedder.provider == "local"
        assert embedder.model_name == "all-MiniLM-L6-v2"
        mock_st.assert_called_once_with("all-MiniLM-L6-v2")
    
    @patch('sentence_transformers.SentenceTransformer')
    def test_default_provider_from_config(self, mock_st):
        """Test embedder uses config defaults"""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_st.return_value = mock_model
        
        embedder = Embedder()
        assert embedder.provider == "local"  # Default from config


class TestEmbedderLocal:
    """Tests for local embedding generation"""
    
    @patch('sentence_transformers.SentenceTransformer')
    def test_embed_single_chunk(self, mock_st):
        """Test embedding single document chunk"""
        # Setup mock model
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        # Return 2D array for batch processing (1 chunk = 1 row)
        mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3]])
        mock_st.return_value = mock_model
        
        # Create embedder and chunk
        embedder = Embedder(provider="local")
        chunk = DocumentChunk(
            text="Federer defeated Nadal",
            metadata={"tournament": "Wimbledon"},
            chunk_type="tactical"
        )
        
        # Embed
        embedded = embedder.embed_chunks([chunk])
        
        # Assertions
        assert len(embedded) == 1
        assert isinstance(embedded[0], EmbeddedChunk)
        assert embedded[0].text == chunk.text
        assert len(embedded[0].embedding) == 3
        assert embedded[0].metadata == chunk.metadata
    
    @patch('sentence_transformers.SentenceTransformer')
    def test_embed_multiple_chunks(self, mock_st):
        """Test embedding multiple chunks in batch"""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_model.encode.return_value = np.array([
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9]
        ])
        mock_st.return_value = mock_model
        
        embedder = Embedder(provider="local")
        
        chunks = [
            DocumentChunk(text=f"Match {i}", metadata={}, chunk_type="stat")
            for i in range(3)
        ]
        
        embedded = embedder.embed_chunks(chunks)
        
        assert len(embedded) == 3
        # Verify encode was called once with all texts
        mock_model.encode.assert_called_once()
    
    @patch('sentence_transformers.SentenceTransformer')
    def test_stats_tracking(self, mock_st):
        """Test embedding stats are tracked correctly"""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        # Return 2D array for batch processing (1 chunk = 1 row with 384 dims)
        mock_model.encode.return_value = np.array([[0.1] * 384])
        mock_st.return_value = mock_model
        
        embedder = Embedder(provider="local")
        chunk = DocumentChunk(
            text="A tennis match with some text",
            metadata={},
            chunk_type="stat"
        )
        
        embedder.embed_chunks([chunk])
        stats = embedder.get_stats()
        
        assert stats.total_chunks == 1
        assert stats.total_tokens > 0
        assert stats.embedding_dimension == 384


class TestEmbedderTokenCounting:
    """Tests for token counting and estimation"""
    
    @patch('sentence_transformers.SentenceTransformer')
    def test_estimate_tokens(self, mock_st):
        """Test token estimation"""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_st.return_value = mock_model
        
        embedder = Embedder(provider="local")
        
        # Simple heuristic: ~0.75 tokens per word
        text = "This is a test sentence with multiple words"
        estimated = embedder.estimate_tokens(text)
        
        assert estimated > 0
        assert estimated < len(text)  # Should be less than char count
    
    @patch('sentence_transformers.SentenceTransformer')
    def test_token_count_in_embedded_chunks(self, mock_st):
        """Test token counts are set in embedded chunks"""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        # Return 2D numpy array for batch processing
        mock_model.encode.return_value = np.array([[0.1] * 384])
        mock_st.return_value = mock_model
        
        embedder = Embedder(provider="local")
        chunk = DocumentChunk(
            text="Short text",
            metadata={},
            chunk_type="stat"
        )
        
        embedded = embedder.embed_chunks([chunk])
        
        assert embedded[0].token_count > 0


class TestEmbedderErrorHandling:
    """Tests for error handling"""
    
    @patch('sentence_transformers.SentenceTransformer')
    def test_empty_chunk_list(self, mock_st):
        """Test handling empty chunk list"""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_st.return_value = mock_model
        
        embedder = Embedder(provider="local")
        embedded = embedder.embed_chunks([])
        
        assert embedded == []
        # Stats should not have division by zero
        stats = embedder.get_stats()
        assert stats.total_chunks == 0
    
    @patch('sentence_transformers.SentenceTransformer')
    def test_model_encoding_error(self, mock_st):
        """Test handling model encoding errors"""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_model.encode.side_effect = Exception("Model error")
        mock_st.return_value = mock_model
        
        embedder = Embedder(provider="local")
        chunk = DocumentChunk(text="Test", metadata={}, chunk_type="stat")
        
        with pytest.raises(Exception, match="Model error"):
            embedder.embed_chunks([chunk])


class TestEmbedderCostCalculation:
    """Tests for cost calculation (local models are free)"""
    
    @patch('sentence_transformers.SentenceTransformer')
    def test_local_embeddings_free(self, mock_st):
        """Test local embeddings have zero cost"""
        mock_model = Mock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        # Return 2D numpy array for batch processing
        mock_model.encode.return_value = np.array([[0.1] * 384])
        mock_st.return_value = mock_model
        
        embedder = Embedder(provider="local")
        chunk = DocumentChunk(text="Test", metadata={}, chunk_type="stat")
        
        embedder.embed_chunks([chunk])
        stats = embedder.get_stats()
        
        assert stats.total_cost_usd == 0.0


class TestEmbedderIntegration:
    """Integration tests (skip in CI)"""
    
    @pytest.mark.skipif(
        True,  # Always skip unless explicitly enabled
        reason="Integration test requires model download"
    )
    def test_real_local_embedding(self):
        """Test real local embedding generation"""
        embedder = Embedder(provider="local", model_name="all-MiniLM-L6-v2")
        chunk = DocumentChunk(
            text="Roger Federer won the match",
            metadata={},
            chunk_type="tactical"
        )
        
        embedded = embedder.embed_chunks([chunk])
        
        assert len(embedded) == 1
        assert len(embedded[0].embedding) == 384
        assert embedded[0].token_count > 0
