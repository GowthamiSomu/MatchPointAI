"""
Unit tests for Data Normalizer

Tests transformation of match records into embedding-ready chunks.
Validates statistical, tactical, and contextual chunk generation.

Run:
    pytest tests/services/ingestion/test_normalizer.py -v
    pytest tests/services/ingestion/test_normalizer.py::TestMatchNormalizer -v
"""

import pytest
from services.ingestion.normalizer import MatchNormalizer, DocumentChunk
from services.ingestion.parsers.csv_parser import MatchRecord


class TestDocumentChunk:
    """Tests for DocumentChunk model"""
    
    def test_document_chunk_creation(self):
        """Test DocumentChunk can be created with required fields"""
        chunk = DocumentChunk(
            text="Test match description",
            metadata={"tournament": "Wimbledon"},
            chunk_type="tactical"
        )
        
        assert chunk.text == "Test match description"
        assert chunk.metadata["tournament"] == "Wimbledon"
        assert chunk.chunk_type == "tactical"
    
    def test_document_chunk_with_source_id(self):
        """Test chunk can include source match ID"""
        chunk = DocumentChunk(
            text="Match text",
            metadata={},
            chunk_type="statistical",
            source_match_id="2024_AO_F_001"
        )
        
        assert chunk.source_match_id == "2024_AO_F_001"
    
    def test_document_chunk_token_estimation(self):
        """Test token estimation field"""
        chunk = DocumentChunk(
            text="Short text",
            metadata={},
            chunk_type="stat",
            estimated_tokens=3
        )
        
        assert chunk.estimated_tokens == 3


@pytest.fixture
def sample_match():
    """Sample match record for testing"""
    return MatchRecord(
        tourney_id="2024-520",
        tourney_name="Australian Open",
        surface="Hard",
        tourney_date="20240128",
        match_num=301,
        winner_id=123,
        winner_name="Novak Djokovic",
        loser_id=456,
        loser_name="Rafael Nadal",
        score="6-4 6-3 6-2",
        winner_rank=1,
        loser_rank=2,
        winner_seed=1,
        loser_seed=2,
        round="F",
        minutes=180,
        w_ace=15,
        w_df=3,
        w_svpt=120,
        w_1stIn=85,
        w_1stWon=70,
        w_2ndWon=25,
        w_SvGms=15,
        w_bpSaved=8,
        w_bpFaced=10,
        l_ace=8,
        l_df=5,
        l_svpt=110,
        l_1stIn=70,
        l_1stWon=50,
        l_2ndWon=15,
        l_SvGms=15,
        l_bpSaved=3,
        l_bpFaced=12
    )


class TestMatchNormalizer:
    """Tests for MatchNormalizer"""
    
    def test_normalizer_initialization(self):
        """Test normalizer can be instantiated"""
        normalizer = MatchNormalizer()
        
        assert normalizer.stats["matches_processed"] == 0
        assert normalizer.stats["chunks_created"] == 0
    
    def test_normalize_single_match(self, sample_match):
        """Test normalizing a single match creates multiple chunks"""
        normalizer = MatchNormalizer()
        chunks = normalizer.normalize_match(sample_match)
        
        # Should create 3 chunks: statistical, tactical, contextual
        assert len(chunks) == 3
        assert all(isinstance(c, DocumentChunk) for c in chunks)
    
    def test_chunk_types_generated(self, sample_match):
        """Test all three chunk types are generated"""
        normalizer = MatchNormalizer()
        chunks = normalizer.normalize_match(sample_match)
        
        chunk_types = {c.chunk_type for c in chunks}
        assert "statistical" in chunk_types
        assert "tactical" in chunk_types
        assert "contextual" in chunk_types
    
    def test_statistical_chunk_content(self, sample_match):
        """Test statistical chunk contains match statistics"""
        normalizer = MatchNormalizer()
        chunks = normalizer.normalize_match(sample_match)
        
        stat_chunk = next(c for c in chunks if c.chunk_type == "statistical")
        
        # Should contain player names and stats
        assert "Novak Djokovic" in stat_chunk.text
        assert "Rafael Nadal" in stat_chunk.text
        assert "15 aces" in stat_chunk.text.lower() or "15" in stat_chunk.text
        # Match duration appears as "3h 0m" format
        assert "3h" in stat_chunk.text or "180" in stat_chunk.text
    
    def test_tactical_chunk_content(self, sample_match):
        """Test tactical chunk describes match narrative"""
        normalizer = MatchNormalizer()
        chunks = normalizer.normalize_match(sample_match)
        
        tactical_chunk = next(c for c in chunks if c.chunk_type == "tactical")
        
        # Should describe the match outcome
        assert "Novak Djokovic" in tactical_chunk.text
        assert "Rafael Nadal" in tactical_chunk.text
        assert "6-4 6-3 6-2" in tactical_chunk.text or "straight sets" in tactical_chunk.text.lower()
    
    def test_contextual_chunk_content(self, sample_match):
        """Test contextual chunk includes tournament info"""
        normalizer = MatchNormalizer()
        chunks = normalizer.normalize_match(sample_match)
        
        context_chunk = next(c for c in chunks if c.chunk_type == "contextual")
        
        # Should include tournament and surface
        assert "Australian Open" in context_chunk.text
        assert "hard" in context_chunk.text.lower()  # "hard surface" in actual text
        assert "F" in context_chunk.text or "final" in context_chunk.text.lower()
    
    def test_metadata_fields(self, sample_match):
        """Test all chunks have complete metadata"""
        normalizer = MatchNormalizer()
        chunks = normalizer.normalize_match(sample_match)
        
        for chunk in chunks:
            metadata = chunk.metadata
            
            # Common metadata fields
            assert "tournament_name" in metadata
            assert "surface" in metadata
            assert "winner" in metadata
            assert "loser" in metadata
            assert "round" in metadata
            
            assert metadata["tournament_name"] == "Australian Open"
            assert metadata["surface"] == "Hard"
            assert metadata["winner"] == "Novak Djokovic"
            assert metadata["loser"] == "Rafael Nadal"
    
    def test_source_match_id_set(self, sample_match):
        """Test source_match_id is set for traceability"""
        normalizer = MatchNormalizer()
        chunks = normalizer.normalize_match(sample_match)
        
        for chunk in chunks:
            assert chunk.source_match_id is not None
            assert "2024-520" in chunk.source_match_id or "Australian Open" in chunk.source_match_id
    
    def test_stats_tracking(self, sample_match):
        """Test normalizer tracks processing stats"""
        normalizer = MatchNormalizer()
        
        normalizer.normalize_match(sample_match)
        normalizer.normalize_match(sample_match)
        
        assert normalizer.stats["matches_processed"] == 2
        assert normalizer.stats["chunks_created"] == 6  # 3 chunks per match


class TestNormalizerEdgeCases:
    """Tests for edge cases and error handling"""
    
    def test_match_with_missing_optional_fields(self):
        """Test normalizer handles missing optional fields"""
        match = MatchRecord(
            tourney_id="2024-001",
            tourney_name="Test Tournament",
            surface="Clay",
            tourney_date="20240101",
            match_num=1,
            winner_id=111,
            winner_name="Player A",
            loser_id=222,
            loser_name="Player B",
            score="6-3 6-4",
            round="R32"
        )
        
        normalizer = MatchNormalizer()
        chunks = normalizer.normalize_match(match)
        
        # Should still create chunks (might be fewer without stats)
        assert len(chunks) > 0
        assert all(isinstance(c, DocumentChunk) for c in chunks)
    
    def test_match_with_retirement_score(self):
        """Test handling match that ended in retirement"""
        match = MatchRecord(
            tourney_id="2024-002",
            tourney_name="Test",
            surface="Hard",
            tourney_date="20240201",
            match_num=2,
            winner_id=333,
            winner_name="Winner",
            loser_id=444,
            loser_name="Loser",
            score="6-3 4-2 RET",
            round="R16",
            winner_rank=10,
            loser_rank=20
        )
        
        normalizer = MatchNormalizer()
        chunks = normalizer.normalize_match(match)
        
        # Check RET is mentioned in tactical chunk
        tactical_chunk = next(c for c in chunks if c.chunk_type == "tactical")
        assert "RET" in tactical_chunk.text or "retired" in tactical_chunk.text.lower()
    
    def test_grand_slam_round_labels(self):
        """Test Grand Slam round labels are descriptive"""
        rounds_map = {
            "F": "Final",
            "SF": "Semifinal",
            "QF": "Quarterfinal",
            "R16": "Round of 16",
            "R32": "Round of 32"
        }
        
        normalizer = MatchNormalizer()
        
        for round_code, expected_label in rounds_map.items():
            match = MatchRecord(
                tourney_id="2024-520",
                tourney_name="Wimbledon",
                surface="Grass",
                tourney_date="20240701",
                match_num=1,
                winner_id=555,
                winner_name="A",
                loser_id=666,
                loser_name="B",
                score="6-4 6-4",
                round=round_code,
                winner_rank=1,
                loser_rank=2
            )
            
            chunks = normalizer.normalize_match(match)
            context_chunk = next(c for c in chunks if c.chunk_type == "contextual")
            
            # Should use descriptive label or have round in metadata
            assert expected_label in context_chunk.text or round_code in str(context_chunk.metadata.get("round", ""))


class TestNormalizerTokenEstimation:
    """Tests for token estimation"""
    
    def test_chunks_have_reasonable_length(self, sample_match):
        """Test generated chunks are reasonable length for embeddings"""
        normalizer = MatchNormalizer()
        chunks = normalizer.normalize_match(sample_match)
        
        for chunk in chunks:
            # Chunks should be 50-1000 tokens (roughly)
            # Using heuristic: 4 chars per token
            estimated_tokens = len(chunk.text) // 4
            
            assert estimated_tokens > 10, f"Chunk too short: {len(chunk.text)} chars"
            assert estimated_tokens < 2000, f"Chunk too long: {len(chunk.text)} chars"
    
    def test_no_empty_chunks(self, sample_match):
        """Test no chunks are empty"""
        normalizer = MatchNormalizer()
        chunks = normalizer.normalize_match(sample_match)
        
        for chunk in chunks:
            assert len(chunk.text.strip()) > 0, "Empty chunk detected"


class TestNormalizerMetadataFiltering:
    """Tests for metadata used in vector search filtering"""
    
    def test_surface_metadata(self):
        """Test surface type is in metadata for filtering"""
        surfaces = ["Hard", "Clay", "Grass", "Carpet"]
        normalizer = MatchNormalizer()
        
        for surface in surfaces:
            match = MatchRecord(
                tourney_id="2024-001",
                tourney_name="Test",
                surface=surface,
                tourney_date="20240101",
                match_num=1,
                winner_id=123,
                winner_name="A",
                loser_id=456,
                loser_name="B",
                score="6-4 6-4",
                round="F",
                winner_rank=1,
                loser_rank=2
            )
            
            chunks = normalizer.normalize_match(match)
            
            for chunk in chunks:
                assert chunk.metadata["surface"] == surface
    
    def test_tournament_tier_metadata(self):
        """Test tournament tier/category in metadata"""
        grand_slams = ["Australian Open", "Roland Garros", "Wimbledon", "US Open"]
        normalizer = MatchNormalizer()
        
        for tournament in grand_slams:
            match = MatchRecord(
                tourney_id="2024-520",
                tourney_name=tournament,
                surface="Hard",
                tourney_date="20240101",
                match_num=1,
                winner_id=123,
                winner_name="A",
                loser_id=456,
                loser_name="B",
                score="6-4 6-4",
                round="F",
                winner_rank=1,
                loser_rank=2
            )
            
            chunks = normalizer.normalize_match(match)
            
            for chunk in chunks:
                assert chunk.metadata["tournament_name"] == tournament
