"""
Unit tests for Sackmann data loader.

Tests the services/ingestion/sources/sackmann_loader.py module:
- Schema validation (SackmannMatch model)
- Loader initialization
- Data parsing logic

How to run:
    pytest tests/unit/test_ingestion/test_sackmann_loader.py
    pytest tests/unit/test_ingestion/test_sackmann_loader.py -v --tb=short
"""

import pytest
from services.ingestion.sources.sackmann_loader import SackmannMatch, SackmannLoader


class TestSackmannMatchSchema:
    """Tests for the SackmannMatch Pydantic model."""
    
    def test_valid_match_data(self, sample_match_data):
        """Test that valid match data is accepted."""
        match = SackmannMatch(**sample_match_data)
        
        assert match.tourney_name == "Australian Open"
        assert match.winner_name == "Roger Federer"
        assert match.loser_name == "Rafael Nadal"
    
    def test_date_as_integer(self, sample_match_data):
        """Test that tourney_date accepts integer format."""
        sample_match_data["tourney_date"] = 20240114  # Integer format
        match = SackmannMatch(**sample_match_data)
        
        assert match.tourney_date == 20240114
    
    def test_date_as_string(self, sample_match_data):
        """Test that tourney_date accepts string format."""
        sample_match_data["tourney_date"] = "20240114"  # String format
        match = SackmannMatch(**sample_match_data)
        
        assert match.tourney_date == "20240114"
    
    def test_nullable_fields(self, sample_match_data):
        """Test that optional fields can be None."""
        sample_match_data["surface"] = None
        sample_match_data["minutes"] = None
        
        match = SackmannMatch(**sample_match_data)
        
        assert match.surface is None
        assert match.minutes is None
    
    def test_missing_required_field(self, sample_match_data):
        """Test that missing required fields raise validation error."""
        del sample_match_data["tourney_id"]
        
        with pytest.raises(Exception):  # Pydantic ValidationError
            SackmannMatch(**sample_match_data)


class TestSackmannLoader:
    """Tests for the SackmannLoader class."""
    
    def test_loader_initialization_atp(self, test_data_dir):
        """Test loader initializes correctly for ATP."""
        loader = SackmannLoader(cache_dir=str(test_data_dir))
        
        assert loader.cache_dir == test_data_dir
        assert loader.atp_dir == test_data_dir / "atp"
        assert loader.wta_dir == test_data_dir / "wta"
    
    def test_loader_urls(self):
        """Test that GitHub URLs are correctly defined."""
        assert "github.com/JeffSackmann/tennis_atp" in SackmannLoader.ATP_REPO
        assert "github.com/JeffSackmann/tennis_wta" in SackmannLoader.WTA_REPO
    
    def test_cache_directory_creation(self, test_data_dir):
        """Test that cache directories are created."""
        loader = SackmannLoader(cache_dir=str(test_data_dir))
        
        # Cache dir should exist after initialization
        assert loader.cache_dir.exists()
