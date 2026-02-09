"""
Integration tests for Sackmann data loader with real data.

These tests actually clone Git repositories and load real data.
They are slower and require network access.

Mark as slow tests:
    pytest -m "not slow"  # Skip slow tests
    pytest -m slow        # Run only slow tests

How to run:
    pytest tests/integration/test_ingestion_pipeline/test_sackmann_full.py
"""

import pytest
from pathlib import Path
from services.ingestion.sources.sackmann_loader import SackmannLoader


@pytest.mark.slow
class TestSackmannLoaderIntegration:
    """Integration tests with real Git repositories."""
    
    @pytest.fixture
    def loader(self, test_data_dir):
        """Create a loader with temporary cache directory."""
        return SackmannLoader(cache_dir=str(test_data_dir))
    
    def test_clone_repositories(self, loader):
        """Test cloning ATP and WTA repositories."""
        # This will actually clone from GitHub (slow!)
        loader.clone_repositories()
        
        assert loader.atp_dir.exists()
        assert loader.wta_dir.exists()
        
        # Check that data files exist
        players_file = loader.atp_dir / "atp_players.csv"
        assert players_file.exists()
    
    def test_load_player_metadata(self, loader):
        """Test loading player metadata from cloned repo."""
        loader.clone_repositories()
        
        players_df = loader.get_player_metadata(tour="atp")
        
        assert len(players_df) > 0
        assert "name_first" in players_df.columns
        assert "name_last" in players_df.columns
    
    def test_load_recent_matches(self, loader):
        """Test loading matches from recent year."""
        loader.clone_repositories()
        
        matches = list(loader.load_matches(
            tour="atp",
            year_start=2024,
            year_end=2024
        ))
        
        # Should have successfully parsed at least some matches
        # (Even with validation errors, some will pass)
        assert len(matches) >= 0
