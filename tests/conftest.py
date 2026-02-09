"""
Pytest configuration and shared fixtures.

This file is automatically loaded by pytest and provides:
- Shared fixtures available to all tests
- Pytest configuration
- Common test utilities

How it works:
- pytest automatically discovers this file
- Fixtures defined here are available in all test files
- No need to import fixtures - pytest handles it
"""

import pytest
from pathlib import Path
import sys

# Add project root to Python path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def project_root() -> Path:
    """
    Provides the project root directory path.
    
    Usage in tests:
        def test_something(project_root):
            data_dir = project_root / "data"
            assert data_dir.exists()
    """
    return PROJECT_ROOT


@pytest.fixture
def test_data_dir(tmp_path) -> Path:
    """
    Provides a temporary directory for test data.
    
    tmp_path is a pytest built-in fixture that creates
    a unique temporary directory for each test.
    
    Usage in tests:
        def test_file_creation(test_data_dir):
            test_file = test_data_dir / "test.csv"
            test_file.write_text("data")
            assert test_file.exists()
    """
    return tmp_path


@pytest.fixture
def sample_match_data() -> dict:
    """
    Provides sample tennis match data for testing.
    
    This is a valid match record that matches our schema.
    
    Usage in tests:
        def test_match_parsing(sample_match_data):
            match = SackmannMatch(**sample_match_data)
            assert match.winner_name == "Roger Federer"
    """
    return {
        "tourney_id": "2024-M001",
        "tourney_name": "Australian Open",
        "surface": "Hard",
        "draw_size": 128,
        "tourney_level": "G",
        "tourney_date": "20240114",
        "match_num": 1,
        "winner_id": 103819,
        "winner_name": "Roger Federer",
        "loser_id": 104925,
        "loser_name": "Rafael Nadal",
        "score": "6-4 6-4 6-0",
        "round": "F",
        "minutes": 120,
        "w_ace": 8,
        "w_df": 2,
        "w_svpt": 75,
        "w_1stIn": 50,
        "w_1stWon": 40,
        "w_2ndWon": 15,
        "w_SvGms": 12,
        "w_bpSaved": 5,
        "w_bpFaced": 6,
        "l_ace": 5,
        "l_df": 3,
        "l_svpt": 70,
        "l_1stIn": 45,
        "l_1stWon": 30,
        "l_2ndWon": 10,
        "l_SvGms": 12,
        "l_bpSaved": 3,
        "l_bpFaced": 8,
    }
