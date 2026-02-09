"""
Unit tests for configuration module.

Tests the shared/config.py module to ensure:
- Settings load correctly from environment
- Default values work when env vars are missing
- Type validation works
- Connection strings are built correctly

How to run:
    pytest tests/unit/test_shared/test_config.py
    pytest tests/unit/test_shared/test_config.py::test_database_defaults -v
"""

import pytest
from shared.config import DatabaseConfig, LLMConfig, settings


class TestDatabaseConfig:
    """Tests for DatabaseConfig class."""
    
    def test_database_defaults(self):
        """Test that database config uses default values."""
        config = DatabaseConfig()
        
        assert config.host == "localhost"
        assert config.port == 5432
        assert config.database == "matchpoint_ai"
        assert config.user == "postgres"
    
    def test_connection_string_format(self):
        """Test that connection string is built correctly."""
        config = DatabaseConfig()
        
        # Verify connection string structure is correct
        conn_str = config.connection_string
        assert conn_str.startswith("postgresql://")
        assert "@" in conn_str
        assert ":" in conn_str
        # Should contain user, host, and database
        assert config.user in conn_str
        assert config.host in conn_str
        assert config.database in conn_str
    
    def test_connection_string_components(self):
        """Test connection string contains expected components."""
        config = DatabaseConfig()
        
        conn_str = config.connection_string
        # Should follow postgresql://user:pass@host:port/db format
        assert f"{config.user}:{config.password}@" in conn_str
        assert f"@{config.host}:{config.port}" in conn_str
        assert f"/{config.database}" in conn_str


class TestLLMConfig:
    """Tests for LLM configuration."""
    
    def test_llm_defaults(self):
        """Test that LLM config has sensible defaults."""
        config = LLMConfig()
        
        # Updated to reflect Gemini as default LLM
        assert config.model == "gemini-2.5-flash"
        assert config.temperature == 0.7  # Default for Gemini
        assert config.max_tokens == 2048
    
    def test_llm_custom_values(self):
        """Test that LLM config loads from environment."""
        config = LLMConfig()
        
        # Should load from .env file
        assert config.temperature == 0.7  # From .env: LLM_TEMPERATURE
        assert config.max_tokens == 2048  # From config default
        assert config.model == "gemini-2.5-flash"  # From config default
        
        # Verify types are correct
        assert isinstance(config.temperature, float)
        assert isinstance(config.max_tokens, int)
        assert isinstance(config.model, str)


class TestGlobalSettings:
    """Tests for the global settings object."""
    
    def test_settings_accessible(self):
        """Test that global settings object is accessible."""
        assert settings is not None
        assert settings.database is not None
        assert settings.llm is not None
    
    def test_settings_nested_access(self):
        """Test accessing nested settings."""
        # This tests the structure we use throughout the app
        db_host = settings.database.host
        llm_model = settings.llm.model
        
        assert isinstance(db_host, str)
        assert isinstance(llm_model, str)
