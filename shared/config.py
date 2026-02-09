"""Configuration management for MatchPoint AI.

All configuration is loaded from environment variables with validation.
No hardcoded credentials or URLs.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class DatabaseConfig(BaseSettings):
    """PostgreSQL + pgvector configuration."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore"
    )
    
    host: str = Field(default="localhost", alias="POSTGRES_HOST")
    port: int = Field(default=5432, alias="POSTGRES_PORT")
    database: str = Field(default="matchpoint_ai", alias="POSTGRES_DB")
    user: str = Field(default="postgres", alias="POSTGRES_USER")
    password: str = Field(alias="POSTGRES_PASSWORD")
    
    @property
    def connection_string(self) -> str:
        """PostgreSQL connection string."""
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"


class EmbeddingConfig(BaseSettings):
    """Embedding model configuration."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore"
    )
    
    provider: str = Field(default="local", alias="EMBEDDING_PROVIDER")  # "openai" or "local"
    model: str = Field(default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")
    dimension: int = Field(default=384, alias="EMBEDDING_DIMENSION")
    batch_size: int = Field(default=100, alias="EMBEDDING_BATCH_SIZE")


class LLMConfig(BaseSettings):
    """LLM configuration for agents."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore"
    )
    
    model: str = Field(default="gemini-2.5-flash", alias="LLM_MODEL")
    temperature: float = Field(default=0.7, alias="LLM_TEMPERATURE")
    max_tokens: int = Field(default=2048, alias="MAX_TOKENS")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    enable_caching: bool = Field(default=True, alias="ENABLE_PROMPT_CACHING")


class APIConfig(BaseSettings):
    """FastAPI server configuration."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore"
    )
    
    host: str = Field(default="0.0.0.0", alias="API_HOST")
    port: int = Field(default=8000, alias="API_PORT")
    reload: bool = Field(default=True, alias="API_RELOAD")


class RedisConfig(BaseSettings):
    """Redis cache configuration."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore"
    )
    
    host: str = Field(default="localhost", alias="REDIS_HOST")
    port: int = Field(default=6379, alias="REDIS_PORT")
    db: int = Field(default=0, alias="REDIS_DB")
    enabled: bool = Field(default=False, alias="REDIS_ENABLED")
    ttl_seconds: int = Field(default=3600, alias="REDIS_TTL")


class DataSourceConfig(BaseSettings):
    """Data source paths and configuration."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore"
    )
    
    sackmann_repo_path: str = Field(default="./data/tennis_datasets", alias="SACKMANN_REPO_PATH")
    cache_dir: str = Field(default="./data/cache", alias="CACHE_DIR")


class Settings(BaseSettings):
    """Global application settings."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore"
    )
    
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    data_sources: DataSourceConfig = Field(default_factory=DataSourceConfig)


# Singleton settings instance
_settings_instance = None


def get_config() -> Settings:
    """
    Get the singleton Settings instance.
    
    Returns:
        Settings: Global configuration object
    """
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = Settings()
    return _settings_instance


# For backward compatibility
settings = get_config()
