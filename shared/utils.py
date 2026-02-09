"""Utility functions shared across services."""

from typing import Any, List
import hashlib
import json


def generate_content_hash(content: str) -> str:
    """Generate deterministic hash for content deduplication.
    
    Args:
        content: Text content to hash
        
    Returns:
        SHA-256 hash of content
    """
    return hashlib.sha256(content.encode()).hexdigest()


def chunk_list(items: List[Any], chunk_size: int) -> List[List[Any]]:
    """Split list into chunks for batch processing.
    
    Args:
        items: List to chunk
        chunk_size: Size of each chunk
        
    Returns:
        List of chunks
    """
    return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]


def normalize_player_name(name: str) -> str:
    """Normalize player names for consistent matching.
    
    Args:
        name: Raw player name
        
    Returns:
        Normalized name (lowercase, stripped, no extra spaces)
    """
    return " ".join(name.strip().lower().split())


def safe_json_loads(text: str, default: Any = None) -> Any:
    """Safely load JSON with fallback.
    
    Args:
        text: JSON string
        default: Default value if parsing fails
        
    Returns:
        Parsed JSON or default value
    """
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default
