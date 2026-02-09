"""Loader for Wikipedia player profiles.

Uses Wikipedia REST API to fetch player summaries and biographical data.
"""

from typing import Dict, Any
from pydantic import BaseModel
import httpx

from shared.logging import get_logger
from shared.utils import normalize_player_name

logger = get_logger(__name__)


class WikipediaProfile(BaseModel):
    """Schema for Wikipedia player profile."""
    
    player_name: str
    title: str
    extract: str  # Plain text summary
    thumbnail_url: str | None = None
    page_url: str


class WikipediaLoader:
    """Load player profiles from Wikipedia REST API."""
    
    BASE_URL = "https://en.wikipedia.org/api/rest_v1/page/summary"
    
    def __init__(self, timeout: int = 10):
        """Initialize Wikipedia loader.
        
        Args:
            timeout: HTTP request timeout in seconds
        """
        self.timeout = timeout
    
    async def fetch_profile(self, player_name: str) -> WikipediaProfile | None:
        """Fetch player profile from Wikipedia.
        
        Args:
            player_name: Player name (will be normalized)
            
        Returns:
            Player profile or None if not found
        """
        normalized_name = normalize_player_name(player_name)
        # Wikipedia article titles use underscores
        article_title = normalized_name.replace(" ", "_")
        
        url = f"{self.BASE_URL}/{article_title}"
        
        logger.info("Fetching Wikipedia profile", player=player_name, url=url)
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.get(url)
                response.raise_for_status()
                
                data = response.json()
                
                profile = WikipediaProfile(
                    player_name=player_name,
                    title=data.get("title", ""),
                    extract=data.get("extract", ""),
                    thumbnail_url=data.get("thumbnail", {}).get("source"),
                    page_url=data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                )
                
                logger.info("Successfully fetched profile", player=player_name)
                return profile
                
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 404:
                    logger.warning("Wikipedia page not found", player=player_name)
                else:
                    logger.error("HTTP error fetching profile", player=player_name, error=str(e))
                return None
            
            except Exception as e:
                logger.error("Failed to fetch profile", player=player_name, error=str(e))
                return None
