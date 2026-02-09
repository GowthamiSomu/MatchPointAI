"""Web scraper for match reports and tournament articles.

Fetches match commentary, tactical analysis, and press reports from official sources.
"""

from typing import List
from pydantic import BaseModel
import httpx
from bs4 import BeautifulSoup

from shared.logging import get_logger

logger = get_logger(__name__)


class MatchReport(BaseModel):
    """Schema for scraped match report."""
    
    url: str
    title: str
    content: str
    publish_date: str | None = None
    source: str  # "ATP", "WTA", "Roland Garros", etc.


class WebScraper:
    """Scrape match reports from official tennis sources."""
    
    def __init__(self, timeout: int = 15):
        """Initialize web scraper.
        
        Args:
            timeout: HTTP request timeout in seconds
        """
        self.timeout = timeout
        self.headers = {
            "User-Agent": "MatchPointAI/1.0 (Research/Analytics; +https://github.com/matchpoint-ai)"
        }
    
    async def fetch_page(self, url: str) -> str | None:
        """Fetch HTML content from URL.
        
        Args:
            url: Page URL to fetch
            
        Returns:
            HTML content or None on failure
        """
        logger.info("Fetching page", url=url)
        
        async with httpx.AsyncClient(timeout=self.timeout, headers=self.headers) as client:
            try:
                response = await client.get(url)
                response.raise_for_status()
                return response.text
            
            except Exception as e:
                logger.error("Failed to fetch page", url=url, error=str(e))
                return None
    
    def parse_article(self, html: str, url: str, source: str) -> MatchReport | None:
        """Parse article HTML into structured report.
        
        Args:
            html: HTML content
            url: Source URL
            source: Source identifier (ATP, WTA, etc.)
            
        Returns:
            Parsed match report or None
        """
        try:
            soup = BeautifulSoup(html, "lxml")
            
            # Extract title
            title_tag = soup.find("h1")
            title = title_tag.get_text(strip=True) if title_tag else "Unknown Title"
            
            # Extract main content (site-specific logic would go here)
            # For now, extract all paragraphs
            paragraphs = soup.find_all("p")
            content = "\n\n".join(p.get_text(strip=True) for p in paragraphs)
            
            # Try to extract publish date (would need site-specific selectors)
            date_tag = soup.find("time")
            publish_date = date_tag.get("datetime") if date_tag else None
            
            return MatchReport(
                url=url,
                title=title,
                content=content,
                publish_date=publish_date,
                source=source,
            )
        
        except Exception as e:
            logger.error("Failed to parse article", url=url, error=str(e))
            return None
