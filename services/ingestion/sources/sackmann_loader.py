"""Loader for Jeff Sackmann tennis datasets.

Fetches and loads ATP/WTA match and player data from GitHub.
"""

from pathlib import Path
from typing import Iterator, Dict, Any
import subprocess

import pandas as pd
from pydantic import BaseModel

from shared.logging import get_logger
from shared.config import settings

logger = get_logger(__name__)


class SackmannMatch(BaseModel):
    """Schema for Sackmann match data."""
    
    tourney_id: str
    tourney_name: str
    surface: str | None
    draw_size: int | None
    tourney_level: str | None
    tourney_date: str | int  # Accept both formats (CSV has integers)
    match_num: int
    winner_id: int
    winner_name: str
    loser_id: int
    loser_name: str
    score: str
    round: str
    minutes: int | None
    w_ace: int | None
    w_df: int | None
    w_svpt: int | None
    w_1stIn: int | None
    w_1stWon: int | None
    w_2ndWon: int | None
    w_SvGms: int | None
    w_bpSaved: int | None
    w_bpFaced: int | None
    l_ace: int | None
    l_df: int | None
    l_svpt: int | None
    l_1stIn: int | None
    l_1stWon: int | None
    l_2ndWon: int | None
    l_SvGms: int | None
    l_bpSaved: int | None
    l_bpFaced: int | None


class SackmannLoader:
    """Load tennis data from Jeff Sackmann repositories."""
    
    ATP_REPO = "https://github.com/JeffSackmann/tennis_atp.git"
    WTA_REPO = "https://github.com/JeffSackmann/tennis_wta.git"
    
    def __init__(self, cache_dir: str | None = None):
        """Initialize loader with cache directory.
        
        Args:
            cache_dir: Directory to clone repositories into
        """
        self.cache_dir = Path(cache_dir or settings.data_sources.sackmann_repo_path)
        self.atp_dir = self.cache_dir / "atp"
        self.wta_dir = self.cache_dir / "wta"
    
    def clone_repositories(self) -> None:
        """Clone ATP and WTA repositories if not already present."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        if not self.atp_dir.exists():
            logger.info("Cloning ATP repository", repo=self.ATP_REPO)
            subprocess.run(
                ["git", "clone", self.ATP_REPO, str(self.atp_dir)],
                check=True,
                capture_output=True,
            )
        else:
            logger.info("ATP repository already cloned", path=str(self.atp_dir))
        
        if not self.wta_dir.exists():
            logger.info("Cloning WTA repository", repo=self.WTA_REPO)
            subprocess.run(
                ["git", "clone", self.WTA_REPO, str(self.wta_dir)],
                check=True,
                capture_output=True,
            )
        else:
            logger.info("WTA repository already cloned", path=str(self.wta_dir))
    
    def load_matches(
        self,
        tour: str = "atp",
        year_start: int = 2020,
        year_end: int | None = None,
    ) -> Iterator[SackmannMatch]:
        """Load match data for specified years.
        
        Args:
            tour: Tour to load (atp or wta)
            year_start: Starting year (inclusive)
            year_end: Ending year (inclusive), defaults to current year
            
        Yields:
            Validated match records
        """
        if year_end is None:
            year_end = 2026  # Current year
        
        tour_dir = self.atp_dir if tour == "atp" else self.wta_dir
        
        for year in range(year_start, year_end + 1):
            match_file = tour_dir / f"{tour}_matches_{year}.csv"
            
            if not match_file.exists():
                logger.warning("Match file not found", file=str(match_file))
                continue
            
            logger.info("Loading matches", tour=tour, year=year, file=str(match_file))
            
            df = pd.read_csv(match_file)
            
            for _, row in df.iterrows():
                try:
                    yield SackmannMatch(**row.to_dict())
                except Exception as e:
                    logger.error("Failed to parse match", error=str(e), row=row.to_dict())
                    continue
    
    def get_player_metadata(self, tour: str = "atp") -> pd.DataFrame:
        """Load player metadata.
        
        Args:
            tour: Tour to load (atp or wta)
            
        Returns:
            DataFrame with player metadata
        """
        tour_dir = self.atp_dir if tour == "atp" else self.wta_dir
        players_file = tour_dir / f"{tour}_players.csv"
        
        if not players_file.exists():
            raise FileNotFoundError(f"Players file not found: {players_file}")
        
        logger.info("Loading player metadata", tour=tour, file=str(players_file))
        return pd.read_csv(players_file)
