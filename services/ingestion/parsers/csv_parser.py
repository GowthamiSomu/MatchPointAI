"""
CSV Parser for Tennis Match Data

This module parses raw CSV data from Sackmann datasets into validated,
typed Python objects.

Architecture Role:
- Takes raw pandas DataFrames
- Validates and cleans data
- Returns typed Pydantic models
- Handles missing/invalid data gracefully

Technologies Used:
- pandas: CSV reading and data manipulation
- pydantic: Data validation and type safety
- typing: Type hints for clarity

How to Debug:
1. Check if CSV file exists and is readable
2. Examine pandas DataFrame structure (df.head(), df.dtypes)
3. Look for validation errors in logs
4. Check which rows are being skipped vs parsed

Integration:
- Input: pandas DataFrame from sackmann_loader
- Output: List of validated MatchRecord objects
- Next step: normalizer.py will transform these for embeddings
"""

from typing import Iterator, Optional
from pathlib import Path
import pandas as pd
from pydantic import BaseModel, Field, validator
import math

from shared.logging import get_logger

logger = get_logger(__name__)


class MatchRecord(BaseModel):
    """
    Validated match record with clean data.
    
    This model represents a single tennis match with all available
    statistics. Unlike the raw SackmannMatch, this handles missing
    data more gracefully.
    
    Key differences from SackmannMatch:
    - All statistics are Optional (can be None)
    - Date is always converted to string
    - NaN values are converted to None
    - Validation is more lenient
    """
    
    # Tournament information
    tourney_id: str
    tourney_name: str
    tourney_date: str  # Normalized to string YYYYMMDD
    surface: Optional[str] = None
    draw_size: Optional[int] = None
    tourney_level: Optional[str] = None
    
    # Match metadata
    match_num: int
    round: str
    score: str
    best_of: int = 3
    minutes: Optional[int] = None
    
    # Winner information
    winner_id: int
    winner_name: str
    winner_hand: Optional[str] = None
    winner_ht: Optional[int] = None
    winner_ioc: Optional[str] = None
    winner_age: Optional[float] = None
    winner_rank: Optional[int] = None
    winner_rank_points: Optional[float] = None
    winner_seed: Optional[int] = None
    
    # Loser information
    loser_id: int
    loser_name: str
    loser_hand: Optional[str] = None
    loser_ht: Optional[int] = None
    loser_ioc: Optional[str] = None
    loser_age: Optional[float] = None
    loser_rank: Optional[int] = None
    loser_rank_points: Optional[float] = None
    loser_seed: Optional[int] = None
    
    # Winner statistics (all optional - may not exist for walkovers)
    w_ace: Optional[int] = None
    w_df: Optional[int] = None
    w_svpt: Optional[int] = None
    w_1stIn: Optional[int] = None
    w_1stWon: Optional[int] = None
    w_2ndWon: Optional[int] = None
    w_SvGms: Optional[int] = None
    w_bpSaved: Optional[int] = None
    w_bpFaced: Optional[int] = None
    
    # Loser statistics (all optional)
    l_ace: Optional[int] = None
    l_df: Optional[int] = None
    l_svpt: Optional[int] = None
    l_1stIn: Optional[int] = None
    l_1stWon: Optional[int] = None
    l_2ndWon: Optional[int] = None
    l_SvGms: Optional[int] = None
    l_bpSaved: Optional[int] = None
    l_bpFaced: Optional[int] = None
    
    @validator('tourney_date', pre=True)
    def normalize_date(cls, v):
        """
        Convert any date format to string YYYYMMDD.
        
        Handles:
        - Integers: 20240114 → "20240114"
        - Strings: "20240114" → "20240114"
        - Floats: 20240114.0 → "20240114"
        """
        if v is None:
            raise ValueError("tourney_date cannot be None")
        
        # Convert to string, remove decimal point if present
        date_str = str(v).replace('.0', '')
        return date_str
    
    @validator('*', pre=True)
    def convert_nan_to_none(cls, v):
        """
        Convert NaN values to None for all fields.
        
        pandas reads missing values as NaN (float).
        Pydantic expects None for optional fields.
        This validator runs before type checking.
        """
        # Check if value is NaN (works for float NaN)
        if isinstance(v, float) and math.isnan(v):
            return None
        return v
    
    class Config:
        """Pydantic configuration."""
        # Allow extra fields in input (ignore unknown columns)
        extra = "ignore"
        # Use enum values instead of names
        use_enum_values = True


class CSVParser:
    """
    Parses tennis match CSV files into validated records.
    
    This parser handles the messy real-world data from Sackmann datasets,
    cleaning and validating each record.
    
    Example usage:
        parser = CSVParser()
        
        # From file
        for match in parser.parse_matches_file("atp_matches_2024.csv"):
            print(f"{match.winner_name} def. {match.loser_name}")
        
        # From DataFrame
        df = pd.read_csv("atp_matches_2024.csv")
        matches = list(parser.parse_matches_dataframe(df))
    """
    
    def __init__(self):
        """Initialize the parser."""
        self.stats = {
            "total_rows": 0,
            "parsed_successfully": 0,
            "parse_errors": 0,
        }
    
    def parse_matches_file(self, file_path: Path | str) -> Iterator[MatchRecord]:
        """
        Parse matches from a CSV file.
        
        Args:
            file_path: Path to CSV file
            
        Yields:
            MatchRecord objects for each valid match
            
        Example:
            parser = CSVParser()
            for match in parser.parse_matches_file("atp_matches_2024.csv"):
                print(match.tourney_name)
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {file_path}")
        
        logger.info("Parsing CSV file", file=str(file_path))
        
        # Read CSV with pandas
        df = pd.read_csv(file_path)
        
        # Parse DataFrame
        yield from self.parse_matches_dataframe(df)
        
        # Log statistics
        logger.info(
            "Parsing complete",
            total_rows=self.stats["total_rows"],
            parsed=self.stats["parsed_successfully"],
            errors=self.stats["parse_errors"],
            success_rate=f"{(self.stats['parsed_successfully'] / max(self.stats['total_rows'], 1)) * 100:.1f}%"
        )
    
    def parse_matches_dataframe(self, df: pd.DataFrame) -> Iterator[MatchRecord]:
        """
        Parse matches from a pandas DataFrame.
        
        This is the core parsing logic. It iterates through each row,
        attempts to validate it as a MatchRecord, and yields successful
        records while logging errors.
        
        Args:
            df: pandas DataFrame with match data
            
        Yields:
            MatchRecord objects for each valid row
            
        Example:
            df = pd.read_csv("matches.csv")
            parser = CSVParser()
            matches = list(parser.parse_matches_dataframe(df))
        """
        self.stats["total_rows"] = len(df)
        
        logger.info("Parsing DataFrame", rows=len(df), columns=len(df.columns))
        
        for idx, row in df.iterrows():
            try:
                # Convert row to dictionary
                row_dict = row.to_dict()
                
                # Validate with Pydantic
                match = MatchRecord(**row_dict)
                
                self.stats["parsed_successfully"] += 1
                yield match
                
            except Exception as e:
                # Log error with row details
                self.stats["parse_errors"] += 1
                
                logger.debug(
                    "Failed to parse row",
                    row_index=idx,
                    error=str(e)[:200],  # Truncate long errors
                    tourney=row_dict.get("tourney_name", "unknown")
                )
                
                # Continue processing other rows (fail gracefully)
                continue
    
    def get_parsing_stats(self) -> dict:
        """
        Get statistics about parsing operations.
        
        Returns:
            Dictionary with parsing statistics
            
        Example:
            parser = CSVParser()
            # ... parse files ...
            stats = parser.get_parsing_stats()
            print(f"Success rate: {stats['success_rate']}")
        """
        if self.stats["total_rows"] == 0:
            success_rate = 0.0
        else:
            success_rate = (self.stats["parsed_successfully"] / self.stats["total_rows"]) * 100
        
        return {
            **self.stats,
            "success_rate": round(success_rate, 2)
        }


# Example usage and testing
if __name__ == "__main__":
    """
    This block runs when you execute: python services/ingestion/parsers/csv_parser.py
    
    It demonstrates how to use the parser.
    """
    import logging
    
    # Enable logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Example: Parse a file
    parser = CSVParser()
    
    # Path to match data (adjust based on your setup)
    match_file = Path("data/tennis_datasets/atp/atp_matches_2024.csv")
    
    if match_file.exists():
        print(f"Parsing {match_file}...")
        
        matches = []
        for match in parser.parse_matches_file(match_file):
            matches.append(match)
            
            # Print first 3 matches as examples
            if len(matches) <= 3:
                print(f"\n  Match {len(matches)}:")
                print(f"  {match.winner_name} defeated {match.loser_name}")
                print(f"  Tournament: {match.tourney_name}")
                print(f"  Score: {match.score}")
        
        # Print statistics
        stats = parser.get_parsing_stats()
        print(f"\n{'='*60}")
        print(f"Parsing Statistics:")
        print(f"  Total rows: {stats['total_rows']}")
        print(f"  Successfully parsed: {stats['parsed_successfully']}")
        print(f"  Parse errors: {stats['parse_errors']}")
        print(f"  Success rate: {stats['success_rate']}%")
        print(f"{'='*60}")
    else:
        print(f"File not found: {match_file}")
        print("Run the Sackmann loader first to download data.")
