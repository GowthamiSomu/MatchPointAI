"""Script to ingest Sackmann tennis datasets.

Usage:
    python scripts/ingest_sackmann.py --tour atp --year-start 2020 --year-end 2024
"""

import asyncio
import argparse
from pathlib import Path

from services.ingestion.sources.sackmann_loader import SackmannLoader
from shared.logging import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)


def main():
    """Main ingestion entry point."""
    parser = argparse.ArgumentParser(description="Ingest Sackmann tennis datasets")
    parser.add_argument("--tour", choices=["atp", "wta"], default="atp", help="Tour to ingest")
    parser.add_argument("--year-start", type=int, default=2020, help="Starting year")
    parser.add_argument("--year-end", type=int, default=2024, help="Ending year")
    
    args = parser.parse_args()
    
    logger.info(
        "Starting Sackmann ingestion",
        tour=args.tour,
        year_start=args.year_start,
        year_end=args.year_end,
    )
    
    loader = SackmannLoader()
    
    # Clone repositories if needed
    loader.clone_repositories()
    
    # Load and count matches
    match_count = 0
    for match in loader.load_matches(
        tour=args.tour,
        year_start=args.year_start,
        year_end=args.year_end,
    ):
        match_count += 1
        if match_count % 1000 == 0:
            logger.info("Processed matches", count=match_count)
    
    logger.info(
        "Ingestion complete",
        tour=args.tour,
        total_matches=match_count,
    )


if __name__ == "__main__":
    main()
