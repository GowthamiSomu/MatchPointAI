"""
Script to ingest Wikipedia player profiles into vector store.

WHAT: Loads player biographical data from Wikipedia and stores in PostgreSQL
WHY: Enrich vector store with player context for better analysis
HOW: Async API calls → normalize → embed → store

Usage:
    # Ingest profiles for specific players
    python scripts/ingest_wikipedia.py --players "Roger Federer" "Rafael Nadal" "Novak Djokovic"
    
    # Ingest from match data (auto-extract player names)
    python scripts/ingest_wikipedia.py --from-matches --tour atp --year 2024
    
    # Dry run
    python scripts/ingest_wikipedia.py --players "Serena Williams" --dry-run
"""

import asyncio
import argparse
from pathlib import Path
from typing import List, Set

from services.ingestion.sources.wikipedia_loader import WikipediaLoader, WikipediaProfile
from services.ingestion.sources.sackmann_loader import SackmannLoader
from services.ingestion.normalizer import DocumentChunk
from services.embeddings.embedder import Embedder, EmbeddedChunk
from services.vectorstore.pgvector_client import PgVectorClient
from shared.logging import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)


class WikipediaIngestionPipeline:
    """
    Orchestrates Wikipedia profile ingestion.
    
    What: Load player profiles → create chunks → embed → store
    Why: Add biographical context to vector store
    How: Async fetching with batch processing
    """
    
    def __init__(
        self,
        batch_size: int = 50,
        dry_run: bool = False,
        embedding_provider: str = "local"
    ):
        """
        Initialize pipeline.
        
        Args:
            batch_size: Batch size for embeddings
            dry_run: Skip database insertion
            embedding_provider: "local" or "openai"
        """
        self.batch_size = batch_size
        self.dry_run = dry_run
        
        logger.info("Initializing Wikipedia ingestion pipeline")
        self.wiki_loader = WikipediaLoader()
        self.embedder = Embedder(provider=embedding_provider)
        
        if not dry_run:
            self.vectorstore = PgVectorClient()
            if not self.vectorstore.test_connection():
                raise RuntimeError("Cannot connect to PostgreSQL")
        else:
            self.vectorstore = None
            logger.info("Dry run mode - database insertion will be skipped")
        
        self.stats = {
            'profiles_fetched': 0,
            'profiles_failed': 0,
            'chunks_generated': 0,
            'documents_inserted': 0
        }
    
    def _profile_to_chunks(self, profile: WikipediaProfile) -> List[DocumentChunk]:
        """
        Convert Wikipedia profile to document chunks.
        
        Args:
            profile: Wikipedia profile
            
        Returns:
            List of document chunks
        """
        chunks = []
        
        # Main biographical chunk
        if profile.extract:
            chunk = DocumentChunk(
                text=f"Player: {profile.player_name}\n\nBiography:\n{profile.extract}",
                chunk_type="biographical",
                metadata={
                    "player_name": profile.player_name,
                    "source": "wikipedia",
                    "page_url": profile.page_url,
                    "data_type": "player_profile"
                }
            )
            chunks.append(chunk)
        
        return chunks
    
    async def ingest_players(self, player_names: List[str]) -> dict:
        """
        Ingest profiles for specific players.
        
        Args:
            player_names: List of player names
            
        Returns:
            Statistics dictionary
        """
        logger.info("Starting Wikipedia ingestion", total_players=len(player_names))
        
        # Fetch profiles (async)
        all_chunks: List[DocumentChunk] = []
        
        for player_name in player_names:
            profile = await self.wiki_loader.fetch_profile(player_name)
            
            if profile:
                chunks = self._profile_to_chunks(profile)
                all_chunks.extend(chunks)
                self.stats['profiles_fetched'] += 1
                self.stats['chunks_generated'] += len(chunks)
                
                logger.info(
                    "Profile processed",
                    player=player_name,
                    chunks=len(chunks)
                )
            else:
                self.stats['profiles_failed'] += 1
                logger.warning("Failed to fetch profile", player=player_name)
        
        # Generate embeddings
        if all_chunks:
            logger.info("Generating embeddings", total_chunks=len(all_chunks))
            embedded_chunks = self.embedder.embed_chunks(all_chunks)
            
            # Store in vector database
            if not self.dry_run:
                logger.info("Inserting into vector store")
                insert_stats = self.vectorstore.insert_documents(
                    embedded_chunks,
                    batch_size=self.batch_size
                )
                self.stats['documents_inserted'] = insert_stats.total_inserted
            else:
                logger.info("Dry run - skipping database insertion")
                self.stats['documents_inserted'] = 0
        
        logger.info("Wikipedia ingestion complete", **self.stats)
        return self.stats
    
    async def ingest_from_matches(
        self,
        tour: str = "atp",
        year_start: int = 2020,
        year_end: int = 2024
    ) -> dict:
        """
        Extract player names from match data and ingest profiles.
        
        Args:
            tour: "atp" or "wta"
            year_start: Starting year
            year_end: Ending year
            
        Returns:
            Statistics dictionary
        """
        logger.info(
            "Extracting players from match data",
            tour=tour,
            year_start=year_start,
            year_end=year_end
        )
        
        # Load matches and extract unique player names
        sackmann_loader = SackmannLoader()
        sackmann_loader.clone_repositories()
        
        player_names: Set[str] = set()
        
        for match in sackmann_loader.load_matches(
            tour=tour,
            year_start=year_start,
            year_end=year_end
        ):
            player_names.add(match.winner_name)
            player_names.add(match.loser_name)
        
        logger.info("Unique players found", count=len(player_names))
        
        # Ingest profiles
        return await self.ingest_players(list(player_names))


async def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Ingest Wikipedia player profiles",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest specific players
  python scripts/ingest_wikipedia.py --players "Roger Federer" "Rafael Nadal"
  
  # Ingest from 2024 ATP matches
  python scripts/ingest_wikipedia.py --from-matches --tour atp --year 2024
  
  # Dry run
  python scripts/ingest_wikipedia.py --players "Novak Djokovic" --dry-run
        """
    )
    
    # Input source
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--players",
        nargs="+",
        help="List of player names to ingest"
    )
    input_group.add_argument(
        "--from-matches",
        action="store_true",
        help="Extract player names from match data"
    )
    
    # Match data options (if --from-matches)
    parser.add_argument(
        "--tour",
        choices=["atp", "wta"],
        default="atp",
        help="Tour for match data extraction (default: atp)"
    )
    parser.add_argument(
        "--year-start",
        type=int,
        default=2020,
        help="Starting year for match data (default: 2020)"
    )
    parser.add_argument(
        "--year-end",
        type=int,
        default=2024,
        help="Ending year for match data (default: 2024)"
    )
    
    # Pipeline options
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Batch size for embeddings (default: 50)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip database insertion"
    )
    parser.add_argument(
        "--embedding-provider",
        choices=["local", "openai"],
        default="local",
        help="Embedding provider (default: local)"
    )
    
    args = parser.parse_args()
    
    # Create pipeline
    pipeline = WikipediaIngestionPipeline(
        batch_size=args.batch_size,
        dry_run=args.dry_run,
        embedding_provider=args.embedding_provider
    )
    
    # Run ingestion
    if args.players:
        stats = await pipeline.ingest_players(args.players)
    else:
        stats = await pipeline.ingest_from_matches(
            tour=args.tour,
            year_start=args.year_start,
            year_end=args.year_end
        )
    
    # Print summary
    print("\n" + "=" * 60)
    print("WIKIPEDIA INGESTION SUMMARY")
    print("=" * 60)
    print(f"Profiles fetched:     {stats['profiles_fetched']:,}")
    print(f"Profiles failed:      {stats['profiles_failed']:,}")
    print(f"Chunks generated:     {stats['chunks_generated']:,}")
    print(f"Documents inserted:   {stats['documents_inserted']:,}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
