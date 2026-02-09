"""
Complete End-to-End Ingestion Pipeline

WHAT: Full pipeline from raw data → normalized chunks → embeddings → vector store
WHY: Automate the complete data ingestion workflow
HOW: Orchestrates all services in sequence with error handling

Pipeline Stages:
  1. Ingestion: Load raw match data from Sackmann datasets
  2. Normalization: Convert matches → text chunks with metadata
  3. Embedding: Generate vector embeddings for each chunk
  4. Storage: Insert embeddings into PostgreSQL with pgvector

Technologies:
  - SackmannLoader: Load match CSVs
  - MatchNormalizer: Create contextual chunks
  - Embedder: Generate embeddings (local or OpenAI)
  - PgVectorClient: Store in vector database

Debugging:
  - Use --limit to process small batches first
  - Check logs for each stage
  - Use --dry-run to validate without storing
  - Monitor batch stats for performance

Integration:
  - Requires: PostgreSQL with pgvector running
  - Requires: Sackmann dataset cloned
  - Output: Populated vector store ready for retrieval

Usage:
    # Full pipeline for 2023 ATP matches
    python scripts/run_pipeline.py --tour atp --year-start 2023 --year-end 2023
    
    # Test with small batch
    python scripts/run_pipeline.py --tour atp --year-start 2024 --year-end 2024 --limit 100
    
    # Dry run (no database insertion)
    python scripts/run_pipeline.py --tour atp --year-start 2024 --year-end 2024 --dry-run
"""

import argparse
from pathlib import Path
from typing import List
import time

from services.ingestion.sources.sackmann_loader import SackmannLoader
from services.ingestion.normalizer import MatchNormalizer, DocumentChunk
from services.embeddings.embedder import Embedder, EmbeddedChunk
from services.vectorstore.pgvector_client import PgVectorClient
from shared.logging import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)


class IngestionPipeline:
    """
    Orchestrates complete data ingestion workflow.
    
    What: End-to-end pipeline from raw data to vector store
    Why: Automate complex multi-stage workflow with proper error handling
    How: Sequential processing with batching and progress tracking
    
    Example:
        ```python
        pipeline = IngestionPipeline(
            tour="atp",
            year_start=2023,
            year_end=2023,
            batch_size=100
        )
        
        stats = pipeline.run()
        print(f"Processed {stats['matches']} matches")
        print(f"Generated {stats['chunks']} chunks")
        print(f"Inserted {stats['inserted']} embeddings")
        ```
    """
    
    def __init__(
        self,
        tour: str = "atp",
        year_start: int = 2020,
        year_end: int = 2024,
        batch_size: int = 100,
        limit: int | None = None,
        dry_run: bool = False,
        embedding_provider: str = "local"
    ):
        """
        Initialize pipeline components.
        
        Args:
            tour: "atp" or "wta"
            year_start: Starting year for data
            year_end: Ending year for data
            batch_size: Number of chunks to embed/insert per batch
            limit: Max matches to process (for testing)
            dry_run: If True, skip database insertion
            embedding_provider: "local" or "openai"
        """
        self.tour = tour
        self.year_start = year_start
        self.year_end = year_end
        self.batch_size = batch_size
        self.limit = limit
        self.dry_run = dry_run
        
        # Initialize services
        logger.info("Initializing pipeline components")
        self.loader = SackmannLoader()
        self.normalizer = MatchNormalizer()
        self.embedder = Embedder(provider=embedding_provider)
        
        if not dry_run:
            self.vectorstore = PgVectorClient()
            if not self.vectorstore.test_connection():
                raise RuntimeError("Cannot connect to PostgreSQL. Check DATABASE_URL in .env")
        else:
            self.vectorstore = None
            logger.info("Dry run mode - database insertion will be skipped")
        
        # Statistics tracking
        self.stats = {
            'matches_processed': 0,
            'chunks_generated': 0,
            'embeddings_created': 0,
            'documents_inserted': 0,
            'documents_failed': 0,
            'total_time_seconds': 0
        }
    
    def run(self) -> dict:
        """
        Execute complete pipeline.
        
        Returns:
            Dictionary with pipeline statistics
        
        Raises:
            RuntimeError: If critical error occurs
        """
        start_time = time.time()
        
        try:
            logger.info(
                "Starting ingestion pipeline",
                tour=self.tour,
                year_start=self.year_start,
                year_end=self.year_end,
                batch_size=self.batch_size,
                limit=self.limit,
                dry_run=self.dry_run
            )
            
            # Stage 1: Clone repositories if needed
            logger.info("Stage 1: Ensuring Sackmann datasets are available")
            self.loader.clone_repositories()
            
            # Stage 2: Load and normalize matches
            logger.info("Stage 2: Loading and normalizing matches")
            all_chunks: List[DocumentChunk] = []
            
            for match in self.loader.load_matches(
                tour=self.tour,
                year_start=self.year_start,
                year_end=self.year_end
            ):
                # Normalize match to chunks
                chunks = self.normalizer.normalize_match(match)
                all_chunks.extend(chunks)
                
                self.stats['matches_processed'] += 1
                self.stats['chunks_generated'] += len(chunks)
                
                # Progress logging
                if self.stats['matches_processed'] % 100 == 0:
                    logger.info(
                        "Processing progress",
                        matches=self.stats['matches_processed'],
                        chunks=self.stats['chunks_generated']
                    )
                
                # Check limit
                if self.limit and self.stats['matches_processed'] >= self.limit:
                    logger.info("Reached match limit", limit=self.limit)
                    break
            
            logger.info(
                "Stage 2 complete",
                matches=self.stats['matches_processed'],
                chunks=self.stats['chunks_generated']
            )
            
            # Stage 3: Generate embeddings in batches
            logger.info("Stage 3: Generating embeddings")
            embedded_chunks: List[EmbeddedChunk] = []
            
            for i in range(0, len(all_chunks), self.batch_size):
                batch = all_chunks[i:i + self.batch_size]
                batch_embedded = self.embedder.embed_chunks(batch)
                embedded_chunks.extend(batch_embedded)
                
                self.stats['embeddings_created'] += len(batch_embedded)
                
                logger.info(
                    "Embedding progress",
                    batch_num=i // self.batch_size + 1,
                    embeddings=self.stats['embeddings_created'],
                    total_chunks=len(all_chunks)
                )
            
            logger.info(
                "Stage 3 complete",
                embeddings=self.stats['embeddings_created']
            )
            
            # Stage 4: Insert into vector store
            if not self.dry_run:
                logger.info("Stage 4: Inserting into vector store")
                
                insert_stats = self.vectorstore.insert_documents(
                    embedded_chunks,
                    batch_size=self.batch_size
                )
                
                self.stats['documents_inserted'] = insert_stats.total_inserted
                self.stats['documents_failed'] = insert_stats.total_failed
                
                logger.info(
                    "Stage 4 complete",
                    inserted=insert_stats.total_inserted,
                    failed=insert_stats.total_failed,
                    time_ms=insert_stats.insertion_time_ms
                )
            else:
                logger.info("Stage 4 skipped (dry run)")
                self.stats['documents_inserted'] = 0
                self.stats['documents_failed'] = 0
            
            # Final statistics
            self.stats['total_time_seconds'] = time.time() - start_time
            
            logger.info(
                "Pipeline complete",
                **self.stats
            )
            
            return self.stats
            
        except Exception as e:
            logger.error("Pipeline failed", error=str(e), exc_info=True)
            raise RuntimeError(f"Pipeline failed: {e}") from e


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run complete ingestion pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline for 2023 ATP
  python scripts/run_pipeline.py --tour atp --year-start 2023 --year-end 2023
  
  # Test with 100 matches
  python scripts/run_pipeline.py --tour atp --year-start 2024 --year-end 2024 --limit 100
  
  # Dry run (no database)
  python scripts/run_pipeline.py --tour wta --year-start 2024 --year-end 2024 --dry-run
        """
    )
    
    parser.add_argument(
        "--tour",
        choices=["atp", "wta"],
        default="atp",
        help="Tour to ingest (default: atp)"
    )
    parser.add_argument(
        "--year-start",
        type=int,
        default=2020,
        help="Starting year (default: 2020)"
    )
    parser.add_argument(
        "--year-end",
        type=int,
        default=2024,
        help="Ending year (default: 2024)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Batch size for embeddings and insertion (default: 100)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max matches to process (for testing)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip database insertion (for testing)"
    )
    parser.add_argument(
        "--embedding-provider",
        choices=["local", "openai"],
        default="local",
        help="Embedding provider (default: local)"
    )
    
    args = parser.parse_args()
    
    # Create and run pipeline
    pipeline = IngestionPipeline(
        tour=args.tour,
        year_start=args.year_start,
        year_end=args.year_end,
        batch_size=args.batch_size,
        limit=args.limit,
        dry_run=args.dry_run,
        embedding_provider=args.embedding_provider
    )
    
    stats = pipeline.run()
    
    # Print final summary
    print("\n" + "=" * 60)
    print("PIPELINE SUMMARY")
    print("=" * 60)
    print(f"Matches processed:    {stats['matches_processed']:,}")
    print(f"Chunks generated:     {stats['chunks_generated']:,}")
    print(f"Embeddings created:   {stats['embeddings_created']:,}")
    print(f"Documents inserted:   {stats['documents_inserted']:,}")
    print(f"Documents failed:     {stats['documents_failed']:,}")
    print(f"Total time:           {stats['total_time_seconds']:.2f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
