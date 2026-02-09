"""
Data Normalizer for Tennis Match Records

This module transforms structured match data into text chunks optimized
for embedding generation and semantic search.

Architecture Role:
- Takes validated MatchRecord objects
- Generates multiple text representations (statistical, tactical, contextual)
- Adds rich metadata for filtering
- Optimizes chunk size for embeddings

Technologies Used:
- pydantic: Type-safe chunk models
- typing: Type hints for clarity

How to Debug:
1. Check if MatchRecord has required fields
2. Examine generated text chunks (are they readable?)
3. Verify metadata completeness
4. Check chunk token counts (should be 200-500 tokens)

Integration:
- Input: MatchRecord from csv_parser or SackmannMatch from sackmann_loader
- Output: List of DocumentChunk objects ready for embedding
- Next step: embeddings/embedder.py will vectorize these chunks
"""

from typing import List, Optional, Dict, Any, Union
from datetime import datetime
from pydantic import BaseModel, Field

from services.ingestion.parsers.csv_parser import MatchRecord
from services.ingestion.sources.sackmann_loader import SackmannMatch
from shared.logging import get_logger

logger = get_logger(__name__)


class DocumentChunk(BaseModel):
    """
    A text chunk ready for embedding generation.
    
    This represents a single piece of text that will be converted
    to a vector embedding. Each chunk has:
    - Text content (what gets embedded)
    - Metadata (for filtering and context)
    - Chunk type (statistical, tactical, contextual)
    
    Example:
        chunk = DocumentChunk(
            text="Novak Djokovic defeated Rafael Nadal 6-4, 6-4...",
            metadata={
                "tournament": "Australian Open",
                "surface": "Hard",
                "winner": "Novak Djokovic"
            },
            chunk_type="tactical_summary"
        )
    """
    
    # The actual text content (gets embedded)
    text: str = Field(..., description="Text content to be embedded")
    
    # Metadata for filtering and context
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Searchable metadata (tournament, surface, players, etc.)"
    )
    
    # Chunk type identifier
    chunk_type: str = Field(
        ...,
        description="Type of chunk: statistical, tactical, or contextual"
    )
    
    # Source match ID for traceability
    source_match_id: Optional[str] = Field(
        None,
        description="Original match identifier for tracking"
    )
    
    # Estimated token count (for chunking strategy)
    estimated_tokens: Optional[int] = Field(
        None,
        description="Approximate token count (4 chars ≈ 1 token)"
    )
    
    class Config:
        """Pydantic configuration."""
        extra = "allow"


class MatchNormalizer:
    """
    Normalizes tennis match records into embedding-ready text chunks.
    
    This normalizer creates multiple perspectives of each match:
    
    1. **Statistical Chunk**: Raw numbers and percentages
       - Useful for: "Find matches where player served 15+ aces"
       
    2. **Tactical Summary**: What happened in the match
       - Useful for: "Find matches where player broke serve in final set"
       
    3. **Contextual Chunk**: Tournament significance, player backgrounds
       - Useful for: "Find Grand Slam finals on clay courts"
    
    Example usage:
        normalizer = MatchNormalizer()
        
        for match in parsed_matches:
            chunks = normalizer.normalize_match(match)
            for chunk in chunks:
                # Send to embedding service
                embedding = embedder.embed(chunk.text)
    """
    
    def __init__(self):
        """Initialize the normalizer."""
        self.stats = {
            "matches_processed": 0,
            "chunks_created": 0,
        }
    
    def normalize_match(self, match: MatchRecord) -> List[DocumentChunk]:
        """
        Convert a single match into multiple text chunks.
        
        Creates 3 different perspectives:
        - Statistical analysis
        - Tactical summary
        - Tournament/player context
        
        Args:
            match: Validated MatchRecord object
            
        Returns:
            List of DocumentChunk objects ready for embedding
            
        Example:
            normalizer = MatchNormalizer()
            match = MatchRecord(...)  # From parser
            chunks = normalizer.normalize_match(match)
            
            for chunk in chunks:
                print(f"{chunk.chunk_type}: {chunk.text[:100]}...")
        """
        chunks = []
        
        # Build common metadata (used by all chunks)
        metadata = self._build_metadata(match)
        
        # Generate statistical chunk
        if match.w_ace is not None:  # Has stats available
            stat_chunk = self._create_statistical_chunk(match, metadata)
            chunks.append(stat_chunk)
        
        # Generate tactical summary
        tactical_chunk = self._create_tactical_chunk(match, metadata)
        chunks.append(tactical_chunk)
        
        # Generate contextual chunk
        context_chunk = self._create_contextual_chunk(match, metadata)
        chunks.append(context_chunk)
        
        # Update statistics
        self.stats["matches_processed"] += 1
        self.stats["chunks_created"] += len(chunks)
        
        return chunks
    
    def normalize_matches(self, matches: List[MatchRecord]) -> List[DocumentChunk]:
        """
        Normalize multiple matches into chunks.
        
        Convenience method for batch processing.
        
        Args:
            matches: List of MatchRecord objects
            
        Returns:
            Flattened list of all document chunks
            
        Example:
            normalizer = MatchNormalizer()
            all_chunks = normalizer.normalize_matches(parsed_matches)
            print(f"Created {len(all_chunks)} chunks from {len(parsed_matches)} matches")
        """
        all_chunks = []
        
        for match in matches:
            chunks = self.normalize_match(match)
            all_chunks.extend(chunks)
        
        logger.info(
            "Normalization complete",
            matches=len(matches),
            chunks=len(all_chunks),
            avg_chunks_per_match=len(all_chunks) / max(len(matches), 1)
        )
        
        return all_chunks
    
    def _build_metadata(self, match: MatchRecord) -> Dict[str, Any]:
        """
        Extract searchable metadata from match.
        
        This metadata enables filtering queries like:
        - "Find matches on clay courts"
        - "Find Grand Slam finals"
        - "Find Djokovic matches"
        
        Args:
            match: MatchRecord object
            
        Returns:
            Dictionary of metadata fields
        """
        return {
            # Tournament information
            "tournament_id": match.tourney_id,
            "tournament_name": match.tourney_name,
            "tournament_level": getattr(match, 'tourney_level', None),
            "surface": match.surface,
            "year": str(match.tourney_date)[:4] if match.tourney_date else None,
            "date": match.tourney_date,
            
            # Match details
            "round": match.round,
            "best_of": getattr(match, 'best_of', 3),  # Default to 3 if not present
            
            # Players
            "winner": match.winner_name,
            "winner_id": getattr(match, 'winner_id', None),
            "winner_country": getattr(match, 'winner_ioc', None),
            "winner_rank": getattr(match, 'winner_rank', None),
            
            "loser": match.loser_name,
            "loser_id": getattr(match, 'loser_id', None),
            "loser_country": getattr(match, 'loser_ioc', None),
            "loser_rank": getattr(match, 'loser_rank', None),
            
            # Derived fields
            "has_stats": match.w_ace is not None,
            "match_duration_minutes": match.minutes,
        }
    
    def _create_statistical_chunk(
        self, 
        match: MatchRecord, 
        metadata: Dict[str, Any]
    ) -> DocumentChunk:
        """
        Create a chunk focused on match statistics.
        
        Example output:
        "In the Australian Open final on hard court, Novak Djokovic defeated
        Rafael Nadal 6-4, 6-4. Djokovic served 8 aces with 2 double faults,
        winning 80% of first serve points (40/50). Nadal hit 5 aces..."
        """
        # Build the statistical narrative
        text_parts = []
        
        # Opening context
        winner_country = getattr(match, 'winner_ioc', '')
        loser_country = getattr(match, 'loser_ioc', '')
        winner_display = f"{match.winner_name} ({winner_country})" if winner_country else match.winner_name
        loser_display = f"{match.loser_name} ({loser_country})" if loser_country else match.loser_name
        
        text_parts.append(
            f"In the {match.tourney_name} ({match.round}) on {match.surface or 'unknown'} court, "
            f"{winner_display} defeated {loser_display} "
            f"with a score of {match.score}."
        )
        
        # Winner statistics
        w_ace = getattr(match, 'w_ace', None)
        if w_ace is not None:
            # Calculate percentages
            w_1stIn = getattr(match, 'w_1stIn', 1)
            w_1stWon = getattr(match, 'w_1stWon', 0)
            w_svpt = getattr(match, 'w_svpt', 0)
            w_2ndWon = getattr(match, 'w_2ndWon', 0)
            w_df = getattr(match, 'w_df', 0)
            w_bpSaved = getattr(match, 'w_bpSaved', 0)
            w_bpFaced = getattr(match, 'w_bpFaced', 0)
            
            w_1st_pct = (w_1stWon / w_1stIn * 100) if w_1stIn else 0
        l_ace = getattr(match, 'l_ace', None)
        if l_ace is not None:
            l_1stIn = getattr(match, 'l_1stIn', 1)
            l_1stWon = getattr(match, 'l_1stWon', 0)
            l_df = getattr(match, 'l_df', 0)
            l_bpSaved = getattr(match, 'l_bpSaved', 0)
            l_bpFaced = getattr(match, 'l_bpFaced', 0)
            
            l_1st_pct = (l_1stWon / l_1stIn * 100) if l_1stIn else 0
            
            text_parts.append(
                f"{match.loser_name} served {l_ace} aces with {l_df} double faults, "
                f"winning {l_1st_pct:.0f}% of first serve points ({l_1stWon}/{l_1stIn}). "
                f"Break points saved: {l_bpSaved}/{l_bpFaced}."
            )
        
        # Match duration
        minutes = getattr(match, 'minutes', None)
        if minutes:
            hours = minutes // 60
            mins = minutes % 60
            duration_str = f"{hours}h {mins}m" if hours > 0 else f"{mins} minutes"
            text_parts.append(f"Match duration: {duration_str}.")
        
        text = " ".join(text_parts)
        
        return DocumentChunk(
            text=text,
            metadata=metadata,
            chunk_type="statistical",
            source_match_id=match.tourney_id,
            estimated_tokens=len(text) // 4  # Rough estimate: 4 chars ≈ 1 token
        )
    
    def _create_tactical_chunk(
        self,
        match: MatchRecord,
        metadata: Dict[str, Any]
    ) -> DocumentChunk:
        """
        Create a chunk focused on tactical analysis.
        
        Example output:
        "Djokovic's victory over Nadal in the Australian Open final showcased
        dominant serving. With a first serve percentage of 64%, Djokovic
        consistently pressured Nadal's return game..."
        """
        text_parts = []
        
        # Match summary
        text_parts.append(
            f"{match.winner_name}'s victory over {match.loser_name} in the "
            f"{match.tourney_name} ({match.round}) on {match.surface or 'unknown'} surface "
            f"with a score of {match.score}."
        )
        
        # Tactical insights (if stats available)
        w_ace = getattr(match, 'w_ace', None)
        w_svpt = getattr(match, 'w_svpt', None)
        if w_ace is not None and w_svpt:
            # Serving dominance
            w_1stIn = getattr(match, 'w_1stIn', 0)
            w_1st_in_pct = (w_1stIn / w_svpt * 100) if w_svpt else 0
            
            if w_1st_in_pct > 65:
                text_parts.append(
                    f"{match.winner_name} showcased dominant serving with {w_1st_in_pct:.0f}% "
                    f"first serves in, including {w_ace} aces."
                )
            
            # Break point conversion
            l_bpFaced = getattr(match, 'l_bpFaced', 0)
            l_bpSaved = getattr(match, 'l_bpSaved', 0)
            if l_bpFaced and l_bpFaced > 0:
                bp_conversion = ((l_bpFaced - l_bpSaved) / l_bpFaced * 100)
                if bp_conversion > 40:
                    text_parts.append(
                        f"Crucial break point conversion: {bp_conversion:.0f}% "
                        f"({l_bpFaced - l_bpSaved}/{l_bpFaced})."
                    )
        
        # Tournament context
        winner_rank = getattr(match, 'winner_rank', None)
        loser_rank = getattr(match, 'loser_rank', None)
        if winner_rank and loser_rank:
            if winner_rank > loser_rank:
                text_parts.append(
                    f"Upset victory: #{winner_rank} ranked {match.winner_name} "
                    f"defeated higher-ranked #{loser_rank} {match.loser_name}."
                )
        
        text = " ".join(text_parts)
        
        return DocumentChunk(
            text=text,
            metadata=metadata,
            chunk_type="tactical",
            source_match_id=match.tourney_id,
            estimated_tokens=len(text) // 4
        )
    
    def _create_contextual_chunk(
        self,
        match: MatchRecord,
        metadata: Dict[str, Any]
    ) -> DocumentChunk:
        """
        Create a chunk focused on tournament and player context.
        
        Example output:
        "The 2024 Australian Open final between Novak Djokovic (Serbia, Rank #1)
        and Rafael Nadal (Spain, Rank #2) was a historic encounter between
        two Grand Slam champions on the hard courts of Melbourne..."
        """
        text_parts = []
        
        # Tournament prestige
        tournament_context = self._get_tournament_context(match)
        text_parts.append(tournament_context)
        
        # Player profiles
        winner_ioc = getattr(match, 'winner_ioc', 'Unknown')
        loser_ioc = getattr(match, 'loser_ioc', 'Unknown')
        winner_rank = getattr(match, 'winner_rank', None)
        loser_rank = getattr(match, 'loser_rank', None)
        
        text_parts.append(
            f"between {match.winner_name} ({winner_ioc}, "
            f"Rank #{winner_rank if winner_rank else 'unranked'}) "
            f"and {match.loser_name} ({loser_ioc}, "
            f"Rank #{loser_rank if loser_rank else 'unranked'})."
        )
        
        # Surface specialization
        surface = match.surface
        minutes = getattr(match, 'minutes', None)
        if surface:
            duration_text = f"{minutes}" if minutes else "unknown"
            text_parts.append(
                f"Played on {surface.lower()} surface, "
                f"this {match.round} round match lasted {duration_text} minutes."
            )
        
        # Age context (if available)
        winner_age = getattr(match, 'winner_age', None)
        loser_age = getattr(match, 'loser_age', None)
        if winner_age and loser_age:
            text_parts.append(
                f"{match.winner_name} (age {winner_age:.1f}) vs "
                f"{match.loser_name} (age {loser_age:.1f})."
            )
        
        text = " ".join(text_parts)
        
        return DocumentChunk(
            text=text,
            metadata=metadata,
            chunk_type="contextual",
            source_match_id=match.tourney_id,
            estimated_tokens=len(text) // 4
        )
    
    def _get_tournament_context(self, match: MatchRecord) -> str:
        """
        Generate tournament prestige description.
        
        Grand Slams, Masters 1000s, etc. get special treatment.
        """
        # Map tournament levels to descriptions
        level_descriptions = {
            "G": "Grand Slam",  # Australian Open, Wimbledon, etc.
            "M": "Masters 1000",  # Indian Wells, Miami, etc.
            "A": "ATP Tour 500",
            "D": "Davis Cup",
            "F": "Tour Finals",
        }
        
        level_desc = level_descriptions.get(
            match.tourney_level or "",
            "tournament"
        )
        
        # Extract year safely (tourney_date can be int or str)
        tourney_date = match.tourney_date
        if tourney_date:
            year = str(tourney_date)[:4]
        else:
            year = "unknown year"
        
        return f"The {year} {match.tourney_name} ({level_desc}, {match.round} round)"
    
    def get_normalization_stats(self) -> Dict[str, Any]:
        """
        Get statistics about normalization operations.
        
        Returns:
            Dictionary with normalization statistics
        """
        return {
            **self.stats,
            "avg_chunks_per_match": (
                self.stats["chunks_created"] / max(self.stats["matches_processed"], 1)
            )
        }
