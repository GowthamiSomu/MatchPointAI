"""
PostgreSQL + pgvector Vector Store Client

WHAT: Database client for storing and searching vector embeddings
WHY: Enable semantic search over tennis match data with metadata filtering
HOW: Uses PostgreSQL with pgvector extension for efficient similarity search

Architecture Role:
  Embedder → [PgVectorClient] → PostgreSQL
  - Input: EmbeddedChunk objects from embedder.py
  - Storage: PostgreSQL table with vector + JSONB metadata
  - Output: SearchResult objects with similarity scores

Technologies:
  - psycopg2: PostgreSQL database driver
  - pgvector: Vector similarity search (cosine, L2, dot product)
  - JSONB: Flexible metadata storage with indexing
  - IVFFlat: Fast approximate nearest neighbor search

Debugging:
  - Check connection with test_connection()
  - Verify table creation with _ensure_table()
  - Monitor insert stats with InsertStats
  - Test search with simple queries first

Integration:
  - Input: EmbeddedChunk from embedder.py
  - Config: shared/config.py (DatabaseConfig)
  - Output: SearchResult with documents + scores
  - Next: Retrieval service for agent queries
"""

from typing import List, Optional, Dict, Any
import psycopg2
from psycopg2.extras import execute_values, RealDictCursor
import json
from datetime import datetime
import time

from services.vectorstore.schemas import (
    VectorDocument,
    SearchQuery,
    SearchResult,
    SearchResponse,
    InsertStats,
    SimilarityMetric
)
from shared.config import get_config
from shared.logging import get_logger

logger = get_logger(__name__)


class PgVectorClient:
    """
    PostgreSQL + pgvector client for vector storage and similarity search.
    
    What: Database interface for embedding storage and retrieval
    Why: Persistent storage with fast semantic search
    How: SQL operations with pgvector similarity operators
    
    Features:
      - Store embeddings with metadata
      - Hybrid search (vector similarity + metadata filters)
      - Batch insertion for efficiency
      - Multiple similarity metrics (cosine, L2, dot product)
      - JSONB metadata for flexible filtering
    
    Example:
        ```python
        from services.vectorstore.pgvector_client import PgVectorClient
        from services.embeddings.embedder import Embedder
        
        # Initialize client
        client = PgVectorClient()
        
        # Store embeddings
        embedded_chunks = embedder.embed_chunks(chunks)
        client.insert_documents(embedded_chunks)
        
        # Search
        query_embedding = embedder.embed_text("Find dominant serving")
        results = client.search(
            query_embedding=query_embedding,
            limit=10,
            filters={"surface": "Hard"}
        )
        ```
    """
    
    def __init__(
        self, 
        table_name: str = "match_embeddings",
        embedding_dimension: int = 384
    ):
        """
        Initialize vector store client.
        
        Args:
            table_name: Name of table to store vectors
            embedding_dimension: Dimension of embeddings (384 or 1536)
        """
        self.config = get_config()
        self.table_name = table_name
        self.embedding_dimension = embedding_dimension
        
        logger.info(
            "PgVectorClient initialized",
            table=table_name,
            dimension=embedding_dimension
        )
    
    def _get_connection(self):
        """
        Create database connection.
        
        Returns:
            psycopg2 connection object
        """
        return psycopg2.connect(
            host=self.config.database.host,
            port=self.config.database.port,
            database=self.config.database.database,
            user=self.config.database.user,
            password=self.config.database.password
        )
    
    def test_connection(self) -> bool:
        """
        Test database connection and pgvector availability.
        
        What: Verify PostgreSQL is accessible and pgvector is installed
        Why: Catch configuration issues early
        How: Try to connect and check for vector extension
        
        Returns:
            True if connection successful and pgvector available
        """
        try:
            conn = self._get_connection()
            cur = conn.cursor()
            
            # Check PostgreSQL version
            cur.execute("SELECT version();")
            version = cur.fetchone()[0]
            
            # Check pgvector extension
            cur.execute("""
                SELECT extversion 
                FROM pg_extension 
                WHERE extname = 'vector';
            """)
            pgvector_version = cur.fetchone()
            
            cur.close()
            conn.close()
            
            if pgvector_version:
                logger.info(
                    "Database connection successful",
                    postgres_version=version.split(',')[0],
                    pgvector_version=pgvector_version[0]
                )
                return True
            else:
                logger.warning("pgvector extension not found")
                return False
                
        except Exception as e:
            logger.error("Database connection failed", error=str(e))
            return False
    
    def _parse_pgvector(self, vector_str):
        """
        Parse PostgreSQL vector string to Python list.
        
        Args:
            vector_str: String representation from PostgreSQL (e.g., "[0.1,0.2,0.3]")
            
        Returns:
            List of floats
        """
        if isinstance(vector_str, list):
            return vector_str
        
        # Remove brackets and split by comma
        vector_str = str(vector_str).strip('[]')
        return [float(x) for x in vector_str.split(',')]
    
    def _ensure_table(self):
        """
        Create table and indexes if they don't exist.
        
        What: Set up database schema for vector storage
        Why: Automatic table creation on first use
        How: SQL CREATE TABLE with vector type and indexes
        
        Schema:
          - id: Auto-increment primary key
          - text: Original text content
          - embedding: Vector (384 or 1536 dims)
          - metadata: JSONB for flexible attributes
          - chunk_type: statistical, tactical, contextual
          - source_match_id: Link to original match
          - embedding_model: Model used
          - token_count: Number of tokens
          - created_at: Timestamp
        
        Indexes:
          - IVFFlat on embedding for fast similarity search
          - GIN on metadata for fast filtering
        """
        conn = self._get_connection()
        cur = conn.cursor()
        
        try:
            # Create table
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    id SERIAL PRIMARY KEY,
                    text TEXT NOT NULL,
                    embedding VECTOR({self.embedding_dimension}),
                    metadata JSONB NOT NULL,
                    chunk_type TEXT NOT NULL,
                    source_match_id TEXT,
                    embedding_model TEXT NOT NULL,
                    token_count INTEGER,
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """)
            
            # Create vector index (IVFFlat for approximate nearest neighbor)
            # Lists = sqrt(total_rows), but start with 100 for small datasets
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS {self.table_name}_embedding_idx 
                ON {self.table_name} 
                USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
            """)
            
            # Create metadata index (GIN for JSONB)
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS {self.table_name}_metadata_idx
                ON {self.table_name}
                USING GIN (metadata);
            """)
            
            # Create chunk_type index
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS {self.table_name}_chunk_type_idx
                ON {self.table_name} (chunk_type);
            """)
            
            conn.commit()
            logger.info("Table and indexes ensured", table=self.table_name)
            
        except Exception as e:
            conn.rollback()
            logger.error("Failed to create table", error=str(e))
            raise
        finally:
            cur.close()
            conn.close()
    
    def insert_documents(
        self, 
        documents: List[Any],  # EmbeddedChunk objects
        batch_size: int = 100
    ) -> InsertStats:
        """
        Insert vector documents into database.
        
        What: Bulk insert embeddings with metadata
        Why: Efficient batch insertion for large datasets
        How: execute_values with batching
        
        Args:
            documents: List of EmbeddedChunk objects
            batch_size: Number of documents per batch
            
        Returns:
            InsertStats with insertion metrics
            
        Example:
            ```python
            embedded = embedder.embed_chunks(chunks)
            stats = client.insert_documents(embedded)
            print(f"Inserted {stats.total_inserted} documents")
            ```
        """
        self._ensure_table()
        
        start_time = time.time()
        total_inserted = 0
        total_failed = 0
        
        conn = self._get_connection()
        cur = conn.cursor()
        
        try:
            # Process in batches
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]
                
                # Prepare data for insertion
                values = []
                for doc in batch:
                    values.append((
                        doc.text,
                        doc.embedding,
                        json.dumps(doc.metadata),
                        doc.chunk_type,
                        doc.source_match_id,
                        doc.embedding_model,
                        doc.token_count
                    ))
                
                # Bulk insert
                execute_values(
                    cur,
                    f"""
                    INSERT INTO {self.table_name} 
                    (text, embedding, metadata, chunk_type, source_match_id, 
                     embedding_model, token_count)
                    VALUES %s
                    """,
                    values
                )
                
                total_inserted += len(batch)
                
                logger.debug(
                    "Batch inserted",
                    batch_num=i // batch_size + 1,
                    batch_size=len(batch),
                    total=total_inserted
                )
            
            conn.commit()
            
        except Exception as e:
            conn.rollback()
            logger.error("Insertion failed", error=str(e))
            total_failed = len(documents) - total_inserted
            raise
        finally:
            cur.close()
            conn.close()
        
        # Calculate stats
        insertion_time_ms = (time.time() - start_time) * 1000
        avg_time_per_doc_ms = insertion_time_ms / total_inserted if total_inserted > 0 else 0
        
        stats = InsertStats(
            total_inserted=total_inserted,
            total_failed=total_failed,
            insertion_time_ms=insertion_time_ms,
            avg_time_per_doc_ms=avg_time_per_doc_ms
        )
        
        logger.info(
            "Documents inserted",
            inserted=total_inserted,
            failed=total_failed,
            time_ms=insertion_time_ms
        )
        
        return stats
    
    def search(
        self,
        query_embedding: List[float],
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        similarity_metric: SimilarityMetric = SimilarityMetric.COSINE,
        similarity_threshold: Optional[float] = None
    ) -> SearchResponse:
        """
        Perform semantic similarity search with metadata filtering.
        
        What: Hybrid search (vector similarity + metadata filters)
        Why: Find relevant matches with flexible constraints
        How: pgvector similarity operators + JSONB filtering
        
        Args:
            query_embedding: Vector to search for
            limit: Maximum results to return
            filters: Metadata filters (e.g., {"surface": "Clay"})
            similarity_metric: cosine, l2, or dot_product
            similarity_threshold: Minimum similarity score
            
        Returns:
            SearchResponse with ranked results and timing
            
        Example:
            ```python
            # Semantic search with filters
            results = client.search(
                query_embedding=query_vector,
                limit=10,
                filters={
                    "surface": "Clay",
                    "tournament_level": "G",
                    "year": 2024
                },
                similarity_threshold=0.7
            )
            
            for result in results.results:
                print(f"{result.rank}. {result.document.text}")
                print(f"   Similarity: {result.similarity_score:.3f}")
            ```
        """
        start_time = time.time()
        
        conn = self._get_connection()
        cur = conn.cursor(cursor_factory=RealDictCursor)
        
        try:
            # Build WHERE clause from filters
            where_clauses = []
            
            if filters:
                for key, value in filters.items():
                    if key == "chunk_type":
                        where_clauses.append(f"chunk_type = '{value}'")
                    elif isinstance(value, str):
                        where_clauses.append(f"metadata->>'{key}' = '{value}'")
                    elif isinstance(value, int):
                        where_clauses.append(f"(metadata->>'{key}')::int = {value}")
                    elif isinstance(value, bool):
                        where_clauses.append(f"(metadata->>'{key}')::boolean = {str(value).lower()}")
            
            # Add similarity threshold if provided
            similarity_operator = similarity_metric.to_operator()
            
            # Build query
            where_sql = "WHERE " + " AND ".join(where_clauses) if where_clauses else ""
            
            # Convert embedding to PostgreSQL array format
            embedding_str = '[' + ','.join(map(str, query_embedding)) + ']'
            
            query = f"""
                SELECT 
                    id,
                    text,
                    embedding,
                    metadata,
                    chunk_type,
                    source_match_id,
                    embedding_model,
                    token_count,
                    created_at,
                    1 - (embedding {similarity_operator} '{embedding_str}'::vector) as similarity_score
                FROM {self.table_name}
                {where_sql}
                ORDER BY embedding {similarity_operator} '{embedding_str}'::vector
                LIMIT {limit}
            """
            
            cur.execute(query)
            rows = cur.fetchall()
            
            # Convert to SearchResult objects
            results = []
            for rank, row in enumerate(rows, 1):
                # Apply similarity threshold filter
                if similarity_threshold and row['similarity_score'] < similarity_threshold:
                    continue
                
                # Parse embedding from PostgreSQL vector format
                embedding_list = self._parse_pgvector(row['embedding'])
                
                doc = VectorDocument(
                    id=str(row['id']),
                    text=row['text'],
                    embedding=embedding_list,
                    metadata=row['metadata'],
                    chunk_type=row['chunk_type'],
                    source_match_id=row['source_match_id'],
                    embedding_model=row['embedding_model'],
                    token_count=row['token_count'],
                    created_at=row['created_at']
                )
                
                result = SearchResult(
                    document=doc,
                    similarity_score=float(row['similarity_score']),
                    rank=rank
                )
                results.append(result)
            
            query_time_ms = (time.time() - start_time) * 1000
            
            response = SearchResponse(
                results=results,
                total_results=len(results),
                query_time_ms=query_time_ms,
                filters_applied=filters
            )
            
            logger.info(
                "Search completed",
                results=len(results),
                time_ms=query_time_ms,
                filters=filters
            )
            
            return response
            
        except Exception as e:
            logger.error("Search failed", error=str(e))
            raise
        finally:
            cur.close()
            conn.close()
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get database statistics.
        
        Returns:
            Dict with table stats (row count, index info, etc.)
        """
        conn = self._get_connection()
        cur = conn.cursor()
        
        try:
            # Get row count
            cur.execute(f"SELECT COUNT(*) FROM {self.table_name};")
            total_documents = cur.fetchone()[0]
            
            # Get chunk type distribution
            cur.execute(f"""
                SELECT chunk_type, COUNT(*) as count
                FROM {self.table_name}
                GROUP BY chunk_type;
            """)
            chunk_types = {row[0]: row[1] for row in cur.fetchall()}
            
            # Get table size
            cur.execute(f"""
                SELECT pg_size_pretty(pg_total_relation_size('{self.table_name}'));
            """)
            table_size = cur.fetchone()[0]
            
            stats = {
                "total_documents": total_documents,
                "chunk_types": chunk_types,
                "table_size": table_size,
                "table_name": self.table_name,
                "embedding_dimension": self.embedding_dimension
            }
            
            return stats
            
        finally:
            cur.close()
            conn.close()
    
    def delete_all(self):
        """
        Delete all documents from table.
        
        WARNING: This is destructive! Use for testing/cleanup only.
        """
        conn = self._get_connection()
        cur = conn.cursor()
        
        try:
            cur.execute(f"DELETE FROM {self.table_name};")
            conn.commit()
            logger.warning("All documents deleted", table=self.table_name)
        finally:
            cur.close()
            conn.close()
