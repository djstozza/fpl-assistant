"""pgvector-backed store for the RAG corpus.

One table, sized to whatever embedding provider is active. Switching
EMBEDDING_PROVIDER changes the vector dimension -- pgvector's VECTOR type
enforces dimension on insert, so a stale table from a previous provider
fails loudly rather than silently corrupting data; re-ingest after
switching providers (see ingest.py) rather than trying to support multiple
dimensions side by side.
"""

import os

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector


def _connect(database_url: str | None = None) -> psycopg.Connection:
    database_url = database_url or os.environ["DATABASE_URL"]
    conn = psycopg.connect(database_url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


class VectorStore:
    def __init__(
        self,
        dimension: int,
        database_url: str | None = None,
        conn: psycopg.Connection | None = None,
    ):
        self.dimension = dimension
        self.conn = conn or _connect(database_url)
        self._ensure_schema()

    def _ensure_schema(self):
        self.conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS corpus_chunks (
                id SERIAL PRIMARY KEY,
                source TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding VECTOR({self.dimension}) NOT NULL,
                UNIQUE (source, chunk_index)
            )
            """
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS corpus_chunks_embedding_idx "
            "ON corpus_chunks USING hnsw (embedding vector_cosine_ops)"
        )

    def replace_source(self, source: str, chunks: list[str], embeddings: list[list[float]]):
        """Delete any existing chunks for `source` and insert the new ones.

        Wrapped in one transaction so a re-ingest with fewer chunks than
        before can't leave stale trailing chunks from the old version.
        """
        if len(chunks) != len(embeddings):
            # zip() would otherwise silently truncate to the shorter list --
            # a caller bug here should fail loudly, not drop content quietly.
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) must be the same length"
            )
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute("DELETE FROM corpus_chunks WHERE source = %s", (source,))
            cur.executemany(
                "INSERT INTO corpus_chunks (source, chunk_index, content, embedding) "
                "VALUES (%s, %s, %s, %s)",
                [
                    (source, i, chunk, Vector(emb))
                    for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
                ],
            )

    def search(self, query_embedding: list[float], limit: int = 5) -> list[dict]:
        """Nearest corpus chunks by cosine distance, closest first."""
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT source, chunk_index, content, embedding <=> %s AS distance "
                "FROM corpus_chunks ORDER BY distance LIMIT %s",
                (Vector(query_embedding), limit),
            )
            columns = [desc[0] for desc in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]
