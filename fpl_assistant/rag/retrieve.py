"""Query-time retrieval: ties embeddings + store together.

Kept separate from embeddings.py/store.py so the orchestrator only needs to
know about `Retriever`, not the embedding-provider or vector-store details
underneath.
"""

from fpl_assistant.rag.embeddings import get_embedder
from fpl_assistant.rag.store import VectorStore


class Retriever:
    def __init__(self):
        self.embedder = get_embedder()
        self.store = VectorStore(dimension=self.embedder.dimension)

    def search(self, query: str, limit: int = 5) -> list[dict]:
        """Nearest corpus chunks for `query`, closest first."""
        return self.store.search(self.embedder.embed_query(query), limit=limit)
