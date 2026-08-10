"""Swappable embedding backends for the RAG layer.

Claude doesn't generate embeddings itself, so a separate provider turns
corpus chunks and queries into vectors for pgvector similarity search (see
ARCHITECTURE.md). Two backends, selected via EMBEDDING_PROVIDER: "voyage"
(hosted, higher retrieval quality, needs VOYAGE_API_KEY) or "local"
(sentence-transformers, no API key or network, lower quality). Kept to
exactly this one interface -- no plugin registry or auto-detection, same
don't-over-abstract principle as the LLM call in agent/orchestrator.py.
"""

import os
from typing import Protocol

VOYAGE_MODEL = "voyage-4"
LOCAL_MODEL = "all-MiniLM-L6-v2"


class Embedder(Protocol):
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class VoyageEmbedder:
    """Hosted embeddings via Voyage AI (Anthropic's recommended embeddings partner).

    input_type is set to "document" vs "query" per Voyage's guidance -- it
    prepends a different internal prompt for each, so corpus chunks and
    search queries are embedded asymmetrically on purpose.
    """

    dimension = 1024  # voyage-4 default output dimension

    def __init__(self, api_key: str | None = None):
        # Checked before importing voyageai so the error is the same
        # whether or not the optional `rag-voyage` extra is even installed.
        if not api_key:
            raise RuntimeError(
                "No Voyage API key found. Set VOYAGE_API_KEY in .env "
                "(get one at dashboard.voyageai.com), or set "
                "EMBEDDING_PROVIDER=local to skip Voyage entirely."
            )
        import voyageai

        self._client = voyageai.Client(api_key=api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._client.embed(texts, model=VOYAGE_MODEL, input_type="document").embeddings

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed([text], model=VOYAGE_MODEL, input_type="query").embeddings[0]


class LocalEmbedder:
    """Offline embeddings via sentence-transformers -- no API key or network needed."""

    dimension = 384  # all-MiniLM-L6-v2 output dimension

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(LOCAL_MODEL)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._model.encode(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._model.encode([text])[0].tolist()


def get_embedder(provider: str | None = None) -> Embedder:
    """Build the configured embedder. Defaults to "local" -- no API key required."""
    # `or` chain (not dict.get's default) so an env var explicitly set to ""
    # falls back to "local" the same as an unset one, instead of becoming
    # an invalid provider name.
    provider = provider or os.environ.get("EMBEDDING_PROVIDER") or "local"
    if provider == "voyage":
        return VoyageEmbedder(api_key=os.environ.get("VOYAGE_API_KEY"))
    if provider == "local":
        return LocalEmbedder()
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {provider!r} (expected 'voyage' or 'local')")
