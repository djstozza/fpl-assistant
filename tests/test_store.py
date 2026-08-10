"""Integration tests against a real local Postgres (see ARCHITECTURE.md: RAG
layer uses pgvector). Requires TEST_DATABASE_URL / a local
fpl_assistant_test database with the vector extension enabled -- see
.env.example and README setup notes.
"""

import os

import psycopg
import pytest

from fpl_assistant.rag.store import VectorStore

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://localhost/fpl_assistant_test")


@pytest.fixture
def store():
    # Drop rather than truncate: guarantees a clean dimension-3 table even
    # if a previous run (or real ingestion pointed at this DB by mistake)
    # left a differently-sized column behind.
    conn = psycopg.connect(TEST_DATABASE_URL, autocommit=True)
    conn.execute("DROP TABLE IF EXISTS corpus_chunks")
    conn.close()

    vs = VectorStore(dimension=3, database_url=TEST_DATABASE_URL)
    yield vs
    vs.conn.close()


def test_replace_source_inserts_chunks(store):
    store.replace_source("doc.md", ["chunk one", "chunk two"], [[1, 0, 0], [0, 1, 0]])

    results = store.search([1, 0, 0], limit=5)

    assert len(results) == 2
    assert results[0]["content"] == "chunk one"


def test_replace_source_removes_stale_chunks(store):
    store.replace_source("doc.md", ["a", "b", "c"], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    store.replace_source("doc.md", ["only one now"], [[1, 0, 0]])

    results = store.search([1, 0, 0], limit=10)

    assert len(results) == 1
    assert results[0]["content"] == "only one now"


def test_replace_source_only_touches_its_own_source(store):
    store.replace_source("a.md", ["from a"], [[1, 0, 0]])
    store.replace_source("b.md", ["from b"], [[0, 1, 0]])
    store.replace_source("a.md", ["from a, updated"], [[1, 0, 0]])

    results = store.search([0, 1, 0], limit=10)

    contents = {r["content"] for r in results}
    assert contents == {"from a, updated", "from b"}


def test_search_orders_by_distance(store):
    store.replace_source("doc.md", ["near", "far"], [[1, 0, 0], [0, 0, 1]])

    results = store.search([0.9, 0.1, 0], limit=2)

    assert results[0]["content"] == "near"
    assert results[1]["content"] == "far"


def test_search_on_empty_store_returns_no_results(store):
    assert store.search([1, 0, 0], limit=5) == []


def test_search_with_limit_zero_returns_no_results(store):
    store.replace_source("doc.md", ["a"], [[1, 0, 0]])

    assert store.search([1, 0, 0], limit=0) == []


def test_replace_source_with_no_chunks_clears_existing_and_inserts_nothing(store):
    store.replace_source("doc.md", ["a"], [[1, 0, 0]])
    store.replace_source("doc.md", [], [])

    assert store.search([1, 0, 0], limit=5) == []


def test_replace_source_rejects_mismatched_chunk_and_embedding_counts(store):
    with pytest.raises(ValueError, match="must be the same length"):
        store.replace_source("doc.md", ["a", "b"], [[1, 0, 0]])

    # The mismatch should be rejected before anything is written.
    assert store.search([1, 0, 0], limit=5) == []


def test_replace_source_rejects_wrong_dimension_embedding(store):
    with pytest.raises(psycopg.Error):
        store.replace_source("doc.md", ["a"], [[1, 0]])  # store is dimension 3


def test_replace_source_handles_content_with_quotes_and_special_characters(store):
    tricky = "it's a \"test\" -- with a semicolon; and a % sign"
    store.replace_source("doc.md", [tricky], [[1, 0, 0]])

    results = store.search([1, 0, 0], limit=1)

    assert results[0]["content"] == tricky
