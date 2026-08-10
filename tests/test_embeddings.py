import pytest

from fpl_assistant.rag import embeddings


def test_get_embedder_defaults_to_local(monkeypatch):
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.setattr(embeddings, "LocalEmbedder", lambda: "local-instance")

    assert embeddings.get_embedder() == "local-instance"


def test_get_embedder_reads_env_var(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "voyage")
    monkeypatch.setenv("VOYAGE_API_KEY", "test-key")
    monkeypatch.setattr(
        embeddings, "VoyageEmbedder", lambda api_key: f"voyage-instance:{api_key}"
    )

    assert embeddings.get_embedder() == "voyage-instance:test-key"


def test_get_embedder_explicit_arg_overrides_env(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "voyage")
    monkeypatch.setattr(embeddings, "LocalEmbedder", lambda: "local-instance")

    assert embeddings.get_embedder("local") == "local-instance"


def test_get_embedder_rejects_unknown_provider():
    with pytest.raises(ValueError, match="Unknown EMBEDDING_PROVIDER"):
        embeddings.get_embedder("bogus")


def test_get_embedder_treats_blank_env_var_as_unset(monkeypatch):
    # EMBEDDING_PROVIDER="" in a .env file (e.g. a template left blank)
    # should fall back to the default, not be treated as an invalid
    # provider name distinct from "unset".
    monkeypatch.setenv("EMBEDDING_PROVIDER", "")
    monkeypatch.setattr(embeddings, "LocalEmbedder", lambda: "local-instance")

    assert embeddings.get_embedder() == "local-instance"


def test_voyage_embedder_requires_api_key(monkeypatch):
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="No Voyage API key"):
        embeddings.get_embedder("voyage")


def test_voyage_embedder_rejects_empty_string_api_key():
    with pytest.raises(RuntimeError, match="No Voyage API key"):
        embeddings.VoyageEmbedder(api_key="")


def test_voyage_embedder_embed_documents_empty_list_short_circuits(monkeypatch):
    # Should return [] without calling out to the client at all -- both to
    # avoid an unnecessary network round-trip and because it's unclear
    # whether the real API accepts an empty batch.
    class ExplodingClient:
        def __init__(self, api_key=None):
            pass

        def embed(self, *args, **kwargs):
            raise AssertionError("embed() should not be called for an empty batch")

    fake_module = type("module", (), {"Client": ExplodingClient})
    monkeypatch.setitem(__import__("sys").modules, "voyageai", fake_module)

    embedder = embeddings.VoyageEmbedder(api_key="test-key")

    assert embedder.embed_documents([]) == []


def test_local_embedder_embed_documents_empty_list_short_circuits(monkeypatch):
    class ExplodingModel:
        def __init__(self, model_name):
            pass

        def encode(self, texts):
            raise AssertionError("encode() should not be called for an empty batch")

    fake_module = type("module", (), {"SentenceTransformer": ExplodingModel})
    monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", fake_module)

    embedder = embeddings.LocalEmbedder()

    assert embedder.embed_documents([]) == []


def test_voyage_embedder_uses_document_and_query_input_types(monkeypatch):
    calls = []

    class FakeResult:
        def __init__(self, vectors):
            self.embeddings = vectors

    class FakeVoyageClient:
        def __init__(self, api_key=None):
            pass

        def embed(self, texts, model, input_type):
            calls.append((texts, model, input_type))
            return FakeResult([[0.1, 0.2]] * len(texts))

    fake_module = type("module", (), {"Client": FakeVoyageClient})
    monkeypatch.setitem(__import__("sys").modules, "voyageai", fake_module)

    embedder = embeddings.VoyageEmbedder(api_key="test-key")
    embedder.embed_documents(["a", "b"])
    embedder.embed_query("q")

    assert calls[0] == (["a", "b"], embeddings.VOYAGE_MODEL, "document")
    assert calls[1] == (["q"], embeddings.VOYAGE_MODEL, "query")


def test_local_embedder_returns_plain_lists(monkeypatch):
    # Mocked rather than loading the real model (network + slow download on
    # first run) -- this test only needs to check the numpy-array-to-list
    # plumbing, not sentence-transformers' actual output quality.
    import numpy as np

    class FakeSentenceTransformer:
        def __init__(self, model_name):
            pass

        def encode(self, texts):
            return np.zeros((len(texts), 384))

    fake_module = type("module", (), {"SentenceTransformer": FakeSentenceTransformer})
    monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", fake_module)

    embedder = embeddings.LocalEmbedder()
    doc_vectors = embedder.embed_documents(["hello world", "second doc"])
    query_vector = embedder.embed_query("hello world")

    assert len(doc_vectors) == 2
    assert len(doc_vectors[0]) == 384
    assert isinstance(doc_vectors[0], list)
    assert len(query_vector) == 384
    assert isinstance(query_vector, list)
