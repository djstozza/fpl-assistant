import pytest

from fpl_assistant.rag import ingest
from fpl_assistant.rag.ingest import chunk_text, ingest_corpus


def test_chunk_text_packs_paragraphs_under_the_word_limit():
    text = "one two three\n\nfour five six\n\nseven eight nine"

    chunks = chunk_text(text, max_words=6)

    assert chunks == ["one two three\n\nfour five six", "seven eight nine"]


def test_chunk_text_keeps_oversized_paragraph_whole():
    text = "a b c d e f g h i j"

    chunks = chunk_text(text, max_words=3)

    assert chunks == ["a b c d e f g h i j"]


def test_chunk_text_ignores_blank_paragraphs():
    text = "first paragraph\n\n\n\nsecond paragraph"

    chunks = chunk_text(text, max_words=100)

    assert chunks == ["first paragraph\n\nsecond paragraph"]


def test_chunk_text_empty_string_returns_no_chunks():
    assert chunk_text("", max_words=100) == []


def test_chunk_text_whitespace_only_returns_no_chunks():
    assert chunk_text("   \n\n  \n\n   ", max_words=100) == []


def test_chunk_text_exact_word_limit_does_not_split():
    # Boundary case: current_words + words == max_words should NOT trigger
    # a flush (the check is strictly ">"), so this stays one chunk.
    text = "one two three\n\nfour five six"  # 6 words total

    chunks = chunk_text(text, max_words=6)

    assert chunks == ["one two three\n\nfour five six"]


def test_chunk_text_one_word_over_limit_splits():
    text = "one two three\n\nfour five six seven"  # 7 words total

    chunks = chunk_text(text, max_words=6)

    assert chunks == ["one two three", "four five six seven"]


def test_chunk_text_consecutive_oversized_paragraphs_stay_separate():
    # Two back-to-back paragraphs that each individually exceed max_words
    # should become two chunks, not get merged into one giant chunk.
    text = "a b c d e f\n\ng h i j k l"

    chunks = chunk_text(text, max_words=3)

    assert chunks == ["a b c d e f", "g h i j k l"]


def test_ingest_corpus_raises_clear_error_for_missing_directory(tmp_path):
    missing = tmp_path / "does-not-exist"

    with pytest.raises(FileNotFoundError, match="Corpus directory not found"):
        ingest_corpus(missing)


def test_ingest_corpus_skips_readme_and_returns_empty_for_readme_only_dir(tmp_path, monkeypatch):
    (tmp_path / "README.md").write_text("not real corpus content")

    class ExplodingEmbedder:
        dimension = 3

        def embed_documents(self, texts):
            raise AssertionError("README.md should never reach the embedder")

    monkeypatch.setattr(ingest, "get_embedder", lambda: ExplodingEmbedder())

    assert ingest_corpus(tmp_path) == {}


def test_ingest_corpus_embeds_and_stores_each_non_readme_file(tmp_path, monkeypatch):
    (tmp_path / "a.md").write_text("hello world")
    (tmp_path / "b.md").write_text("second file")

    class FakeEmbedder:
        dimension = 3

        def embed_documents(self, texts):
            return [[0.0, 0.0, 0.0] for _ in texts]

    stored = {}

    class FakeStore:
        def __init__(self, dimension):
            assert dimension == 3

        def replace_source(self, source, chunks, embeddings):
            stored[source] = (chunks, embeddings)

    monkeypatch.setattr(ingest, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(ingest, "VectorStore", FakeStore)

    result = ingest_corpus(tmp_path)

    assert result == {"a.md": 1, "b.md": 1}
    assert set(stored.keys()) == {"a.md", "b.md"}
