"""Ingest the strategy corpus into the pgvector store.

Chunking is deliberately simple: split each doc into paragraphs, then
greedily pack paragraphs into ~CHUNK_MAX_WORDS-word chunks without ever
splitting a paragraph across two chunks. A single oversized paragraph is
kept whole rather than force-split -- good enough for markdown strategy
articles, no token-aware splitter needed for v1.

Usage: `fpl-assistant-ingest` (after `pip install -e ".[rag-local]"` or
".[rag-voyage]", and setting DATABASE_URL / EMBEDDING_PROVIDER in .env).
"""

import argparse
from pathlib import Path

from dotenv import load_dotenv

from fpl_assistant.rag.embeddings import get_embedder
from fpl_assistant.rag.store import VectorStore

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parent.parent.parent / "corpus"
CHUNK_MAX_WORDS = 200


def chunk_text(text: str, max_words: int = CHUNK_MAX_WORDS) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    current: list[str] = []
    current_words = 0
    for paragraph in paragraphs:
        words = len(paragraph.split())
        if current and current_words + words > max_words:
            chunks.append("\n\n".join(current))
            current, current_words = [], 0
        current.append(paragraph)
        current_words += words
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def ingest_corpus(corpus_dir: Path = DEFAULT_CORPUS_DIR) -> dict[str, int]:
    """Chunk, embed, and store every markdown file in `corpus_dir`.

    Returns {filename: chunk_count} for a quick summary.
    """
    if not corpus_dir.is_dir():
        # Path.glob on a missing directory silently yields nothing, which
        # would otherwise be indistinguishable from "directory exists but
        # is empty" -- e.g. a typo'd --corpus-dir should say so clearly.
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    embedder = get_embedder()
    store = VectorStore(dimension=embedder.dimension)

    results = {}
    for path in sorted(corpus_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue  # meta-documentation for the corpus dir, not corpus content
        text = path.read_text()
        chunks = chunk_text(text)
        if not chunks:
            continue
        embeddings = embedder.embed_documents(chunks)
        store.replace_source(source=path.name, chunks=chunks, embeddings=embeddings)
        results[path.name] = len(chunks)
    return results


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ingest the RAG strategy corpus into pgvector")
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
        help=f"Directory of markdown docs to ingest (default: {DEFAULT_CORPUS_DIR})",
    )
    args = parser.parse_args()

    results = ingest_corpus(args.corpus_dir)
    if not results:
        print(f"No markdown files found in {args.corpus_dir}")
        return
    for name, count in results.items():
        print(f"{name}: {count} chunks")
    print(f"\nIngested {sum(results.values())} chunks from {len(results)} files.")


if __name__ == "__main__":
    main()
