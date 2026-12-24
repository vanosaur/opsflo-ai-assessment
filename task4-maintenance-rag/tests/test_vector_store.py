"""Tests for ChromaDB storage and search.

These use tiny hand-made 3-number vectors and a temporary folder, so they test
our storage logic without the embedding model and never touch the real index.
"""

import math

import pytest

from app.chunking import Chunk
from app.vector_store import (
    IndexUnreadableError,
    clear_chroma_errors,
    get_collection,
    get_section_neighbours,
    rebuild_collection,
    search,
)


def make_chunk(index: int, source: str = "guide.md") -> Chunk:
    return Chunk(
        id=f"{source}::{index}",
        source=source,
        section=f"Section {index}",
        chunk_index=index,
        text=f"Text of chunk {index}",
    )


CHUNKS = [make_chunk(0), make_chunk(1), make_chunk(2)]
VECTORS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.7, 0.7, 0.0]]


def test_rebuild_stores_every_chunk_with_its_metadata(tmp_path):
    collection = rebuild_collection(CHUNKS, VECTORS, persist_dir=tmp_path)

    assert collection.count() == 3
    stored = collection.get(ids=["guide.md::1"], include=["documents", "metadatas"])
    assert stored["documents"] == ["Text of chunk 1"]
    assert stored["metadatas"] == [{"source": "guide.md", "section": "Section 1", "chunk_index": 1}]


def test_search_returns_most_similar_first_with_source_info(tmp_path):
    collection = rebuild_collection(CHUNKS, VECTORS, persist_dir=tmp_path)

    results = search(collection, query_embedding=[1.0, 0.1, 0.0], top_k=2)

    assert [r.id for r in results] == ["guide.md::0", "guide.md::2"]
    assert results[0].source == "guide.md" and results[0].section == "Section 0"
    assert results[0].similarity > results[1].similarity


def test_similarity_uses_cosine_so_vector_length_does_not_matter(tmp_path):
    collection = rebuild_collection(CHUNKS, VECTORS, persist_dir=tmp_path)

    # Same direction as chunk 0, but twice as long: cosine similarity is still 1.0
    best = search(collection, query_embedding=[2.0, 0.0, 0.0], top_k=1)[0]

    assert best.id == "guide.md::0"
    assert math.isclose(best.similarity, 1.0, abs_tol=1e-6)


def test_rebuilding_twice_does_not_duplicate_and_drops_old_chunks(tmp_path):
    rebuild_collection(CHUNKS, VECTORS, persist_dir=tmp_path)
    # Second ingest: a document got shorter, so only two chunks remain
    collection = rebuild_collection(CHUNKS[:2], VECTORS[:2], persist_dir=tmp_path)

    assert collection.count() == 2
    assert collection.get(ids=["guide.md::2"])["ids"] == []  # no leftover chunk


def test_index_survives_reopening(tmp_path):
    rebuild_collection(CHUNKS, VECTORS, persist_dir=tmp_path)
    reopened = get_collection(persist_dir=tmp_path)  # a fresh client, as after a restart
    assert reopened.count() == 3


def test_missing_index_gives_clear_instruction(tmp_path):
    with pytest.raises(RuntimeError, match="python -m app.ingest"):
        get_collection(persist_dir=tmp_path)


def test_looking_for_a_missing_index_creates_nothing(tmp_path):
    missing_dir = tmp_path / "chroma_db"
    with pytest.raises(RuntimeError, match="python -m app.ingest"):
        get_collection(persist_dir=missing_dir)
    assert not missing_dir.exists()


def test_chunk_and_embedding_counts_must_match(tmp_path):
    with pytest.raises(ValueError):
        rebuild_collection(CHUNKS, VECTORS[:2], persist_dir=tmp_path)


def test_section_neighbours_are_nearby_chunks_of_the_same_section(tmp_path):
    # Chunks 0-5 of one document: 0 is "Intro", 1-5 are one long section "Steps"
    chunks = [make_chunk(i) for i in range(6)] + [make_chunk(3, source="other.md")]
    for chunk in chunks:
        chunk.section = "Intro" if chunk.chunk_index == 0 else "Steps"
    vectors = [[1.0, i / 10, 0.0] for i in range(7)]
    collection = rebuild_collection(chunks, vectors, persist_dir=tmp_path)
    query = [1.0, 0.0, 0.0]
    match = next(c for c in search(collection, query, top_k=7) if c.id == "guide.md::2")

    neighbours = get_section_neighbours(collection, query, match, distance=2)

    # Not 0 (other section), not 5 (too far), nothing from other.md; reading order
    assert [c.id for c in neighbours] == ["guide.md::1", "guide.md::2", "guide.md::3", "guide.md::4"]


def test_damaged_index_gives_clear_instruction(tmp_path):
    (tmp_path / "chroma.sqlite3").write_bytes(b"this is not a database" * 100)
    with pytest.raises(IndexUnreadableError, match="Delete that folder"):
        with clear_chroma_errors(tmp_path):
            get_collection(persist_dir=tmp_path)
