"""
Step 4 of indexing (and the search step of answering): store chunks in
ChromaDB and find the ones closest to a question.

For every chunk ChromaDB keeps its ID, its embedding vector, its text and
metadata (source file, section, chunk number). Everything is saved in the
chroma_db/ folder, so the index survives restarts.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from chromadb.errors import ChromaError

from app.chunking import Chunk
from app.config import CHROMA_DIR, COLLECTION_NAME, SECTION_NEIGHBOURS


@dataclass
class RetrievedChunk:
    id: str
    source: str
    section: str
    text: str
    similarity: float  # cosine similarity: 1.0 = same meaning, about 0 = unrelated
    chunk_index: int = 0  # position within its document
    from_same_section: bool = False  # True if added by get_section_neighbours(), not by the search


class IndexUnreadableError(RuntimeError):
    """Raised when ChromaDB cannot read or write its files in chroma_db/."""


@contextmanager
def clear_chroma_errors(persist_dir: Path) -> Iterator[None]:
    """Turn ChromaDB's internal errors into a message that says what to do."""
    try:
        yield
    except ChromaError as error:
        raise IndexUnreadableError(
            f"The search index in {persist_dir} could not be used: {error}\n"
            "Delete that folder and rebuild it with: python -m app.ingest"
        ) from error


def get_client(persist_dir: Path = CHROMA_DIR) -> ClientAPI:
    # A PersistentClient saves to disk. Telemetry off: no usage data is sent anywhere.
    return chromadb.PersistentClient(
        path=str(persist_dir), settings=Settings(anonymized_telemetry=False)
    )


def rebuild_collection(
    chunks: list[Chunk], embeddings: list[list[float]], persist_dir: Path = CHROMA_DIR
) -> Collection:
    """Replace the whole collection with these chunks.

    Rebuilding from scratch on every ingest is the simplest way to keep the
    index exactly in sync with the documents: no duplicates, and no leftover
    chunks from text that was deleted. For 39 chunks it takes about a second.
    """
    if len(chunks) != len(embeddings):
        raise ValueError("Every chunk needs exactly one embedding")

    client = get_client(persist_dir)
    if COLLECTION_NAME in [collection.name for collection in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        # Compare vectors by cosine similarity (direction = meaning)
        configuration={"hnsw": {"space": "cosine"}},
        # No built-in embedder: every vector must come from our own model,
        # so Chroma can never silently embed text with a different one
        embedding_function=None,
    )
    collection.add(
        ids=[chunk.id for chunk in chunks],
        embeddings=embeddings,
        documents=[chunk.text for chunk in chunks],
        metadatas=[
            {"source": chunk.source, "section": chunk.section, "chunk_index": chunk.chunk_index}
            for chunk in chunks
        ],
    )
    return collection


def get_collection(persist_dir: Path = CHROMA_DIR) -> Collection:
    """Open the existing collection, with a clear message if ingest was never run."""
    not_indexed = RuntimeError("The knowledge base has not been indexed yet. Run: python -m app.ingest")

    # Check the folder first: creating a client would make an empty database
    # folder as a side effect, just by looking for the index.
    if not persist_dir.exists():
        raise not_indexed
    client = get_client(persist_dir)
    if COLLECTION_NAME not in [collection.name for collection in client.list_collections()]:
        raise not_indexed
    return client.get_collection(COLLECTION_NAME, embedding_function=None)


def search(
    collection: Collection, query_embedding: list[float], top_k: int, where: dict | None = None
) -> list[RetrievedChunk]:
    """Return the `top_k` chunks most similar to the query, most similar first.

    `where` is an optional ChromaDB metadata filter.
    """
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    # Chroma returns one result list per query; we sent one query, so take [0]
    return [
        RetrievedChunk(
            id=chunk_id,
            source=metadata["source"],
            section=metadata["section"],
            text=text,
            similarity=1 - distance,  # Chroma's cosine distance = 1 - cosine similarity
            chunk_index=metadata["chunk_index"],
        )
        for chunk_id, text, metadata, distance in zip(
            results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]


def get_section_neighbours(
    collection: Collection,
    query_embedding: list[float],
    chunk: RetrievedChunk,
    distance: int = SECTION_NEIGHBOURS,
) -> list[RetrievedChunk]:
    """Return the chunks around `chunk` in the same section, itself included, in reading order."""
    neighbours = search(
        collection,
        query_embedding,
        top_k=2 * distance + 1,
        where={
            "$and": [
                {"source": chunk.source},
                {"section": chunk.section},
                {"chunk_index": {"$gte": chunk.chunk_index - distance}},
                {"chunk_index": {"$lte": chunk.chunk_index + distance}},
            ]
        },
    )
    return sorted(neighbours, key=lambda neighbour: neighbour.chunk_index)
