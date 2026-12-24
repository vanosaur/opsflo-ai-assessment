"""
Build the search index from the knowledge base:

    knowledge_base/*.md  ->  load  ->  chunk  ->  embed  ->  store in ChromaDB

Run it once before asking questions, and again whenever the documents change:

    python -m app.ingest
"""

import sys
import time

from app.chunking import chunk_documents
from app.config import CHROMA_DIR, EMBEDDING_MODEL_NAME, KNOWLEDGE_BASE_DIR
from app.document_loader import load_documents
from app.embeddings import EmbeddingModelError, embed_texts
from app.vector_store import IndexUnreadableError, clear_chroma_errors, rebuild_collection


def main() -> int:
    start = time.time()

    try:
        documents = load_documents()
    except (FileNotFoundError, ValueError) as error:
        print(f"Cannot build the index: {error}", file=sys.stderr)
        return 1
    print(f"1. Loaded {len(documents)} documents from {KNOWLEDGE_BASE_DIR.name}/")

    chunks = chunk_documents(documents)
    print(f"2. Split them into {len(chunks)} chunks")

    print(f"3. Embedding the chunks with {EMBEDDING_MODEL_NAME} ...")
    try:
        embeddings = embed_texts([chunk.text for chunk in chunks])
    except EmbeddingModelError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"   Created {len(embeddings)} vectors of {len(embeddings[0])} numbers each")

    try:
        with clear_chroma_errors(CHROMA_DIR):
            stored = rebuild_collection(chunks, embeddings).count()
    except IndexUnreadableError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"4. Stored {stored} chunks in ChromaDB ({CHROMA_DIR.name}/)")

    print(f"\nDone in {time.time() - start:.1f} s. You can now ask questions: python -m app.main")
    return 0


if __name__ == "__main__":
    sys.exit(main())
