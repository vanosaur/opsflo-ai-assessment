"""
Step 3 of indexing (and of answering): turn text into embedding vectors.

An embedding is a list of numbers (384 for this model) that represents the
meaning of a text. Texts with similar meaning get vectors pointing in similar
directions, so we can find relevant chunks by comparing vectors instead of
matching exact keywords: "motor running hot" can match "motor overheating".

The SAME model must embed both the document chunks and the user's question;
vectors from different models cannot be compared.
"""

import os
from functools import lru_cache

# Hide the model-loading progress bar and the Hugging Face "unauthenticated
# requests" notice (the model is public; a token only raises download limits).
# Real errors are still shown. These must be set before the import below.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from sentence_transformers import SentenceTransformer  # noqa: E402 (needs the settings above)

from app.config import EMBEDDING_MODEL_NAME  # noqa: E402


class EmbeddingModelError(RuntimeError):
    """Raised when the embedding model cannot be loaded, usually a failed download."""


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load the model once and reuse it; loading takes a few seconds.

    The first run downloads it (about 90 MB) into the Hugging Face cache in
    your home folder; later runs load it from there.
    """
    try:
        return SentenceTransformer(EMBEDDING_MODEL_NAME)
    except (OSError, ValueError) as error:
        raise EmbeddingModelError(
            f"Could not load the embedding model {EMBEDDING_MODEL_NAME}. The first run "
            f"downloads it (about 90 MB), so check your internet connection.\nDetails: {error}"
        ) from error


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed many texts in one batch (used for the document chunks)."""
    vectors = get_embedding_model().encode(
        texts,
        # Scale every vector to length 1, so similarity depends only on
        # direction (meaning), not on how long the text was
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()  # plain Python lists, the format ChromaDB expects


def embed_query(question: str) -> list[float]:
    """Embed one user question with the same model used for the chunks."""
    return embed_texts([question])[0]
