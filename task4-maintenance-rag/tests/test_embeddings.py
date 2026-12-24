"""Tests for the embedding step. These use the real model (downloaded on first use)."""

import math

import pytest

from app import embeddings
from app.embeddings import EmbeddingModelError, embed_query, embed_texts


def cosine_similarity(a: list[float], b: list[float]) -> float:
    # Vectors are normalised to length 1, so the dot product is the cosine similarity
    return sum(x * y for x, y in zip(a, b))


def test_each_text_becomes_384_numbers():
    vectors = embed_texts(["The pump seal is leaking.", "The belt is slipping."])
    assert len(vectors) == 2
    assert all(len(vector) == 384 for vector in vectors)


def test_vectors_are_normalised_to_length_one():
    vector = embed_query("Motor bearing is noisy")
    assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0, rel_tol=1e-5)


def test_query_and_batch_embedding_give_the_same_vector():
    text = "How do I calibrate a pressure transmitter?"
    assert all(math.isclose(a, b, abs_tol=1e-5) for a, b in zip(embed_query(text), embed_texts([text])[0]))


def test_similar_meaning_scores_higher_than_unrelated_text():
    question = embed_query("Why is my electric motor running hot?")
    related = embed_query("Common causes of motor overheating")
    unrelated = embed_query("Steps for calibrating a level transmitter")

    assert cosine_similarity(question, related) > cosine_similarity(question, unrelated)


def test_model_that_cannot_be_loaded_gives_clear_error(monkeypatch):
    def no_internet(name):
        raise OSError("We couldn't connect to 'https://huggingface.co'")

    monkeypatch.setattr(embeddings, "SentenceTransformer", no_internet)
    with pytest.raises(EmbeddingModelError, match="check your internet connection"):
        # __wrapped__ skips the cache, which may already hold the real model
        embeddings.get_embedding_model.__wrapped__()
