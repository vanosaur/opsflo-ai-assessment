"""Tests for the RAG pipeline's own logic.

Retrieval is replaced with fixed chunks and the LLM with a fake client, so
these tests check OUR code: the relevance check, the prompt we build and how
we handle replies. Real answers are checked separately with real questions.
"""

import pytest

from app import rag_pipeline
from app.chunking import chunk_documents
from app.config import MAX_QUESTION_LENGTH, RELEVANCE_THRESHOLD
from app.document_loader import load_documents
from app.embeddings import embed_texts
from app.rag_pipeline import (
    NOT_ENOUGH_INFO,
    SYSTEM_PROMPT,
    IncompleteAnswerError,
    RagAnswer,
    answer_question,
    clean_question,
    retrieve,
)
from app.vector_store import RetrievedChunk, rebuild_collection


def make_chunk(number: int, similarity: float) -> RetrievedChunk:
    return RetrievedChunk(
        id=f"pump.md::{number}",
        source="pump.md",
        section=f"Section {number}",
        text=f"Pump Guide > Section {number}\nFact number {number}.",
        similarity=similarity,
    )


@pytest.fixture
def fixed_retrieval(monkeypatch):
    """Make retrieve() return the chunks a test chooses, instead of searching ChromaDB."""

    def use(chunks):
        monkeypatch.setattr(rag_pipeline, "retrieve", lambda question, collection=None: chunks)

    return use


# ---------- Question validation ----------


def test_question_whitespace_is_collapsed():
    assert clean_question("  How do I   fix cavitation?  ") == "How do I fix cavitation?"


@pytest.mark.parametrize("bad_question", ["", "    ", "x" * (MAX_QUESTION_LENGTH + 1)])
def test_empty_or_too_long_question_is_rejected(bad_question):
    with pytest.raises(ValueError):
        clean_question(bad_question)


# ---------- Relevance check (layer 1) ----------


def test_no_relevant_chunks_means_not_enough_info_without_calling_llm(fixed_retrieval, make_fake_client):
    weak = [make_chunk(1, RELEVANCE_THRESHOLD - 0.05), make_chunk(2, 0.05)]
    fixed_retrieval(weak)
    client = make_fake_client("should never be used")

    result = answer_question("Who won the World Cup?", client=client)

    assert result.answer == NOT_ENOUGH_INFO
    assert result.is_not_enough_info
    assert result.used_llm is False
    assert client.requests == []  # the LLM was never called
    assert result.retrieved_chunks == weak  # still available to show the user


def test_only_chunks_above_the_threshold_are_sent_to_the_llm(fixed_retrieval, make_fake_client):
    fixed_retrieval([make_chunk(1, 0.70), make_chunk(2, 0.40), make_chunk(3, RELEVANCE_THRESHOLD - 0.01)])
    client = make_fake_client("Clean the strainer [1].")

    result = answer_question("How do I fix cavitation?", client=client)

    prompt = client.requests[0]["messages"][1]["content"]
    assert "[1] (source: pump.md, section: Section 1)" in prompt
    assert "[2] (source: pump.md, section: Section 2)" in prompt
    assert "Fact number 3" not in prompt  # below the threshold, not sent
    assert [c.id for c in result.context_chunks] == ["pump.md::1", "pump.md::2"]
    assert len(result.retrieved_chunks) == 3


# ---------- Grounded generation (layer 2) ----------


def test_prompt_contains_grounding_rules_and_the_question(fixed_retrieval, make_fake_client):
    fixed_retrieval([make_chunk(1, 0.70)])
    client = make_fake_client("Answer [1].")

    answer_question("How do I fix cavitation?", client=client)

    request = client.requests[0]
    assert request["messages"][0]["content"] == SYSTEM_PROMPT
    assert NOT_ENOUGH_INFO in SYSTEM_PROMPT
    assert "Use only information stated in the context" in SYSTEM_PROMPT
    assert "<question>\nHow do I fix cavitation?\n</question>" in request["messages"][1]["content"]
    assert request["temperature"] == 0


def test_llm_answer_is_returned_with_its_sources(fixed_retrieval, make_fake_client):
    fixed_retrieval([make_chunk(1, 0.70)])

    result = answer_question("How do I fix cavitation?", client=make_fake_client("Clean the strainer [1]."))

    assert result.answer == "Clean the strainer [1]."
    assert result.used_llm is True
    assert not result.is_not_enough_info
    assert result.context_chunks[0].source == "pump.md"


def test_llm_refusal_is_recognised(fixed_retrieval, make_fake_client):
    fixed_retrieval([make_chunk(1, 0.40)])

    result = answer_question("What is the pump warranty?", client=make_fake_client(NOT_ENOUGH_INFO))

    assert result.used_llm is True  # the LLM decided, not the threshold
    assert result.is_not_enough_info


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Clean the strainer【1】.", "Clean the strainer[1]."),
        ("See 【2†L4-L9】 and 【 3 】", "See [2] and [3]"),
        ("Two sources 【1, 2】.", "Two sources [1][2]."),
        ("Already fine [1][2].", "Already fine [1][2]."),
        ("No citations here.", "No citations here."),
    ],
)
def test_full_width_citations_are_rewritten(raw, expected):
    assert rag_pipeline.normalize_citations(raw) == expected


def test_answer_citations_are_normalised(fixed_retrieval, make_fake_client):
    fixed_retrieval([make_chunk(1, 0.70)])
    result = answer_question("How do I fix cavitation?", client=make_fake_client("Clean it【1】."))
    assert result.answer == "Clean it[1]."


def test_empty_llm_reply_raises_clear_error(fixed_retrieval, make_fake_client):
    fixed_retrieval([make_chunk(1, 0.70)])
    with pytest.raises(RuntimeError, match="empty answer"):
        answer_question("How do I fix cavitation?", client=make_fake_client(""))


def test_missing_api_key_gives_clear_error(fixed_retrieval, monkeypatch):
    fixed_retrieval([make_chunk(1, 0.70)])
    monkeypatch.setattr(rag_pipeline, "GROQ_API_KEY", "")
    with pytest.raises(rag_pipeline.RagConfigError, match="GROQ_API_KEY"):
        answer_question("How do I fix cavitation?")


def test_cut_off_answer_is_not_shown_as_complete(fixed_retrieval, make_fake_client):
    fixed_retrieval([make_chunk(1, 0.70)])
    client = make_fake_client("1. Isolate the pump. 2. Then", finish_reason="length")
    with pytest.raises(IncompleteAnswerError, match="cut off"):
        answer_question("How do I fix cavitation?", client=client)


@pytest.mark.parametrize(
    "reply, is_refusal",
    [
        (NOT_ENOUGH_INFO + " [1]", True),
        (f"**{NOT_ENOUGH_INFO}**", True),
        (NOT_ENOUGH_INFO.replace("does not", "doesn\u2019t"), True),
        # More than a refusal: must not be counted as a clean one
        (NOT_ENOUGH_INFO + " However, the usual warranty is two years.", False),
        ("Clean the strainer [1]. The knowledge base does not cover part numbers.", False),
    ],
)
def test_refusals_are_recognised_despite_small_differences(reply, is_refusal):
    assert RagAnswer("Q?", reply, [], [], used_llm=True).is_not_enough_info is is_refusal


def test_citations_of_chunks_that_were_not_sent_are_found():
    chunks = [make_chunk(1, 0.7), make_chunk(2, 0.6)]
    answer = "Clean it [1]. Open the valve [2, 7]. Call them [3]."
    assert RagAnswer("Q?", answer, chunks, chunks, used_llm=True).invalid_citations == [3, 7]


# ---------- Complete sections, with the real knowledge base and embedding model ----------


@pytest.fixture(scope="module")
def real_collection(tmp_path_factory):
    """The real documents, indexed in a temporary folder."""
    chunks = chunk_documents(load_documents())
    vectors = embed_texts([chunk.text for chunk in chunks])
    return rebuild_collection(chunks, vectors, persist_dir=tmp_path_factory.mktemp("index"))


@pytest.mark.parametrize(
    "question", ["What are the steps of the lockout/tagout procedure?", "How do I lock out a machine?"]
)
def test_lockout_question_gets_the_whole_procedure(real_collection, make_fake_client, question):
    # The final "verify" step is in a second chunk that is not in the top 3 by itself
    client = make_fake_client("Answer [1].")

    result = answer_question(question, client=client, collection=real_collection)

    prompt = client.requests[0]["messages"][1]["content"]
    assert "1. Prepare: identify all energy sources" in prompt
    assert "test for absence of voltage" in prompt
    assert "Work may begin only after verification." in prompt
    # Numbers in the prompt and on screen must refer to the same chunks
    assert result.retrieved_chunks[: len(result.context_chunks)] == result.context_chunks
    assert len({chunk.id for chunk in result.retrieved_chunks}) == len(result.retrieved_chunks)


def test_unrelated_question_does_not_pull_in_sections(real_collection):
    chunks = retrieve("Who won the 2022 FIFA World Cup?", real_collection)
    assert len(chunks) == 3
    assert not any(chunk.from_same_section for chunk in chunks)
