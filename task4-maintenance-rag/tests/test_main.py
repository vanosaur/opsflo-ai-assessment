"""Tests for the command-line interface and the sample questions file.
None of these call the LLM."""

import sys

import groq
import pytest

from app import main
from app.config import KNOWLEDGE_BASE_DIR
from app.main import build_parser, format_result, load_samples
from app.rag_pipeline import NOT_ENOUGH_INFO, RagAnswer, clean_question, retrieve
from app.vector_store import RetrievedChunk, get_collection


def make_chunk(number: int, similarity: float) -> RetrievedChunk:
    return RetrievedChunk(
        id=f"pump.md::{number}",
        source="pump.md",
        section="Cavitation",
        text=f"Pump Guide > Cavitation\nChunk {number} text about cavitation.",
        similarity=similarity,
    )


# ---------- sample_questions.json ----------


def test_samples_include_answerable_partial_and_unanswerable_questions():
    expected_kinds = {sample.expected for sample in load_samples()}
    assert expected_kinds == {"answer", "partial", "not_enough_info"}


def test_every_sample_question_is_valid():
    for sample in load_samples():
        clean_question(sample.question)  # raises if empty or too long


def test_expected_sources_are_real_documents():
    for sample in load_samples():
        if sample.expected_source:
            assert (KNOWLEDGE_BASE_DIR / sample.expected_source).is_file()


def test_retrieval_finds_the_expected_document_for_answerable_samples():
    # Uses the real index and embedding model, but no LLM
    try:
        get_collection()
    except RuntimeError:
        pytest.skip("Index not built yet: run python -m app.ingest")

    for sample in load_samples():
        if sample.expected_source:
            assert retrieve(sample.question)[0].source == sample.expected_source, sample.question


# ---------- Output formatting (requirement: show the retrieved chunks) ----------


def test_answer_shows_sources_scores_and_chunk_text():
    result = RagAnswer(
        question="How do I fix cavitation?",
        answer="Clean the suction strainer [1].",
        retrieved_chunks=[make_chunk(1, 0.705), make_chunk(2, 0.120)],
        context_chunks=[make_chunk(1, 0.705)],
        used_llm=True,
    )
    output = format_result(result)

    assert "Clean the suction strainer [1]." in output
    assert "[1] 0.705  pump.md > Cavitation  (sent to the LLM)" in output
    assert "[2] 0.120  pump.md > Cavitation  (below threshold, not used)" in output
    assert "Chunk 1 text about cavitation." in output  # the chunk text itself is shown


def test_threshold_refusal_says_the_llm_was_not_called():
    result = RagAnswer(
        question="Who won the World Cup?",
        answer=NOT_ENOUGH_INFO,
        retrieved_chunks=[make_chunk(1, 0.05)],
        context_chunks=[],
        used_llm=False,
    )
    output = format_result(result)

    assert NOT_ENOUGH_INFO in output
    assert "the LLM was not called" in output
    assert "(below threshold, not used)" in output


# ---------- Commands ----------


def test_ask_prints_the_formatted_answer(monkeypatch, capsys):
    canned = RagAnswer("Q?", "A [1].", [make_chunk(1, 0.7)], [make_chunk(1, 0.7)], used_llm=True)
    monkeypatch.setattr(main, "answer_question", lambda question: canned)

    assert main.ask_one("Q?") is True
    assert "A [1]." in capsys.readouterr().out


def test_ask_rejects_an_empty_question(capsys):
    assert main.ask_one("   ") is False
    assert "Invalid question" in capsys.readouterr().err


def test_question_text_is_optional_for_ask():
    assert build_parser().parse_args(["ask"]).question is None
    assert build_parser().parse_args(["ask", "Why?"]).question == "Why?"


def test_answer_warns_about_citations_without_a_source():
    chunk = make_chunk(1, 0.7)
    output = format_result(RagAnswer("Q?", "Use 5 bar [7].", [chunk], [chunk], used_llm=True))
    assert "WARNING: the answer cites [7]" in output


# ---------- Failures: a clear message and exit code, never a traceback ----------


def use_outcomes(monkeypatch, *outcomes) -> list[str]:
    """Replace the pipeline: each call returns or raises the next outcome (the last
    one repeats). Returns the list of questions that were asked."""
    asked = []

    def fake_answer(question):
        asked.append(question)
        outcome = outcomes[min(len(asked), len(outcomes)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(main, "answer_question", fake_answer)
    return asked


ANSWER = RagAnswer("Q?", "A [1].", [make_chunk(1, 0.7)], [make_chunk(1, 0.7)], used_llm=True)


def test_interactive_mode_continues_after_an_api_error(monkeypatch, capsys, api_error):
    asked = use_outcomes(monkeypatch, api_error(groq.InternalServerError, 500), ANSWER)
    typed = iter(["First?", "Second?", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))

    main.interactive_mode()

    assert asked == ["First?", "Second?"]
    output = capsys.readouterr()
    assert "Groq API error" in output.err and "A [1]." in output.out


def test_samples_continue_after_a_temporary_error_but_stop_at_the_rate_limit(
    monkeypatch, capsys, api_error
):
    asked = use_outcomes(
        monkeypatch,
        api_error(groq.InternalServerError, 500),
        ANSWER,
        api_error(groq.RateLimitError, 429),
    )
    monkeypatch.setattr(sys, "argv", ["app.main", "samples"])

    assert main.main() == 1
    assert len(asked) == 3
    output = capsys.readouterr().out
    assert "Groq rate limit reached" in output
    assert f"2 failed with an error; {len(load_samples()) - 3} were not run" in output
