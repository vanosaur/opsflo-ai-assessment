"""
Command-line interface for the maintenance RAG assistant.

Run from the task4-maintenance-rag folder, with the virtual environment active.
Build the index first (once, and again whenever the documents change):

    python -m app.ingest

Then ask questions:

    python -m app.main ask "How do I fix pump cavitation?"
    python -m app.main ask          # type several questions, one by one
    python -m app.main samples      # run every question in sample_questions.json

Every answer is shown together with the retrieved chunks and their sources.
This file only reads input and prints output; the pipeline is in rag_pipeline.py.
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path
from typing import Literal

import groq
from pydantic import BaseModel

from app.config import RELEVANCE_THRESHOLD, TASK_DIR, TOP_K
from app.rag_pipeline import (
    IncompleteAnswerError,
    InvalidQuestionError,
    RagAnswer,
    RagConfigError,
    answer_question,
)

SAMPLES_PATH = TASK_DIR / "sample_questions.json"

# Groq errors that would hit every following request too, so `samples` stops early
REPEATING_API_ERRORS = (
    groq.AuthenticationError,
    groq.PermissionDeniedError,
    groq.NotFoundError,  # for example a retired model
    groq.RateLimitError,
)


def describe_api_error(error: groq.APIError) -> str:
    if isinstance(error, groq.RateLimitError):
        return ("Groq rate limit reached: the free tier allows a limited number of requests "
                f"per day. Try again later.\nDetails: {error}")
    return f"Groq API error: {error}"


# ---------- Sample questions ----------


class SampleQuestion(BaseModel):
    """One entry in sample_questions.json."""

    question: str
    expected: Literal["answer", "partial", "not_enough_info"]
    expected_source: str | None = None  # document the best chunk should come from
    note: str = ""


def load_samples(path: Path = SAMPLES_PATH) -> list[SampleQuestion]:
    with open(path, encoding="utf-8") as file:
        return [SampleQuestion(**item) for item in json.load(file)]


# ---------- Showing results ----------


def format_chunks(result: RagAnswer, show_text: bool = True) -> str:
    """List every retrieved chunk with its score, source and whether it was used."""
    lines = [
        f"Retrieved chunks (top {TOP_K} by cosine similarity, threshold {RELEVANCE_THRESHOLD}).",
        "Citations like [1] in the answer refer to these numbers:",
    ]
    for number, chunk in enumerate(result.retrieved_chunks, start=1):
        if chunk not in result.context_chunks:
            status = "below threshold, not used"
        elif chunk.from_same_section:
            status = "rest of a matching section, sent to the LLM"
        else:
            status = "sent to the LLM"
        lines.append(f"  [{number}] {chunk.similarity:.3f}  {chunk.source} > {chunk.section}  ({status})")
        if show_text:
            body = chunk.text.split("\n", 1)[-1]  # skip the "Title > Section" label line
            lines.append(textwrap.indent(textwrap.fill(body, width=88), "      "))
    return "\n".join(lines)


def format_result(result: RagAnswer) -> str:
    parts = [f"Question: {result.question}", "", "Answer:", textwrap.indent(result.answer, "  ")]
    if not result.used_llm:
        parts.append(
            "  (No chunk scored above the relevance threshold, so the LLM was not called.)"
        )
    if result.invalid_citations:
        numbers = ", ".join(f"[{number}]" for number in result.invalid_citations)
        parts.append(f"  WARNING: the answer cites {numbers}, which matches no chunk sent to the LLM.")
    parts += ["", format_chunks(result)]
    return "\n".join(parts)


# ---------- Commands ----------


def ask_one(question: str) -> bool:
    """Answer and print one question. Returns False if there is no answer to show."""
    try:
        result = answer_question(question)
    except InvalidQuestionError as error:
        print(f"Invalid question: {error}", file=sys.stderr)
        return False
    except IncompleteAnswerError as error:
        print(error, file=sys.stderr)
        return False
    except groq.APIError as error:
        print(describe_api_error(error), file=sys.stderr)
        return False
    print(format_result(result))
    return True


def interactive_mode() -> None:
    print("Ask a maintenance question and press Enter. Press Enter on an empty line to quit.")
    while True:
        try:
            question = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+D / Ctrl+C
            print()
            break
        if not question:
            break
        print()
        ask_one(question)


def run_samples() -> bool:
    """Answer every sample. Returns True if none of them failed with an error."""
    samples = load_samples()
    print(f"Answering {len(samples)} sample questions...\n")

    as_expected = failed = completed = 0
    for number, sample in enumerate(samples, start=1):
        try:
            result = answer_question(sample.question)
        except (IncompleteAnswerError, groq.APIError) as error:
            failed += 1
            message = describe_api_error(error) if isinstance(error, groq.APIError) else str(error)
            print(f"{number:>2}. {sample.question}\n    FAILED: {message}\n")
            if isinstance(error, REPEATING_API_ERRORS):
                print("Stopping early: the remaining questions would fail for the same reason.")
                break
            continue
        completed += 1
        decided_by = "LLM" if result.used_llm else "threshold"
        top = max(result.retrieved_chunks, key=lambda chunk: chunk.similarity)

        if sample.expected == "not_enough_info":
            ok = result.is_not_enough_info
        else:  # "answer" or "partial": must answer, from the expected document
            ok = not result.is_not_enough_info and (
                sample.expected_source is None or top.source == sample.expected_source
            )
        ok = ok and not result.invalid_citations
        as_expected += ok

        print(f"{number:>2}. {sample.question}")
        print(f"    expected: {sample.expected:16} result: "
              f"{'not enough info' if result.is_not_enough_info else 'answered':16} "
              f"decided by: {decided_by:9} -> {'as expected' if ok else 'UNEXPECTED'}")
        print(f"    best chunk: {top.similarity:.3f} {top.source} > {top.section}")
        if not result.is_not_enough_info:
            print(textwrap.indent(textwrap.shorten(result.answer, 300), "    answer: "))
        if result.invalid_citations:
            print(f"    WARNING: cites chunk numbers that were not sent: {result.invalid_citations}")
        if sample.note:
            print(f"    note: {sample.note}")
        print()

    print(f"{as_expected} of {len(samples)} sample questions behaved as expected.")
    if failed:
        print(f"{failed} failed with an error; {len(samples) - completed - failed} were not run.")
    print("Full answers with chunk texts: python -m app.main ask \"<question>\"")
    return failed == 0


# ---------- Entry point ----------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.main",
        description="Answer maintenance questions using only the documents in knowledge_base/.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ask_parser = commands.add_parser("ask", help="ask a question (leave out the text to ask several)")
    ask_parser.add_argument("question", nargs="?", help="the question, in quotes")

    commands.add_parser("samples", help="answer every question in sample_questions.json")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.command == "ask":
            if args.question is None:
                interactive_mode()
                return 0
            return 0 if ask_one(args.question) else 1
        if args.command == "samples":
            return 0 if run_samples() else 1
    except RagConfigError as error:
        print(f"Setup problem: {error}", file=sys.stderr)
        return 1
    except RuntimeError as error:  # missing or unreadable index, or no embedding model
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
