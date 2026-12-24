"""
Command-line interface for the maintenance agent.

Run from the task1-maintenance-agent folder, with the virtual environment active:

    python -m app.main classify "Sparks from the control panel on Line 2"
    python -m app.main classify          # type several complaints, one by one
    python -m app.main samples           # classify every sample complaint
    python -m app.main list              # show stored complaints, newest first
    python -m app.main list --category Electrical --priority High

This file only reads input and prints output. The workflow lives in agent.py.
"""

import argparse
import json
import logging
import sqlite3
import sys
import textwrap
from pathlib import Path

import groq
from pydantic import BaseModel, ValidationError

from app.agent import (
    ClassificationFailedError,
    ComplaintNotSavedError,
    process_complaint,
    summarize_validation_error,
)
from app.classifier import ClassifierConfigError
from app.config import TASK_DIR
from app.database import get_complaints
from app.schemas import CATEGORIES, PRIORITIES, Category, Priority

SAMPLES_PATH = TASK_DIR / "sample_complaints.json"

# Groq errors that would hit every following request too, so `samples` stops early
REPEATING_API_ERRORS = (
    groq.AuthenticationError,
    groq.PermissionDeniedError,
    groq.NotFoundError,  # for example a retired model
    groq.RateLimitError,
)


# ---------- Sample complaints ----------


class ExpectedResult(BaseModel):
    category: Category
    priority: Priority

    def label(self) -> str:
        return f"{self.category}/{self.priority}"


class SampleComplaint(BaseModel):
    """One entry in sample_complaints.json. Loading the file through this model
    catches typos in the expected labels (for example "Electric")."""

    complaint: str
    expected: ExpectedResult
    also_acceptable: list[ExpectedResult] = []
    note: str = ""


def load_samples(path: Path = SAMPLES_PATH) -> list[SampleComplaint]:
    with open(path, encoding="utf-8") as file:
        return [SampleComplaint(**item) for item in json.load(file)]


# ---------- Commands ----------


def classify_one(complaint_text: str) -> bool:
    """Classify, store and print one complaint. Returns True if it was saved."""
    try:
        record = process_complaint(complaint_text)
    except ValidationError as error:
        print(f"Invalid complaint ({summarize_validation_error(error)}). Nothing was saved.",
              file=sys.stderr)
        return False
    except ClassificationFailedError as error:
        print(f"{error} Nothing was saved.", file=sys.stderr)
        return False
    except ComplaintNotSavedError as error:
        # Show the result anyway, on stderr: stdout is only for saved records
        print(f"{error}\nUnsaved result:\n{error.record.model_dump_json(indent=2)}", file=sys.stderr)
        return False
    except groq.APIError as error:
        print(f"Groq API error: {error}. Nothing was saved.", file=sys.stderr)
        return False

    print(record.model_dump_json(indent=2))  # the structured JSON result
    return True


def interactive_mode() -> None:
    print("Type a maintenance complaint and press Enter. Press Enter on an empty line to quit.")
    while True:
        try:
            complaint_text = input("\nComplaint> ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+D / Ctrl+C
            print()
            break
        if not complaint_text:
            break
        classify_one(complaint_text)


def run_samples() -> bool:
    """Classify every sample. Returns True if all of them were classified and saved."""
    samples = load_samples()
    print(f"Classifying {len(samples)} sample complaints with the LLM and saving them...\n")
    print(f"{'#':>2}  {'RESULT':19} {'CHECK':12} COMPLAINT")

    counts = {"match": 0, "acceptable": 0, "different": 0, "failed": 0}
    for number, sample in enumerate(samples, start=1):
        try:
            record = process_complaint(sample.complaint)
        except (ClassificationFailedError, ComplaintNotSavedError, groq.APIError) as error:
            counts["failed"] += 1
            print(f"{number:>2}  {'FAILED':19} {'':12} {error}")
            if isinstance(error, (ComplaintNotSavedError, *REPEATING_API_ERRORS)):
                print("Stopping early: the remaining samples would fail for the same reason.")
                break
            continue

        result = f"{record.category}/{record.priority}"
        if result == sample.expected.label():
            check = "match"
        elif result in {alternative.label() for alternative in sample.also_acceptable}:
            check = "acceptable"
        else:
            check = "different"
        counts[check] += 1

        line = f"{number:>2}  {result:19} {check:12} {textwrap.shorten(sample.complaint, 55)}"
        if check == "different":
            line += f"  (expected {sample.expected.label()})"
        print(line)

    print(
        f"\nOf {sum(counts.values())}: {counts['match']} matched the expected label, "
        f"{counts['acceptable']} gave an accepted alternative, "
        f"{counts['different']} differed, {counts['failed']} failed."
    )
    print("Expected labels are our own judgement on a small hand-written set, not a benchmark.")
    if sum(counts.values()) < len(samples):
        print(f"{len(samples) - sum(counts.values())} sample(s) were not run.")
    return counts["failed"] == 0


def list_complaints(category: str | None, priority: str | None) -> None:
    records = get_complaints(category=category, priority=priority)
    if not records:
        print("No stored complaints match.")
        return

    print(f"{'CREATED (local time)':20} {'ID':8} {'CATEGORY':10} {'PRIORITY':8} COMPLAINT")
    for record in records:
        # Stored in UTC; converted to this computer's time zone only for display
        created = record.created_at.astimezone().strftime("%Y-%m-%d %H:%M:%S")
        print(f"{created:20} {record.id[:8]:8} {record.category:10} {record.priority:8} "
              f"{textwrap.shorten(record.complaint, 60)}")
    print(f"\n{len(records)} complaint(s)")


# ---------- Entry point ----------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.main",
        description="Classify industrial maintenance complaints with an LLM and store them in SQLite.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    classify_parser = commands.add_parser(
        "classify", help="classify a complaint (leave out the text to type several)"
    )
    classify_parser.add_argument("complaint", nargs="?", help="the complaint, in quotes")

    commands.add_parser("samples", help="classify every complaint in sample_complaints.json")

    list_parser = commands.add_parser("list", help="show stored complaints, newest first")
    list_parser.add_argument("--category", choices=CATEGORIES)
    list_parser.add_argument("--priority", choices=PRIORITIES)

    return parser


def main() -> int:
    # Show retry warnings from agent.py, but not the libraries' routine messages
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()

    try:
        if args.command == "classify":
            if args.complaint is None:
                interactive_mode()
                return 0
            return 0 if classify_one(args.complaint) else 1
        if args.command == "samples":
            return 0 if run_samples() else 1
        if args.command == "list":
            list_complaints(args.category, args.priority)
    except ClassifierConfigError as error:
        print(f"Setup problem: {error}", file=sys.stderr)
        return 1
    except (sqlite3.Error, OSError) as error:
        print(f"Database error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
