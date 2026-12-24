"""Tests for the command-line interface and the sample complaints file."""

import sqlite3
import sys

import groq
import pytest

from app import main
from app.agent import ComplaintNotSavedError
from app.main import build_parser, load_samples
from app.schemas import CATEGORIES, PRIORITIES, ComplaintInput, ComplaintRecord

# ---------- sample_complaints.json ----------


def test_sample_file_loads_and_labels_are_valid():
    # load_samples() validates every expected label against the allowed values
    assert len(load_samples()) >= 12


def test_samples_cover_every_category_and_every_priority():
    samples = load_samples()
    assert {s.expected.category for s in samples} == set(CATEGORIES)
    assert {s.expected.priority for s in samples} == set(PRIORITIES)


@pytest.mark.parametrize("category", ["Electrical", "Mechanical", "Sensor"])
def test_main_categories_have_samples_at_all_three_priorities(category):
    priorities = {s.expected.priority for s in load_samples() if s.expected.category == category}
    assert priorities == set(PRIORITIES)


def test_every_sample_is_a_valid_complaint():
    for sample in load_samples():
        ComplaintInput(text=sample.complaint)  # raises if empty, too short or too long


def test_accepted_alternatives_differ_from_the_expected_label():
    for sample in load_samples():
        assert sample.expected not in sample.also_acceptable


# ---------- Command-line arguments ----------


def test_classify_text_is_optional():
    assert build_parser().parse_args(["classify"]).complaint is None
    assert build_parser().parse_args(["classify", "Pump leaking"]).complaint == "Pump leaking"


def test_list_rejects_values_outside_the_allowed_lists():
    with pytest.raises(SystemExit):  # argparse prints an error and exits
        build_parser().parse_args(["list", "--category", "Hydraulic"])


# ---------- Failures: a clear message and exit code, never a traceback ----------

RECORD = ComplaintRecord(
    complaint="Pump leaking", category="Mechanical", priority="Medium", reasoning="r", llm_model="m"
)


def run_cli(monkeypatch, *arguments) -> int:
    monkeypatch.setattr(sys, "argv", ["app.main", *arguments])
    return main.main()


def use_outcomes(monkeypatch, *outcomes) -> list[str]:
    """Replace the workflow: each call returns or raises the next outcome (the last
    one repeats). Returns the list of complaints that were processed."""
    processed = []

    def fake_process(complaint_text):
        processed.append(complaint_text)
        outcome = outcomes[min(len(processed), len(outcomes)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(main, "process_complaint", fake_process)
    return processed


def test_unsaved_result_is_shown_but_not_on_stdout(monkeypatch, capsys):
    error = ComplaintNotSavedError(RECORD, sqlite3.OperationalError("database is locked"))
    use_outcomes(monkeypatch, error)

    assert run_cli(monkeypatch, "classify", "Pump leaking") == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "database is locked" in output.err and RECORD.id in output.err


def test_list_reports_a_database_error(monkeypatch, capsys):
    def broken(**filters):
        raise sqlite3.DatabaseError("file is not a database")

    monkeypatch.setattr(main, "get_complaints", broken)
    assert run_cli(monkeypatch, "list") == 1
    assert "Database error: file is not a database" in capsys.readouterr().err


def test_interactive_mode_continues_after_an_api_error(monkeypatch, capsys, api_error):
    processed = use_outcomes(monkeypatch, api_error(groq.InternalServerError, 500), RECORD)
    typed = iter(["Pump one leaks", "Pump two leaks", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))

    assert run_cli(monkeypatch, "classify") == 0
    assert processed == ["Pump one leaks", "Pump two leaks"]
    output = capsys.readouterr()
    assert "Groq API error" in output.err and RECORD.id in output.out


def test_samples_continue_after_a_temporary_api_error(monkeypatch, capsys, api_error):
    processed = use_outcomes(monkeypatch, api_error(groq.InternalServerError, 500), RECORD)

    assert run_cli(monkeypatch, "samples") == 1  # one sample failed
    assert len(processed) == len(load_samples())
    assert "1 failed" in capsys.readouterr().out


def test_samples_stop_early_at_the_rate_limit(monkeypatch, capsys, api_error):
    processed = use_outcomes(monkeypatch, RECORD, api_error(groq.RateLimitError, 429))

    assert run_cli(monkeypatch, "samples") == 1
    assert len(processed) == 2
    output = capsys.readouterr().out
    assert "Of 2:" in output and f"{len(load_samples()) - 2} sample(s) were not run" in output
