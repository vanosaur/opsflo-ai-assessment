"""Tests for the Pydantic schemas. No LLM or database is needed for these."""

import json
from uuid import UUID

import pytest
from pydantic import ValidationError

from app.schemas import (
    CATEGORIES,
    MAX_COMPLAINT_LENGTH,
    PRIORITIES,
    ComplaintClassification,
    ComplaintInput,
    ComplaintRecord,
)

# ---------- Allowed values ----------


def test_allowed_values_match_the_assessment():
    assert CATEGORIES == ("Electrical", "Mechanical", "Sensor", "Unknown")
    assert PRIORITIES == ("Low", "Medium", "High")


# ---------- ComplaintInput ----------


def test_input_strips_surrounding_spaces():
    complaint = ComplaintInput(text="   Pump 3 is leaking oil   ")
    assert complaint.text == "Pump 3 is leaking oil"


@pytest.mark.parametrize("bad_text", ["", "      ", "ok"])
def test_input_rejects_empty_or_too_short_text(bad_text):
    with pytest.raises(ValidationError):
        ComplaintInput(text=bad_text)


def test_input_rejects_text_that_is_too_long():
    with pytest.raises(ValidationError):
        ComplaintInput(text="a" * (MAX_COMPLAINT_LENGTH + 1))


# ---------- ComplaintClassification (the LLM's answer) ----------


def test_classification_accepts_valid_values():
    result = ComplaintClassification(
        category="Sensor", priority="Medium", reasoning="The reading is unstable."
    )
    assert result.category == "Sensor"
    assert result.priority == "Medium"


@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("category", "Hydraulic"),   # not one of the four categories
        ("category", "electrical"),  # wrong case: values must match exactly
        ("priority", "Critical"),    # not one of the three priorities
        ("priority", "high"),        # wrong case
    ],
)
def test_classification_rejects_values_outside_the_allowed_lists(field, bad_value):
    data = {"category": "Electrical", "priority": "High", "reasoning": "Test."}
    data[field] = bad_value
    with pytest.raises(ValidationError):
        ComplaintClassification(**data)


def test_classification_rejects_extra_fields():
    with pytest.raises(ValidationError):
        ComplaintClassification(
            category="Mechanical", priority="Low", reasoning="Minor wear.", confidence=0.9
        )


def test_classification_rejects_missing_fields():
    with pytest.raises(ValidationError):
        ComplaintClassification(category="Mechanical", reasoning="No priority given.")


def test_classification_parses_a_json_string():
    # This is how the classifier will read the LLM's raw text reply
    raw_reply = (
        '{"category": "Electrical", "priority": "High", '
        '"reasoning": "Sparks suggest a short circuit."}'
    )
    result = ComplaintClassification.model_validate_json(raw_reply)
    assert result.category == "Electrical"
    assert result.priority == "High"


def test_classification_rejects_broken_json():
    with pytest.raises(ValidationError):
        ComplaintClassification.model_validate_json('{"category": "Electrical", ')


# ---------- ComplaintRecord (what we store and show) ----------


def make_record() -> ComplaintRecord:
    return ComplaintRecord(
        complaint="Conveyor belt is slipping",
        category="Mechanical",
        priority="Medium",
        reasoning="Belt slip points to low tension or wear.",
        llm_model="test-model",
    )


def test_record_generates_unique_ids_and_utc_timestamps():
    first, second = make_record(), make_record()

    assert first.id != second.id
    UUID(first.id)  # raises ValueError if the ID is not a valid UUID
    assert first.created_at.utcoffset().total_seconds() == 0  # timezone-aware UTC


def test_record_json_output_has_the_expected_fields():
    data = json.loads(make_record().model_dump_json())
    assert set(data) == {
        "id", "complaint", "category", "priority", "reasoning", "llm_model", "created_at",
    }
