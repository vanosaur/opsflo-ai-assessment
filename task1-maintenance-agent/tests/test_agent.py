"""Tests for the full workflow, using a fake LLM client and a temporary database."""

import groq
import pytest
from pydantic import ValidationError

from app.agent import (
    MAX_ATTEMPTS,
    ClassificationFailedError,
    ComplaintNotSavedError,
    process_complaint,
)
from app.database import get_complaints

VALID_REPLY = (
    '{"category": "Mechanical", "priority": "Medium", '
    '"reasoning": "Grinding noise points to gearbox wear."}'
)
INVALID_REPLY = '{"category": "Hydraulic", "priority": "High", "reasoning": "Oil leak."}'


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "data" / "test_complaints.db"


def test_valid_answer_is_saved_and_returned(make_fake_client, db_path):
    client = make_fake_client(VALID_REPLY)

    record = process_complaint("Gearbox on Mixer 4 is grinding", client=client, db_path=db_path)

    assert (record.category, record.priority) == ("Mechanical", "Medium")
    assert record.complaint == "Gearbox on Mixer 4 is grinding"
    assert len(client.requests) == 1
    assert get_complaints(db_path=db_path) == [record]  # exactly what was returned


def test_invalid_answer_is_retried_with_the_error_message(make_fake_client, db_path):
    client = make_fake_client(INVALID_REPLY, VALID_REPLY)

    record = process_complaint("Gearbox on Mixer 4 is grinding", client=client, db_path=db_path)

    assert record.category == "Mechanical"
    assert len(client.requests) == 2
    retry_messages = client.requests[1]["messages"]
    assert "Input should be 'Electrical', 'Mechanical', 'Sensor' or 'Unknown'" in (
        retry_messages[-1]["content"]
    )
    assert len(get_complaints(db_path=db_path)) == 1


def test_nothing_is_saved_when_every_attempt_fails(make_fake_client, db_path):
    client = make_fake_client(*[INVALID_REPLY] * MAX_ATTEMPTS)

    with pytest.raises(ClassificationFailedError, match="no valid answer"):
        process_complaint("Hydraulic oil leaking from press", client=client, db_path=db_path)

    assert len(client.requests) == MAX_ATTEMPTS  # gave up, did not keep retrying
    assert get_complaints(db_path=db_path) == []


@pytest.mark.parametrize("bad_text", ["", "   ", "ok"])
def test_invalid_input_is_rejected_before_calling_the_llm(make_fake_client, db_path, bad_text):
    client = make_fake_client(VALID_REPLY)

    with pytest.raises(ValidationError):
        process_complaint(bad_text, client=client, db_path=db_path)

    assert client.requests == []  # no LLM call was spent on bad input
    assert get_complaints(db_path=db_path) == []


def test_input_is_cleaned_before_it_is_classified_and_stored(make_fake_client, db_path):
    client = make_fake_client(VALID_REPLY)

    record = process_complaint("   Gearbox is grinding   ", client=client, db_path=db_path)

    assert record.complaint == "Gearbox is grinding"
    assert "<complaint>\nGearbox is grinding\n</complaint>" in (
        client.requests[0]["messages"][1]["content"]
    )


def test_reply_rejected_by_groq_itself_is_retried(make_fake_client, api_error, db_path):
    rejected = api_error(groq.BadRequestError, 400, code="json_validate_failed")
    client = make_fake_client(rejected, VALID_REPLY)

    record = process_complaint("Gearbox is grinding", client=client, db_path=db_path)

    assert record.category == "Mechanical"
    assert len(client.requests) == 2


def test_other_bad_requests_are_not_retried(make_fake_client, api_error, db_path):
    client = make_fake_client(api_error(groq.BadRequestError, 400), VALID_REPLY)

    with pytest.raises(groq.BadRequestError):
        process_complaint("Gearbox is grinding", client=client, db_path=db_path)

    assert len(client.requests) == 1


def test_database_failure_keeps_the_classified_record(make_fake_client, tmp_path):
    # A folder where the database file should be: SQLite cannot open it
    with pytest.raises(ComplaintNotSavedError) as caught:
        process_complaint("Gearbox is grinding", client=make_fake_client(VALID_REPLY), db_path=tmp_path)

    assert caught.value.record.category == "Mechanical"
