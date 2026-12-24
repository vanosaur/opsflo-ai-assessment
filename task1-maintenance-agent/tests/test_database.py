"""Tests for the SQLite storage. Each test uses its own temporary database file,
so the real data/complaints.db is never touched."""

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from app.config import DATABASE_PATH
from app.database import get_complaints, open_database, save_complaint
from app.schemas import ComplaintRecord


def make_record(**overrides) -> ComplaintRecord:
    fields = {
        "complaint": "Sparks from the control panel on Line 2",
        "category": "Electrical",
        "priority": "High",
        "reasoning": "Visible sparks point to an electrical fault and a fire risk.",
        "llm_model": "test-model",
    }
    fields.update(overrides)
    return ComplaintRecord(**fields)


@pytest.fixture
def db_path(tmp_path):
    """A database file inside a temporary folder that pytest cleans up."""
    return tmp_path / "data" / "test_complaints.db"


def test_real_database_path_does_not_depend_on_current_folder():
    assert DATABASE_PATH.is_absolute()
    assert DATABASE_PATH.parent.name == "data"


def test_data_folder_is_created_automatically(db_path):
    assert not db_path.parent.exists()
    save_complaint(make_record(), db_path=db_path)
    assert db_path.exists()


def test_saved_record_reads_back_unchanged(db_path):
    record = make_record()
    save_complaint(record, db_path=db_path)
    assert get_complaints(db_path=db_path) == [record]


def test_records_persist_across_separate_connections(db_path):
    save_complaint(make_record(), db_path=db_path)  # connection 1, closed afterwards
    save_complaint(make_record(), db_path=db_path)  # connection 2
    assert len(get_complaints(db_path=db_path)) == 2  # connection 3 sees both


def test_filters_by_category_and_priority(db_path):
    save_complaint(make_record(category="Electrical", priority="High"), db_path=db_path)
    save_complaint(make_record(category="Mechanical", priority="High"), db_path=db_path)
    save_complaint(make_record(category="Mechanical", priority="Low"), db_path=db_path)

    assert len(get_complaints(category="Mechanical", db_path=db_path)) == 2
    assert len(get_complaints(priority="High", db_path=db_path)) == 2
    both_filters = get_complaints(category="Mechanical", priority="Low", db_path=db_path)
    assert [(r.category, r.priority) for r in both_filters] == [("Mechanical", "Low")]


def test_results_are_newest_first(db_path):
    now = datetime.now(timezone.utc)
    older = make_record(created_at=now - timedelta(hours=1))
    newer = make_record(created_at=now)
    save_complaint(older, db_path=db_path)
    save_complaint(newer, db_path=db_path)

    assert [r.id for r in get_complaints(db_path=db_path)] == [newer.id, older.id]


def test_invalid_filter_value_raises_clear_error(db_path):
    with pytest.raises(ValueError, match="Unknown category"):
        get_complaints(category="Hydraulic", db_path=db_path)


def test_check_constraint_blocks_invalid_category_even_without_pydantic(db_path):
    # Skip Pydantic on purpose and write raw SQL, the way a buggy caller might
    with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
        with open_database(db_path) as connection:
            connection.execute(
                "INSERT INTO complaints VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("id-1", "Oil leak", "Hydraulic", "High", "r", "m", "2026-01-01T00:00:00+00:00"),
            )
    # And nothing was saved
    assert get_complaints(db_path=db_path) == []


def test_duplicate_id_is_rejected(db_path):
    record = make_record()
    save_complaint(record, db_path=db_path)
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE constraint failed"):
        save_complaint(record, db_path=db_path)


def test_text_with_quotes_and_sql_is_stored_safely(db_path):
    tricky = make_record(complaint="Operator said \"it's broken\"; DROP TABLE complaints; --")
    save_complaint(tricky, db_path=db_path)
    assert get_complaints(db_path=db_path)[0].complaint == tricky.complaint
