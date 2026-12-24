"""
SQLite storage for classified complaints.

SQLite keeps the whole database in one file (data/complaints.db), so records
survive between runs and there is no database server to install. Python's
built-in sqlite3 module is all we need.
"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.config import DATABASE_PATH
from app.schemas import CATEGORIES, PRIORITIES, ComplaintRecord


def _sql_values(values: tuple[str, ...]) -> str:
    """Turn ('Low', 'High') into the text "'Low', 'High'" for a CHECK constraint."""
    return ", ".join(f"'{value}'" for value in values)


# The CHECK constraints are a second guard after Pydantic: even if a bug skipped
# validation, SQLite itself would refuse an invalid category or priority.
# (? placeholders are not allowed inside CREATE TABLE, so the allowed values are
# written in as text. They come from our own constants, never from user input.)
CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS complaints (
    id          TEXT PRIMARY KEY,
    complaint   TEXT NOT NULL,
    category    TEXT NOT NULL CHECK (category IN ({_sql_values(CATEGORIES)})),
    priority    TEXT NOT NULL CHECK (priority IN ({_sql_values(PRIORITIES)})),
    reasoning   TEXT NOT NULL,
    llm_model   TEXT NOT NULL,
    created_at  TEXT NOT NULL
)
"""

COLUMNS = "id, complaint, category, priority, reasoning, llm_model, created_at"


@contextmanager
def open_database(db_path: Path = DATABASE_PATH) -> Iterator[sqlite3.Connection]:
    """Open the database, make sure the table exists, and always close it.

    Note: sqlite3's own `with connection:` block commits but does NOT close
    the connection, so we close it ourselves in `finally`.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)  # creates data/ on first use
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row  # read columns by name: row["category"]
    try:
        connection.execute(CREATE_TABLE_SQL)
        yield connection
        connection.commit()  # only reached if no error happened
    finally:
        connection.close()


def save_complaint(record: ComplaintRecord, db_path: Path = DATABASE_PATH) -> None:
    """Insert one classified complaint."""
    # The ? placeholders make sqlite3 insert values safely (no SQL injection),
    # even if the complaint text contains quotes or SQL keywords.
    with open_database(db_path) as connection:
        connection.execute(
            f"INSERT INTO complaints ({COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                record.id,
                record.complaint,
                record.category,
                record.priority,
                record.reasoning,
                record.llm_model,
                # Always include microseconds so timestamps sort correctly as text
                record.created_at.isoformat(timespec="microseconds"),
            ),
        )


def get_complaints(
    category: str | None = None,
    priority: str | None = None,
    db_path: Path = DATABASE_PATH,
) -> list[ComplaintRecord]:
    """Return stored complaints, newest first, optionally filtered."""
    if category is not None and category not in CATEGORIES:
        raise ValueError(f"Unknown category {category!r}. Choose from: {', '.join(CATEGORIES)}")
    if priority is not None and priority not in PRIORITIES:
        raise ValueError(f"Unknown priority {priority!r}. Choose from: {', '.join(PRIORITIES)}")

    query = f"SELECT {COLUMNS} FROM complaints"
    conditions, parameters = [], []
    if category is not None:
        conditions.append("category = ?")
        parameters.append(category)
    if priority is not None:
        conditions.append("priority = ?")
        parameters.append(priority)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY created_at DESC"  # ISO-8601 UTC text sorts in time order

    with open_database(db_path) as connection:
        rows = connection.execute(query, parameters).fetchall()

    # Turning rows back into ComplaintRecord validates the data on the way out too
    return [ComplaintRecord(**dict(row)) for row in rows]
