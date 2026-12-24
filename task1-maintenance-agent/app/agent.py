"""
The maintenance agent: runs the full workflow for one complaint.

    complaint text
      -> 1. validate the input          (schemas.ComplaintInput)
      -> 2. classify with the LLM       (classifier.classify_complaint)
            invalid answer? retry once, telling the LLM what was wrong
      -> 3. build the record            (schemas.ComplaintRecord adds ID + timestamp)
      -> 4. save it to SQLite           (database.save_complaint)
      -> 5. return the record           (main.py prints it as JSON)

The LLM makes the judgement calls; this code controls the order of steps and
every side effect. Nothing is saved unless all earlier steps succeed.
"""

import logging
import sqlite3
from pathlib import Path

from groq import BadRequestError, Groq
from pydantic import ValidationError

from app.classifier import classify_complaint
from app.config import DATABASE_PATH, GROQ_MODEL
from app.database import save_complaint
from app.schemas import ComplaintClassification, ComplaintInput, ComplaintRecord

logger = logging.getLogger(__name__)

# First attempt + one retry. Strict schema mode makes invalid answers rare,
# so one retry is enough; more attempts would mostly add waiting time.
# (Network errors and rate limits are retried separately by the Groq client.)
MAX_ATTEMPTS = 2


class ClassificationFailedError(Exception):
    """Raised when the LLM gives no valid answer after every attempt."""


class ComplaintNotSavedError(Exception):
    """Raised when a complaint was classified but the database could not store it.

    It carries the finished record, so the result of the LLM call is not lost.
    """

    def __init__(self, record: ComplaintRecord, reason: Exception):
        super().__init__(f"The complaint was classified but could not be saved: {reason}")
        self.record = record


def is_invalid_json_error(error: BadRequestError) -> bool:
    """True if Groq itself rejected the model's reply for not matching the schema.

    Strict mode should prevent this, but if it happens it is an invalid answer
    (worth a retry), not a problem with our request.
    """
    body = error.body if isinstance(error.body, dict) else {}
    details = body.get("error", body)
    return isinstance(details, dict) and details.get("code") == "json_validate_failed"


def summarize_validation_error(error: ValidationError) -> str:
    """Turn a Pydantic error into one short line we can show the LLM.

    Example: "category: Input should be 'Electrical', 'Mechanical', 'Sensor' or 'Unknown'"
    """
    problems = []
    for item in error.errors():
        field = ".".join(str(part) for part in item["loc"]) or "reply"
        problems.append(f"{field}: {item['msg']}")
    return "; ".join(problems)


def classify_with_retry(
    complaint_text: str, client: Groq | None = None
) -> ComplaintClassification:
    """Ask the LLM for a classification, retrying once if the answer is invalid."""
    previous_error = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return classify_complaint(complaint_text, previous_error=previous_error, client=client)
        except ValidationError as error:
            previous_error = summarize_validation_error(error)
        except BadRequestError as error:
            if not is_invalid_json_error(error):
                raise
            previous_error = "reply: did not match the JSON schema"
        logger.warning(
            "Attempt %d of %d gave an invalid answer: %s", attempt, MAX_ATTEMPTS, previous_error
        )

    raise ClassificationFailedError(
        f"The LLM gave no valid answer after {MAX_ATTEMPTS} attempts. "
        f"Last problem: {previous_error}"
    )


def process_complaint(
    complaint_text: str,
    client: Groq | None = None,
    db_path: Path = DATABASE_PATH,
) -> ComplaintRecord:
    """Run the full workflow for one complaint and return the saved record.

    `client` and `db_path` can be replaced in tests (fake LLM, temporary database).

    Raises:
        pydantic.ValidationError: the complaint text itself is invalid
            (empty, too short or too long). The LLM is not called.
        ClassificationFailedError: the LLM never gave a valid answer. Nothing is saved.
        ComplaintNotSavedError: the database failed. The error carries the record.
        ClassifierConfigError, groq.APIError: setup or network problems, passed on as-is.
    """
    # Step 1: check the input before spending an LLM call on it
    complaint = ComplaintInput(text=complaint_text)

    # Step 2: the LLM decides category, priority and reasoning
    classification = classify_with_retry(complaint.text, client=client)

    # Step 3: build the record; the ID and timestamp are created here, by code
    record = ComplaintRecord(
        complaint=complaint.text,
        category=classification.category,
        priority=classification.priority,
        reasoning=classification.reasoning,
        llm_model=GROQ_MODEL,
    )

    # Step 4: store it (the database's CHECK constraints are the last guard)
    try:
        save_complaint(record, db_path=db_path)
    except (sqlite3.Error, OSError) as error:  # OSError: data/ could not be created
        raise ComplaintNotSavedError(record, error) from error

    # Step 5: hand the stored record back to the caller
    return record
