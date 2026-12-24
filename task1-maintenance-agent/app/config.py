"""
Settings for the maintenance agent, kept in one place.

Secrets and model choice come from the .env file in the project root
(see .env.example). File paths are built from this file's own location,
so the app finds the same database whichever folder you run it from.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# This file is task1-maintenance-agent/app/config.py:
#   parents[0] = app/   parents[1] = task1-maintenance-agent/   its parent = project root
TASK_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = TASK_DIR.parent

# Read GROQ_API_KEY and GROQ_MODEL from the project's .env file (if it exists)
load_dotenv(PROJECT_ROOT / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "").strip()

# Seconds to wait for Groq per attempt (the client's own default is 60). The client
# retries temporary failures twice, so the worst case is about three times this.
GROQ_TIMEOUT_SECONDS = 30

# SQLite database file. The data/ folder is created automatically on first use.
DATABASE_PATH = TASK_DIR / "data" / "complaints.db"
