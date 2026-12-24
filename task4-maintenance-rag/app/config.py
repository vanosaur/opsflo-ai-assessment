"""
Settings for the RAG assistant, kept in one place with the reason for each value.

Secrets and model choice come from the .env file in the project root
(see .env.example). File paths are built from this file's own location,
so the app works whichever folder you run it from.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# This file is task4-maintenance-rag/app/config.py:
#   parents[0] = app/   parents[1] = task4-maintenance-rag/   its parent = project root
TASK_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = TASK_DIR.parent

load_dotenv(PROJECT_ROOT / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "").strip()

# ---------- Documents ----------
KNOWLEDGE_BASE_DIR = TASK_DIR / "knowledge_base"

# ---------- Chunking ----------
# The embedding model reads at most 256 tokens of a text and silently ignores
# the rest. 150 words is roughly 200 tokens, which keeps every chunk inside that
# limit (checked with the real tokenizer). It is also about one procedure or
# topic: specific enough to match a question, long enough to contain an answer.
CHUNK_SIZE_WORDS = 150

# Neighbouring chunks share 30 words (20%), so a sentence cut at a chunk
# boundary still appears complete in one of the two chunks.
CHUNK_OVERLAP_WORDS = 30

# ---------- Embeddings ----------
# Small (about 90 MB), fast on a normal CPU, free and runs locally.
# Turns any text into 384 numbers that capture its meaning.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ---------- Vector database ----------
# ChromaDB saves its data in this folder. It is git-ignored and rebuilt by
# running `python -m app.ingest`.
CHROMA_DIR = TASK_DIR / "chroma_db"
COLLECTION_NAME = "maintenance_knowledge"

# ---------- Retrieval ----------
# Chunks retrieved per question: enough context for a knowledge base this
# small, while keeping the prompt focused.
TOP_K = 3

# A section longer than one chunk is stored as several chunks, and the top 3 may
# contain only one of them (half a procedure). So for every relevant chunk we also
# take the chunks of the SAME section up to this many positions before and after it.
# The limit stops a long file without headings from being sent to the LLM whole.
SECTION_NEIGHBOURS = 2

# Chunks with a cosine similarity below this are treated as unrelated and are
# not given to the LLM. If none pass, the assistant says the knowledge base does
# not cover the question, without calling the LLM.
# Chosen from measured scores on test questions: the lowest answerable question
# scored 0.308; clearly unrelated ones scored 0.06-0.22. The two groups overlap
# (an unanswerable "pump warranty" question scored 0.370), so this is only a
# first filter: the LLM's grounding rules are the second.
RELEVANCE_THRESHOLD = 0.25

MAX_QUESTION_LENGTH = 500  # characters

# ---------- LLM ----------
# Seconds to wait for Groq per attempt (the client's own default is 60). The client
# retries temporary failures twice, so the worst case is about three times this.
GROQ_TIMEOUT_SECONDS = 30
LLM_TEMPERATURE = 0  # pick the most likely wording instead of sampling
MAX_COMPLETION_TOKENS = 2000  # includes the model's hidden reasoning
