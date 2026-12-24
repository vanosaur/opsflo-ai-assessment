"""
Step 2 of indexing: split documents into small, overlapping chunks.

Why chunk at all? We retrieve the few most relevant pieces of text for a
question and give only those to the LLM. Small pieces make retrieval precise
and keep the prompt short; a whole document would mix many topics.

How we chunk:
  1. Split each document at its Markdown headings, so a chunk never mixes
     two topics (for example "Cavitation" and "Seal leaks").
  2. If a section is longer than CHUNK_SIZE_WORDS, cut it into windows of
     that many words, each overlapping the previous one by CHUNK_OVERLAP_WORDS.
  3. Start every chunk with "<document title> > <section heading>", so a chunk
     still says what it is about when it is read on its own.
"""

import re
from dataclasses import dataclass

from app.config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS
from app.document_loader import Document

HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.+)$")  # "# Title", "## Section", ...


@dataclass
class Chunk:
    id: str           # unique and stable, e.g. "sensor_calibration.md::3"
    source: str       # file the chunk came from
    section: str      # heading of the section it came from
    chunk_index: int  # position of the chunk within its document
    text: str         # heading line + chunk text; this is what gets embedded


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Return (heading, body) pairs. Body lines are joined into one string.

    Text before the first heading gets an empty heading. Headings with no
    body text under them (such as a title directly followed by a section)
    are dropped.
    """
    sections = []
    heading, body_lines = "", []

    for line in text.split("\n"):
        match = HEADING_PATTERN.match(line)
        if match:
            if body_lines:
                sections.append((heading, " ".join(body_lines)))
            heading, body_lines = match.group(1).strip(), []
        elif line.strip():
            body_lines.append(line.strip())

    if body_lines:
        sections.append((heading, " ".join(body_lines)))
    return sections


def split_into_word_windows(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Cut text into windows of `chunk_size` words; neighbours share `overlap` words.

    Example with chunk_size=150, overlap=30 on a 300-word text:
    words 0-149, words 120-269, words 240-299.
    """
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")

    words = text.split()
    if len(words) <= chunk_size:
        return [" ".join(words)] if words else []

    step = chunk_size - overlap  # how far each new window moves forward
    windows = []
    for start in range(0, len(words), step):
        windows.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):  # this window reached the end
            break
    return windows


def chunk_document(
    document: Document,
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[Chunk]:
    """Split one document into chunks."""
    sections = split_into_sections(document.text)

    # The document title is its first heading (or the file name if it has none)
    title_match = HEADING_PATTERN.search(document.text.split("\n")[0])
    title = title_match.group(1).strip() if title_match else document.source

    chunks = []
    for heading, body in sections:
        section = heading or title
        label = title if section == title else f"{title} > {section}"
        for piece in split_into_word_windows(body, chunk_size, overlap):
            index = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{document.source}::{index}",
                    source=document.source,
                    section=section,
                    chunk_index=index,
                    text=f"{label}\n{piece}",
                )
            )
    return chunks


def chunk_documents(documents: list[Document]) -> list[Chunk]:
    """Chunk every document and return all chunks in one list."""
    return [chunk for document in documents for chunk in chunk_document(document)]
