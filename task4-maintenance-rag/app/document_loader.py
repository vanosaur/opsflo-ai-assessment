"""
Step 1 of indexing: load the knowledge-base documents and clean their text.

Each .md or .txt file in knowledge_base/ becomes one Document. The cleaning is
deliberately light: we keep the Markdown headings, because the chunker uses
them to split documents into topics.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from app.config import KNOWLEDGE_BASE_DIR

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".md", ".txt"}


@dataclass
class Document:
    source: str  # file name, shown to the user as the answer's source
    text: str


def clean_text(raw_text: str) -> str:
    """Normalise whitespace and remove formatting that adds no meaning."""
    # Windows (\r\n) and old Mac (\r) line endings become \n
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Markdown bold markers are formatting, not content
    text = text.replace("**", "")
    # Inside each line: trim the ends and collapse runs of spaces or tabs
    text = "\n".join(" ".join(line.split()) for line in text.split("\n"))
    # Keep paragraph breaks, but never more than one blank line in a row
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_documents(folder: Path = KNOWLEDGE_BASE_DIR) -> list[Document]:
    """Read every supported file in `folder`, sorted by name for a stable order."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Knowledge base folder not found: {folder}")

    documents = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        # "utf-8-sig" also removes the invisible marker (BOM) some Windows
        # editors put at the start of a file
        text = clean_text(path.read_text(encoding="utf-8-sig"))
        if not text:
            logger.warning("Skipping empty document: %s", path.name)
            continue
        documents.append(Document(source=path.name, text=text))

    if not documents:
        raise ValueError(f"No .md or .txt documents found in {folder}")
    return documents
