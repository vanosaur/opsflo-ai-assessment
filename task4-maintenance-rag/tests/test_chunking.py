"""Tests for splitting documents into chunks."""

import pytest

from app.chunking import (
    chunk_document,
    chunk_documents,
    split_into_sections,
    split_into_word_windows,
)
from app.config import CHUNK_SIZE_WORDS
from app.document_loader import Document, load_documents


def numbered_words(count: int) -> str:
    """'w0 w1 w2 ...' so tests can see exactly which words ended up where."""
    return " ".join(f"w{i}" for i in range(count))


# ---------- split_into_word_windows ----------


def test_short_text_becomes_one_window():
    assert split_into_word_windows("one two three", chunk_size=10, overlap=2) == ["one two three"]


def test_empty_text_gives_no_windows():
    assert split_into_word_windows("   ", chunk_size=10, overlap=2) == []


def test_long_text_is_cut_into_overlapping_windows():
    windows = split_into_word_windows(numbered_words(300), chunk_size=150, overlap=30)

    assert len(windows) == 3
    assert windows[0].split()[0] == "w0" and windows[0].split()[-1] == "w149"
    assert windows[1].split()[0] == "w120" and windows[1].split()[-1] == "w269"
    assert windows[2].split()[0] == "w240" and windows[2].split()[-1] == "w299"
    # Neighbouring windows share exactly 30 words
    assert windows[0].split()[-30:] == windows[1].split()[:30]


def test_no_words_are_lost():
    windows = split_into_word_windows(numbered_words(437), chunk_size=150, overlap=30)
    covered = {word for window in windows for word in window.split()}
    assert covered == set(numbered_words(437).split())


@pytest.mark.parametrize("overlap", [-1, 150, 200])
def test_invalid_overlap_is_rejected(overlap):
    with pytest.raises(ValueError):
        split_into_word_windows("some text", chunk_size=150, overlap=overlap)


# ---------- split_into_sections ----------


def test_sections_are_split_at_headings():
    text = "# Pump Guide\nIntro text.\n\n## Cavitation\nNoise like gravel.\nLower flow.\n## Seals\nNo leaks."
    assert split_into_sections(text) == [
        ("Pump Guide", "Intro text."),
        ("Cavitation", "Noise like gravel. Lower flow."),
        ("Seals", "No leaks."),
    ]


def test_heading_without_body_is_dropped():
    assert split_into_sections("# Title\n## Section\nBody.") == [("Section", "Body.")]


# ---------- chunk_document ----------


def test_chunks_start_with_title_and_section_label():
    document = Document(
        source="pump.md", text="# Pump Guide\nIntro text.\n## Cavitation\nNoise like gravel."
    )
    chunks = chunk_document(document)

    assert [c.text for c in chunks] == [
        "Pump Guide\nIntro text.",
        "Pump Guide > Cavitation\nNoise like gravel.",
    ]
    assert [c.id for c in chunks] == ["pump.md::0", "pump.md::1"]
    assert chunks[1].section == "Cavitation"


def test_long_section_is_split_but_keeps_its_label():
    document = Document(source="long.md", text=f"# Guide\n## Steps\n{numbered_words(200)}")
    chunks = chunk_document(document, chunk_size=150, overlap=30)

    assert len(chunks) == 2
    assert all(c.text.startswith("Guide > Steps\n") for c in chunks)


# ---------- The real knowledge base ----------


def test_real_knowledge_base_chunks_are_unique_and_within_size():
    chunks = chunk_documents(load_documents())

    assert len({c.id for c in chunks}) == len(chunks)  # IDs are unique
    for chunk in chunks:
        body_words = chunk.text.split("\n", 1)[1].split()  # skip the label line
        assert 0 < len(body_words) <= CHUNK_SIZE_WORDS
