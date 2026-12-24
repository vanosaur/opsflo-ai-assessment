"""Tests for loading and cleaning the knowledge-base documents."""

import pytest

from app.document_loader import clean_text, load_documents

# ---------- clean_text ----------


def test_clean_text_normalises_line_endings_and_spaces():
    raw = "Title\r\n\r\n\r\n\r\nSome   text\twith  gaps   \r\nNext line"
    assert clean_text(raw) == "Title\n\nSome text with gaps\nNext line"


def test_clean_text_removes_bold_markers_but_keeps_headings():
    assert clean_text("## Safety\nNever run **dry**.") == "## Safety\nNever run dry."


# ---------- load_documents ----------


def test_loads_md_and_txt_files_in_name_order(tmp_path):
    (tmp_path / "b_guide.txt").write_text("Guide B", encoding="utf-8")
    (tmp_path / "a_guide.md").write_text("# Guide A", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"not text")  # ignored

    documents = load_documents(tmp_path)

    assert [d.source for d in documents] == ["a_guide.md", "b_guide.txt"]
    assert documents[0].text == "# Guide A"


def test_removes_windows_byte_order_mark(tmp_path):
    (tmp_path / "guide.md").write_text("# Title", encoding="utf-8-sig")  # adds a BOM
    assert load_documents(tmp_path)[0].text == "# Title"


def test_skips_empty_documents(tmp_path):
    (tmp_path / "empty.md").write_text("   \n\n  ", encoding="utf-8")
    (tmp_path / "real.md").write_text("# Real", encoding="utf-8")
    assert [d.source for d in load_documents(tmp_path)] == ["real.md"]


def test_missing_folder_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "does_not_exist")


def test_folder_without_documents_raises_clear_error(tmp_path):
    with pytest.raises(ValueError, match="No .md or .txt documents"):
        load_documents(tmp_path)


# ---------- The real knowledge base ----------


def test_real_knowledge_base_loads_six_documents():
    documents = load_documents()
    assert len(documents) == 6
    for document in documents:
        assert document.text.startswith("# ")  # every guide starts with a title
