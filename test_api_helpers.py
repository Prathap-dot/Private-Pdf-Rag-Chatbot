import pytest
from fastapi import HTTPException

from rag_chatbot.api import _safe_filename


def test_safe_filename_removes_paths_and_symbols() -> None:
    assert _safe_filename("../../a:b?.pdf") == "a_b_.pdf"


def test_safe_filename_rejects_non_pdf() -> None:
    with pytest.raises(HTTPException):
        _safe_filename("notes.txt")

