from rag_chatbot.models import ExtractedPage, TextBlock
from rag_chatbot.text_processing import chunk_pages, normalize_text, remove_repeated_marginal_lines


def make_page(number: int, text: str) -> ExtractedPage:
    return ExtractedPage(
        pdf_id="abc",
        filename="manual.pdf",
        page_number=number,
        blocks=[TextBlock(text=text, page_number=number, bbox=(0, 0, 10, 10))],
        extraction_method="native",
    )


def test_normalize_text_repairs_hyphenated_line_breaks() -> None:
    assert normalize_text("retriev-\nal   augmented") == "retrieval augmented"


def test_repeated_headers_and_footers_are_removed() -> None:
    pages = [
        make_page(index, f"Company Handbook\nUnique content {index}\nConfidential")
        for index in range(1, 6)
    ]
    cleaned = remove_repeated_marginal_lines(pages)
    assert all("Company Handbook" not in page.text for page in cleaned)
    assert all("Confidential" not in page.text for page in cleaned)
    assert "Unique content 2" in cleaned[1].text


def test_chunking_is_deterministic_and_keeps_page_metadata() -> None:
    pages = [
        make_page(1, " ".join(f"first{i}" for i in range(100))),
        make_page(2, " ".join(f"second{i}" for i in range(100))),
    ]
    first = chunk_pages(pages, chunk_tokens=80, overlap_tokens=20)
    second = chunk_pages(pages, chunk_tokens=80, overlap_tokens=20)
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert first[0].page_start == 1
    assert any(chunk.page_end == 2 for chunk in first)
    assert len(first) == 3

