from rag_chatbot.generation import AnswerGenerator
from rag_chatbot.models import Chunk, RetrievedChunk


def result(text: str = "The policy applies to all employees.") -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id="1",
            pdf_id="pdf",
            filename="policy.pdf",
            page_start=7,
            page_end=7,
            text=text,
            language="en",
        ),
        score=0.8,
    )


def test_context_contains_traceable_source() -> None:
    context = AnswerGenerator.build_context([result()])
    assert "[1] Source: policy.pdf, page(s) 7" in context


def test_missing_citation_is_added() -> None:
    assert AnswerGenerator._ensure_citation("An answer.", 1) == "An answer. [1]"


def test_invalid_citation_is_replaced_with_valid_default() -> None:
    answer = AnswerGenerator._ensure_citation("An answer [9].", 1)
    assert answer.endswith("[1]")
    assert "[9]" not in answer
