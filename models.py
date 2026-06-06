from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


@dataclass(slots=True)
class TextBlock:
    text: str
    page_number: int
    bbox: tuple[float, float, float, float] | None = None


@dataclass(slots=True)
class ExtractedPage:
    pdf_id: str
    filename: str
    page_number: int
    blocks: list[TextBlock]
    extraction_method: str
    language: str = "unknown"

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks if block.text.strip())


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    pdf_id: str
    filename: str
    page_start: int
    page_end: int
    text: str
    language: str
    extraction_methods: list[str] = field(default_factory=list)
    bboxes: list[dict[str, Any]] = field(default_factory=list)

    def payload(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "pdf_id": self.pdf_id,
            "filename": self.filename,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "text": self.text,
            "language": self.language,
            "extraction_methods": self.extraction_methods,
            "bboxes": self.bboxes,
        }


@dataclass(slots=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rerank_score: float | None = None

    @property
    def final_score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.score


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=100)
    use_reranker: bool = True


class SourceResponse(BaseModel):
    citation_id: int
    filename: str
    page_start: int
    page_end: int
    score: float
    rerank_score: float | None = None
    text: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    total_latency_ms: float
    retrieval_latency_ms: float
    generation_latency_ms: float
    model: str


class IngestRequest(BaseModel):
    paths: list[str] | None = None
    force: bool = False


class IngestDocumentResult(BaseModel):
    path: str
    status: str
    pages: int = 0
    chunks: int = 0
    native_pages: int = 0
    ocr_pages: int = 0
    elapsed_seconds: float = 0.0
    error: str | None = None


class IngestResponse(BaseModel):
    documents: list[IngestDocumentResult]
    total_chunks: int
    elapsed_seconds: float


class CorpusStats(BaseModel):
    collection: str
    indexed_chunks: int
    pdf_files: int
    pdf_directory: str
    embedding_model: str
    llm_model: str
    ready: bool


def chunk_from_payload(payload: dict[str, Any]) -> Chunk:
    return Chunk(
        chunk_id=str(payload["chunk_id"]),
        pdf_id=str(payload["pdf_id"]),
        filename=str(payload["filename"]),
        page_start=int(payload["page_start"]),
        page_end=int(payload["page_end"]),
        text=str(payload["text"]),
        language=str(payload.get("language", "unknown")),
        extraction_methods=list(payload.get("extraction_methods", [])),
        bboxes=list(payload.get("bboxes", [])),
    )


def normalize_pdf_paths(paths: list[str] | None, pdf_dir: Path) -> list[Path]:
    candidates = [Path(path) for path in paths] if paths else list(pdf_dir.glob("*.pdf"))
    return sorted(
        {path.resolve() for path in candidates if path.suffix.lower() == ".pdf"},
        key=lambda path: str(path).lower(),
    )

