from __future__ import annotations

import time
from pathlib import Path

from .config import Settings
from .embeddings import EmbeddingService
from .models import IngestDocumentResult, IngestResponse, normalize_pdf_paths
from .pdf_extractor import PDFExtractor
from .text_processing import chunk_pages
from .vector_store import VectorStore


class IngestionPipeline:
    def __init__(
        self,
        settings: Settings,
        embeddings: EmbeddingService,
        store: VectorStore,
    ) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.store = store
        self.extractor = PDFExtractor(
            ocr_enabled=settings.ocr_enabled,
            ocr_language=settings.ocr_language,
            min_native_chars=settings.min_native_chars,
        )

    def ingest(self, paths: list[str] | None = None, force: bool = False) -> IngestResponse:
        started = time.perf_counter()
        results: list[IngestDocumentResult] = []
        total_chunks = 0
        for path in normalize_pdf_paths(paths, self.settings.pdf_dir):
            result = self._ingest_one(path, force)
            results.append(result)
            total_chunks += result.chunks
        return IngestResponse(
            documents=results,
            total_chunks=total_chunks,
            elapsed_seconds=round(time.perf_counter() - started, 3),
        )

    def _ingest_one(self, path: Path, force: bool) -> IngestDocumentResult:
        started = time.perf_counter()
        try:
            if not path.exists():
                raise FileNotFoundError(f"PDF not found: {path}")
            pdf_id = self.extractor.pdf_id(path)
            if self.store.has_pdf(pdf_id) and not force:
                return IngestDocumentResult(
                    path=str(path),
                    status="skipped",
                    elapsed_seconds=round(time.perf_counter() - started, 3),
                )
            pages = self.extractor.extract(path)
            chunks = chunk_pages(
                pages,
                chunk_tokens=self.settings.chunk_tokens,
                overlap_tokens=self.settings.chunk_overlap,
            )
            if not chunks:
                raise ValueError("No text could be extracted from this PDF")
            # A newly uploaded file with the same name replaces the previous version.
            self.store.delete_filename(path.name)
            vectors = self.embeddings.embed_documents([chunk.text for chunk in chunks])
            self.store.upsert(chunks, vectors)
            return IngestDocumentResult(
                path=str(path),
                status="indexed",
                pages=len(pages),
                chunks=len(chunks),
                native_pages=sum(page.extraction_method == "native" for page in pages),
                ocr_pages=sum(page.extraction_method == "ocr" for page in pages),
                elapsed_seconds=round(time.perf_counter() - started, 3),
            )
        except Exception as exc:
            return IngestDocumentResult(
                path=str(path),
                status="failed",
                elapsed_seconds=round(time.perf_counter() - started, 3),
                error=f"{type(exc).__name__}: {exc}",
            )
