from __future__ import annotations

import time
from functools import lru_cache

from .config import Settings, get_settings
from .embeddings import EmbeddingService
from .generation import AnswerGenerator
from .ingestion import IngestionPipeline
from .models import CorpusStats, QueryResponse, SourceResponse
from .retrieval import Retriever
from .vector_store import VectorStore


class RAGService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embeddings = EmbeddingService(settings.embedding_model)
        self.store = VectorStore(
            collection=settings.collection,
            dimension=self.embeddings.dimension,
            path=settings.qdrant_path,
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
        )
        self.retriever = Retriever(
            embeddings=self.embeddings,
            store=self.store,
            reranker_model=settings.reranker_model,
            enable_reranker=settings.enable_reranker,
        )
        self.generator = AnswerGenerator(
            base_url=settings.ollama_url,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
        self.ingestion = IngestionPipeline(settings, self.embeddings, self.store)

    def query(
        self,
        question: str,
        top_k: int | None = None,
        use_reranker: bool = True,
    ) -> QueryResponse:
        started = time.perf_counter()
        retrieval_started = time.perf_counter()
        chunks = self.retriever.retrieve(
            question=question,
            top_k=top_k or self.settings.top_k,
            rerank_top_n=self.settings.rerank_top_n,
            use_reranker=use_reranker,
        )
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

        generation_started = time.perf_counter()
        answer, model = self.generator.generate(question, chunks)
        generation_ms = (time.perf_counter() - generation_started) * 1000
        sources = [
            SourceResponse(
                citation_id=index,
                filename=item.chunk.filename,
                page_start=item.chunk.page_start,
                page_end=item.chunk.page_end,
                score=round(item.score, 6),
                rerank_score=(
                    round(item.rerank_score, 6)
                    if item.rerank_score is not None
                    else None
                ),
                text=item.chunk.text,
            )
            for index, item in enumerate(chunks, start=1)
        ]
        return QueryResponse(
            answer=answer,
            sources=sources,
            total_latency_ms=round((time.perf_counter() - started) * 1000, 2),
            retrieval_latency_ms=round(retrieval_ms, 2),
            generation_latency_ms=round(generation_ms, 2),
            model=model,
        )

    def stats(self) -> CorpusStats:
        count = self.store.count()
        return CorpusStats(
            collection=self.settings.collection,
            indexed_chunks=count,
            pdf_files=len(list(self.settings.pdf_dir.glob("*.pdf"))),
            pdf_directory=str(self.settings.pdf_dir.resolve()),
            embedding_model=self.settings.embedding_model,
            llm_model=self.settings.llm_model,
            ready=count > 0,
        )


@lru_cache
def get_rag_service() -> RAGService:
    return RAGService(get_settings())

