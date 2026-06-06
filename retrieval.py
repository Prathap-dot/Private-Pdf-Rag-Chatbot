from __future__ import annotations

from threading import Lock

from .embeddings import EmbeddingService
from .models import RetrievedChunk
from .vector_store import VectorStore


class Retriever:
    def __init__(
        self,
        embeddings: EmbeddingService,
        store: VectorStore,
        reranker_model: str,
        enable_reranker: bool = True,
    ) -> None:
        self.embeddings = embeddings
        self.store = store
        self.reranker_model = reranker_model
        self.enable_reranker = enable_reranker
        self._reranker = None
        self._lock = Lock()

    @property
    def reranker(self):
        if self._reranker is None:
            with self._lock:
                if self._reranker is None:
                    from sentence_transformers import CrossEncoder

                    self._reranker = CrossEncoder(self.reranker_model)
        return self._reranker

    def retrieve(
        self,
        question: str,
        top_k: int,
        rerank_top_n: int,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        query_vector = self.embeddings.embed_query(question)
        candidates = self.store.search(query_vector, top_k)
        if not candidates or not (use_reranker and self.enable_reranker):
            return candidates[:rerank_top_n]

        pairs = [(question, item.chunk.text) for item in candidates]
        scores = self.reranker.predict(pairs, show_progress_bar=False)
        for item, score in zip(candidates, scores, strict=True):
            item.rerank_score = float(score)
        return sorted(candidates, key=lambda item: item.final_score, reverse=True)[:rerank_top_n]

