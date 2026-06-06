from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from .service import RAGService


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * percentile)))
    return ordered[index]


def load_dataset(path: Path) -> list[dict[str, Any]]:
    examples = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                try:
                    examples.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
    return examples


def evaluate(service: RAGService, dataset_path: Path, top_k: int = 10) -> dict[str, Any]:
    examples = load_dataset(dataset_path)
    latencies: list[float] = []
    reciprocal_ranks: list[float] = []
    recall_hits = 0
    citation_hits = 0
    results = []

    for example in examples:
        question = str(example["question"])
        relevant_pdf = str(example["relevant_pdf"])
        relevant_pages = {int(page) for page in example.get("relevant_pages", [])}
        started = time.perf_counter()
        retrieved = service.retriever.retrieve(
            question,
            top_k=top_k,
            rerank_top_n=top_k,
            use_reranker=True,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        latencies.append(latency_ms)

        rank = None
        for index, item in enumerate(retrieved, start=1):
            chunk_pages = set(range(item.chunk.page_start, item.chunk.page_end + 1))
            page_matches = not relevant_pages or bool(chunk_pages & relevant_pages)
            if item.chunk.filename == relevant_pdf and page_matches:
                rank = index
                break
        if rank is not None:
            recall_hits += 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0.0)

        response = service.query(question, top_k=top_k)
        expected_markers = {
            f"[{index}]"
            for index, source in enumerate(response.sources, start=1)
            if source.filename == relevant_pdf
            and (
                not relevant_pages
                or bool(set(range(source.page_start, source.page_end + 1)) & relevant_pages)
            )
        }
        citation_ok = any(marker in response.answer for marker in expected_markers)
        citation_hits += int(citation_ok)
        results.append(
            {
                "question": question,
                "rank": rank,
                "retrieval_latency_ms": round(latency_ms, 2),
                "citation_correct": citation_ok,
            }
        )

    count = len(examples)
    return {
        "examples": count,
        f"recall@{top_k}": round(recall_hits / count, 4) if count else 0.0,
        "mrr": round(statistics.mean(reciprocal_ranks), 4) if count else 0.0,
        "citation_accuracy": round(citation_hits / count, 4) if count else 0.0,
        "retrieval_latency_p50_ms": round(_percentile(latencies, 0.5), 2),
        "retrieval_latency_p95_ms": round(_percentile(latencies, 0.95), 2),
        "results": results,
    }

