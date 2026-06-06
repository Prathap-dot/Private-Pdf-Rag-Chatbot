from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models

from .models import Chunk, RetrievedChunk, chunk_from_payload


class VectorStore:
    def __init__(
        self,
        collection: str,
        dimension: int,
        path: Path | None = None,
        url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.collection = collection
        self.dimension = dimension
        self.client = (
            QdrantClient(url=url, api_key=api_key, timeout=60)
            if url
            else QdrantClient(path=str(path))
        )

    def ensure_collection(self) -> None:
        collections = {item.name for item in self.client.get_collections().collections}
        if self.collection not in collections:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=self.dimension,
                    distance=models.Distance.COSINE,
                    on_disk=True,
                ),
                hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
                optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10000),
            )
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name="pdf_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name="filename",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray, batch_size: int = 128) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Chunk and vector counts do not match")
        self.ensure_collection()
        for start in range(0, len(chunks), batch_size):
            end = min(start + batch_size, len(chunks))
            points = [
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, chunk.chunk_id)),
                    vector=vectors[index].tolist(),
                    payload=chunk.payload(),
                )
                for index, chunk in enumerate(chunks[start:end], start=start)
            ]
            self.client.upsert(self.collection, points=points, wait=True)

    def delete_pdf(self, pdf_id: str) -> None:
        self._delete_by_field("pdf_id", pdf_id)

    def delete_filename(self, filename: str) -> None:
        self._delete_by_field("filename", filename)

    def _delete_by_field(self, field: str, value: str) -> None:
        self.ensure_collection()
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key=field,
                            match=models.MatchValue(value=value),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def has_pdf(self, pdf_id: str) -> bool:
        self.ensure_collection()
        records, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="pdf_id",
                        match=models.MatchValue(value=pdf_id),
                    )
                ]
            ),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        return bool(records)

    def search(self, query_vector: list[float], limit: int) -> list[RetrievedChunk]:
        self.ensure_collection()
        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=limit,
            with_payload=True,
            search_params=models.SearchParams(hnsw_ef=max(64, limit * 4), exact=False),
        )
        return [
            RetrievedChunk(
                chunk=chunk_from_payload(dict(point.payload or {})),
                score=float(point.score),
            )
            for point in response.points
        ]

    def count(self) -> int:
        self.ensure_collection()
        return int(self.client.count(self.collection, exact=True).count)

    def iter_payloads(self, batch_size: int = 256) -> Iterable[dict]:
        self.ensure_collection()
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                yield dict(record.payload or {})
            if offset is None:
                break
