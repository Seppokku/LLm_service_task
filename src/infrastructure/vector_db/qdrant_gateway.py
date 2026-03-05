"""Доступ к Qdrant для ingestion и поиска."""

from __future__ import annotations

from typing import Iterable
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import AsyncQdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from src.domain.models import DocumentChunk, RetrievedDocument
from src.settings.app_settings import settings


class QdrantGateway:
    def __init__(self) -> None:
        qdrant_url = settings.QDRANT_URL.strip().lower()
        if qdrant_url in {":memory:", "memory", "inmemory"}:
            self._client = AsyncQdrantClient(location=":memory:")
        else:
            self._client = AsyncQdrantClient(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY,
            )
        self._collection = settings.QDRANT_COLLECTION

    @property
    def client(self) -> AsyncQdrantClient:
        return self._client

    async def close(self) -> None:
        await self._client.close()

    async def ensure_collection(self) -> None:
        collections = await self._client.get_collections()
        names = {item.name for item in collections.collections}
        if self._collection in names:
            return

        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config=VectorParams(size=settings.VECTOR_SIZE, distance=Distance.COSINE),
        )

    async def recreate_collection(self) -> None:
        collections = await self._client.get_collections()
        names = {item.name for item in collections.collections}
        if self._collection in names:
            await self._client.delete_collection(collection_name=self._collection)
        await self.ensure_collection()

    async def upsert_documents(
        self,
        chunks: Iterable[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        points: list[PointStruct] = []
        for chunk, vector in zip(chunks, embeddings, strict=True):
            point_id = self._to_qdrant_point_id(chunk.document_id)
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "document_id": chunk.document_id,
                        "title": chunk.title,
                        "source": chunk.source,
                        "topic": chunk.topic,
                        "chunk_text": chunk.chunk_text,
                    },
                )
            )

        if points:
            await self._client.upsert(collection_name=self._collection, points=points)

    @staticmethod
    def _to_qdrant_point_id(document_id: str) -> str:
        # Deterministic UUID avoids short-hash collisions and keeps id stable across re-ingestion.
        return str(uuid5(NAMESPACE_URL, document_id))

    async def search(self, query_vector: list[float], limit: int) -> list[RetrievedDocument]:
        result = await self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )

        documents: list[RetrievedDocument] = []
        for point in result.points:
            payload = point.payload or {}
            documents.append(
                RetrievedDocument(
                    document_id=str(payload.get("document_id", point.id)),
                    title=str(payload.get("title", "")),
                    source=str(payload.get("source", "")),
                    topic=payload.get("topic"),
                    chunk_text=str(payload.get("chunk_text", "")),
                    score=float(point.score or 0.0),
                    metadata={"qdrant_id": str(point.id)},
                )
            )
        return documents

    async def document_stats(self, group_by: str = "source", contains: str | None = None) -> dict[str, int]:
        if group_by not in {"source", "topic", "none"}:
            raise ValueError("group_by must be 'source', 'topic', or 'none'")

        keyword = (contains or "").strip().lower()

        stats: dict[str, int] = {}
        offset = None
        while True:
            points, offset = await self._client.scroll(
                collection_name=self._collection,
                with_payload=True,
                with_vectors=False,
                limit=256,
                offset=offset,
            )
            for point in points:
                payload = point.payload or {}
                if keyword:
                    searchable = " ".join(
                        [
                            str(payload.get("title", "")),
                            str(payload.get("source", "")),
                            str(payload.get("topic", "")),
                            str(payload.get("chunk_text", "")),
                        ]
                    ).lower()
                    if keyword not in searchable:
                        continue

                key = "__total__" if group_by == "none" else str(payload.get(group_by) or "unknown")
                stats[key] = stats.get(key, 0) + 1
            if offset is None:
                break
        if group_by == "none" and "__total__" not in stats:
            stats["__total__"] = 0
        return stats

