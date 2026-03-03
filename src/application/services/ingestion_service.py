"""Ingestion pipeline для загрузки сырых документов в векторную БД."""

from __future__ import annotations

from pathlib import Path

from src.domain.models import DocumentChunk
from src.infrastructure.llm.factory import get_embeddings_model
from src.infrastructure.vector_db.qdrant_gateway import QdrantGateway
from src.settings.app_settings import settings


class IngestionService:
    def __init__(self, gateway: QdrantGateway) -> None:
        self._gateway = gateway
        self._embeddings = get_embeddings_model()

    async def ingest(self, docs_dir: Path | None = None) -> int:
        raw_dir = docs_dir or settings.raw_documents_dir
        chunks = self._load_and_chunk_documents(raw_dir)
        if not chunks:
            return 0

        await self._gateway.ensure_collection()
        embeddings = await self._embeddings.aembed_documents([item.chunk_text for item in chunks])
        await self._gateway.upsert_documents(chunks=chunks, embeddings=embeddings)
        return len(chunks)

    def _load_and_chunk_documents(self, raw_dir: Path) -> list[DocumentChunk]:
        if not raw_dir.exists():
            return []

        chunks: list[DocumentChunk] = []
        for file_path in sorted(raw_dir.glob("*.txt")):
            title, source, topic, content = self._parse_document_file(file_path)
            for index, text_chunk in enumerate(self._chunk_text(content), start=1):
                chunks.append(
                    DocumentChunk(
                        document_id=f"{file_path.stem}-{index}",
                        title=title,
                        source=source,
                        topic=topic,
                        chunk_text=text_chunk,
                    )
                )
        return chunks

    @staticmethod
    def _parse_document_file(file_path: Path) -> tuple[str, str, str | None, str]:
        text = file_path.read_text(encoding="utf-8")
        lines = [line.rstrip() for line in text.splitlines()]

        title = file_path.stem
        source = "unknown"
        topic = None
        body_start = 0

        for idx, line in enumerate(lines):
            if line.startswith("Title:"):
                title = line.removeprefix("Title:").strip()
            elif line.startswith("Source:"):
                source = line.removeprefix("Source:").strip()
            elif line.startswith("Topic:"):
                topic = line.removeprefix("Topic:").strip()
            elif line.strip() == "---":
                body_start = idx + 1
                break

        content = "\n".join(lines[body_start:]).strip()
        return title, source, topic, content

    @staticmethod
    def _chunk_text(content: str, chunk_size: int = 1000) -> list[str]:
        paragraphs = [part.strip() for part in content.split("\n\n") if part.strip()]
        chunks: list[str] = []
        current = ""

        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}".strip()
            if len(candidate) <= chunk_size:
                current = candidate
                continue
            if current:
                chunks.append(current)
            current = paragraph

        if current:
            chunks.append(current)
        return chunks

