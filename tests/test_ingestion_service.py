from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from src.application.services.ingestion_service import IngestionService


class _FakeEmbeddings:
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.01, 0.02, 0.03] for _ in texts]


class _FakeGateway:
    def __init__(self) -> None:
        self.ensure_collection_called = False
        self.upsert_called = False
        self.last_upsert_count = 0

    async def ensure_collection(self) -> None:
        self.ensure_collection_called = True

    async def upsert_documents(self, chunks, embeddings) -> None:
        self.upsert_called = True
        self.last_upsert_count = len(list(chunks))
        assert len(embeddings) == self.last_upsert_count


def _write_sample_doc(path: Path) -> None:
    path.write_text(
        "Title: Password Security\n"
        "Source: OWASP\n"
        "Topic: password storage\n"
        "---\n"
        "Use Argon2id with salt.\n\n"
        "Tune work factor for your infrastructure.\n",
        encoding="utf-8",
    )


def test_parse_document_file_extracts_metadata(tmp_path: Path) -> None:
    doc = tmp_path / "doc1.txt"
    _write_sample_doc(doc)

    title, source, topic, content = IngestionService._parse_document_file(doc)

    assert title == "Password Security"
    assert source == "OWASP"
    assert topic == "password storage"
    assert "Argon2id" in content


@pytest.mark.asyncio
async def test_ingest_calls_gateway_and_upserts_chunks(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    _write_sample_doc(docs_dir / "doc1.txt")
    _write_sample_doc(docs_dir / "doc2.txt")

    gateway = _FakeGateway()
    with patch("src.application.services.ingestion_service.get_embeddings_model", return_value=_FakeEmbeddings()):
        service = IngestionService(gateway=gateway)

    loaded = await service.ingest(docs_dir=docs_dir)

    assert loaded > 0
    assert gateway.ensure_collection_called is True
    assert gateway.upsert_called is True
    assert gateway.last_upsert_count == loaded

