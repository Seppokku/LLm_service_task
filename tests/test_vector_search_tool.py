from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from src.application.tools.vector_search_tool import VectorSearchInput, VectorSearchTool
from src.domain.models import RetrievedDocument


class _FakeEmbeddings:
    async def aembed_query(self, _text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class _FakeGateway:
    def __init__(self) -> None:
        self.last_limit: int | None = None
        self.last_vector: list[float] | None = None

    async def search(self, query_vector: list[float], limit: int):
        self.last_vector = query_vector
        self.last_limit = limit
        return [
            RetrievedDocument(
                document_id="doc-1",
                title="Phishing Basics",
                source="CISA",
                topic="phishing",
                chunk_text="Never trust urgent credential reset links.",
                score=0.91,
                metadata={"qdrant_id": "1"},
            )
        ]


@pytest.mark.asyncio
async def test_vector_search_tool_returns_serialized_documents() -> None:
    gateway = _FakeGateway()
    with patch("src.application.tools.vector_search_tool.get_embeddings_model", return_value=_FakeEmbeddings()):
        tool = VectorSearchTool(gateway=gateway)

    output = await tool._arun(query="phishing signs", top_k=3)
    data = json.loads(output)

    assert isinstance(data, list)
    assert data[0]["document_id"] == "doc-1"
    assert data[0]["source"] == "CISA"
    assert gateway.last_limit == 3
    assert gateway.last_vector == [0.1, 0.2, 0.3]


def test_vector_search_input_validation() -> None:
    valid = VectorSearchInput(query="security controls", top_k=5)
    assert valid.query == "security controls"
    assert valid.top_k == 5

    with pytest.raises(ValueError):
        VectorSearchInput(query="", top_k=5)

