"""Дополнительный tool для статистики по документам."""

import json

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

from src.infrastructure.vector_db.qdrant_gateway import QdrantGateway


class DocumentStatsInput(BaseModel):
    group_by: str = Field(
        default="source",
        description="Aggregation key: source, topic, or none for total-only count.",
    )
    contains: str | None = Field(
        default=None,
        description="Optional lowercase keyword filter (e.g., phishing, privacy, gdpr).",
    )


class DocumentStatsTool(BaseTool):
    name: str = "document_stats_tool"
    description: str = (
        "Returns corpus statistics and counts from the knowledge base. "
        "Use for requests about number of documents, source/topic distribution, and coverage."
    )
    args_schema: type[BaseModel] = DocumentStatsInput
    _gateway: QdrantGateway = PrivateAttr()

    def __init__(self, gateway: QdrantGateway) -> None:
        super().__init__()
        self._gateway = gateway

    async def _arun(self, group_by: str = "source", contains: str | None = None, **kwargs) -> str:
        stats = await self._gateway.document_stats(group_by=group_by, contains=contains)
        return json.dumps(stats, ensure_ascii=False)

    def _run(self, group_by: str = "source", **kwargs) -> str:
        raise NotImplementedError("Используйте асинхронную версию tool")

