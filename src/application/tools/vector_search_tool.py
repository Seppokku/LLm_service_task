"""Tool для векторного поиска по базе документов."""

from __future__ import annotations

import json

from langchain_core.embeddings import Embeddings
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

from src.infrastructure.llm.factory import get_embeddings_model
from src.infrastructure.vector_db.qdrant_gateway import QdrantGateway
from src.settings.app_settings import settings


class VectorSearchInput(BaseModel):
    query: str = Field(min_length=1, description="English semantic search query text")
    top_k: int = Field(default=settings.TOP_K, ge=1, le=20, description="How many top documents to return")


class VectorSearchTool(BaseTool):
    name: str = "vector_search_tool"
    description: str = (
        "Searches relevant knowledge-base documents in vector DB using embeddings and cosine distance. "
        "Use when factual evidence retrieval is needed."
    )
    args_schema: type[BaseModel] = VectorSearchInput
    _gateway: QdrantGateway = PrivateAttr()
    _embeddings: Embeddings = PrivateAttr()

    def __init__(self, gateway: QdrantGateway) -> None:
        super().__init__()
        self._gateway = gateway
        self._embeddings = get_embeddings_model()

    async def _arun(self, query: str, top_k: int = settings.TOP_K, **kwargs) -> str:
        query_vector = await self._embeddings.aembed_query(query)
        documents = await self._gateway.search(query_vector=query_vector, limit=top_k)
        return json.dumps([doc.model_dump() for doc in documents], ensure_ascii=False)

    def _run(self, query: str, top_k: int = settings.TOP_K, **kwargs) -> str:
        raise NotImplementedError("Используйте асинхронную версию tool")

