"""Доменные модели RAG-сервиса."""

from typing import Any

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    document_id: str
    title: str
    source: str
    topic: str | None = None
    chunk_text: str


class RetrievedDocument(BaseModel):
    document_id: str
    title: str
    source: str
    topic: str | None = None
    chunk_text: str
    score: float = Field(ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModerationDecision(BaseModel):
    is_relevant: bool = Field(description="Признак релевантности запроса домену базы знаний")
    reason: str = Field(description="Краткое обоснование решения")


class WriterOutput(BaseModel):
    answer: str = Field(description="Финальный ответ пользователю")
    used_document_ids: list[str] = Field(
        default_factory=list,
        description="Идентификаторы документов, использованных в ответе",
    )


class QueryNormalizationOutput(BaseModel):
    normalized_query: str = Field(
        description="English normalized query preserving original intent and constraints"
    )
    detected_language: str = Field(description="Detected input language")
    rationale: str = Field(
        description="Short reason for normalization/translation choices"
    )

