"""Схемы API."""

from pydantic import BaseModel, Field

from src.domain.models import RetrievedDocument


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, description="Вопрос пользователя")
    session_id: str | None = Field(
        default=None,
        description="Идентификатор сессии для сохранения контекста диалога",
    )


class QueryResponse(BaseModel):
    answer: str
    relevant_documents: list[RetrievedDocument]
    session_id: str
    normalized_query: str

