"""Внутреннее состояние LangGraph."""

from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from src.domain.models import ModerationDecision, RetrievedDocument, WriterOutput


class GraphState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    moderation_result: NotRequired[ModerationDecision]
    retrieved_documents: NotRequired[list[RetrievedDocument]]
    document_stats: NotRequired[dict[str, int]]
    writer_output: NotRequired[WriterOutput]
    session_id: NotRequired[str]
    original_query: NotRequired[str]
    normalized_query: NotRequired[str]

