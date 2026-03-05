"""FastAPI входная точка сервиса."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI
from langchain_core.messages import HumanMessage

from src.api.schemas import QueryRequest, QueryResponse
from src.application.graph.state import GraphState
from src.application.graph.workflow import close_graph_resources, get_compiled_graph, get_gateway
from src.application.services.ingestion_service import IngestionService
from src.application.services.query_normalization_service import QueryNormalizationService
from src.domain.models import QueryNormalizationOutput
from src.infrastructure.history.sqlite_history_store import close_history_store, get_history_store
from src.infrastructure.llm.factory import get_chat_model
from src.settings.app_settings import settings


def configure_logging() -> None:
    level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    logging.basicConfig(level=level)


configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    gateway = get_gateway()
    await gateway.ensure_collection()
    if settings.AUTO_INGEST:
        loaded = await IngestionService(gateway).ingest()
        logger.info("AUTO_INGEST=true: загружено %s чанков", loaded)
    try:
        yield
    finally:
        await close_graph_resources()
        await close_history_store()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url="/api",
    openapi_url="/api/openapi.json",
)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": settings.APP_VERSION}


@app.post("/api/query", response_model=QueryResponse)
async def query_endpoint(payload: QueryRequest) -> QueryResponse:
    session_id = payload.session_id or str(uuid4())
    graph = get_compiled_graph()
    history_store = get_history_store()
    normalizer = QueryNormalizationService(get_chat_model())
    try:
        normalized = await normalizer.normalize(payload.query)
    except Exception as exc:
        logger.warning("Query normalization failed, fallback to original query: %s", exc)
        normalized = QueryNormalizationOutput(
            normalized_query=payload.query,
            detected_language="unknown",
            rationale="fallback_due_to_normalization_error",
        )

    history_messages = await history_store.load_messages(session_id=session_id)

    initial_state: GraphState = {
        "messages": [*history_messages, HumanMessage(content=normalized.normalized_query)],
        "session_id": session_id,
        "original_query": payload.query,
        "normalized_query": normalized.normalized_query,
    }
    result = await graph.ainvoke(
        initial_state,
        config={"configurable": {"thread_id": session_id}},
    )

    writer_output = result.get("writer_output")
    answer = writer_output.answer if writer_output else "Unable to generate an answer."
    documents = result.get("retrieved_documents", [])

    try:
        await history_store.append_turn(
            session_id=session_id,
            user_query=normalized.normalized_query,
            assistant_answer=answer,
        )
    except Exception as exc:
        logger.warning("Failed to persist chat history for session %s: %s", session_id, exc)

    return QueryResponse(
        answer=answer,
        relevant_documents=documents,
        session_id=session_id,
        normalized_query=normalized.normalized_query,
    )

