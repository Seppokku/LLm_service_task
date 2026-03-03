"""Фабрика моделей LLM и эмбеддингов."""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.settings.app_settings import settings


class MockEmbeddings(Embeddings):
    """Deterministic local embeddings for offline smoke tests."""

    def _to_vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vector = [digest[i % len(digest)] / 255.0 for i in range(settings.VECTOR_SIZE)]
        return vector

    def embed_query(self, text: str) -> list[float]:
        return self._to_vector(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._to_vector(text) for text in texts]

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)


class LocalHFEmbeddings(Embeddings):
    """Local sentence-transformers embeddings backend."""

    def __init__(self, model_name: str, device: str = "cpu", normalize: bool = True) -> None:
        from sentence_transformers import SentenceTransformer

        self._model_name = model_name
        self._normalize = normalize
        self._model = SentenceTransformer(model_name, device=device)
        self._is_e5_family = "e5" in model_name.lower()

    def _prepare_query(self, text: str) -> str:
        if self._is_e5_family and not text.lower().startswith("query:"):
            return f"query: {text}"
        return text

    def _prepare_passage(self, text: str) -> str:
        if self._is_e5_family and not text.lower().startswith("passage:"):
            return f"passage: {text}"
        return text

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(
            self._prepare_query(text),
            normalize_embeddings=self._normalize,
            convert_to_numpy=True,
        )
        return vector.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prepared = [self._prepare_passage(text) for text in texts]
        vectors = self._model.encode(
            prepared,
            normalize_embeddings=self._normalize,
            convert_to_numpy=True,
        )
        return vectors.tolist()

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_documents, texts)


class MockStructuredChatModel:
    def __init__(self, schema: type):
        self._schema = schema

    async def ainvoke(self, messages: list[Any]) -> Any:
        from src.domain.models import (
            ModerationDecision,
            QueryNormalizationOutput,
            WriterOutput,
        )

        last_human = ""
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                last_human = str(message.content)
                break
        lowered = last_human.lower()

        if self._schema is QueryNormalizationOutput:
            detected = "en"
            if any("а" <= ch <= "я" or "А" <= ch <= "Я" for ch in last_human):
                detected = "ru"
            normalized = last_human
            # Minimal deterministic normalization for smoke tests.
            replacements = {
                "фиш": "phishing",
                "парол": "password",
                "утеч": "data breach",
                "безопас": "security",
                "mfa": "mfa",
            }
            if detected != "en":
                normalized = lowered
                for key, value in replacements.items():
                    normalized = normalized.replace(key, value)
            return QueryNormalizationOutput(
                normalized_query=normalized,
                detected_language=detected,
                rationale="mock_normalization_for_local_testing",
            )

        if self._schema is ModerationDecision:
            keywords = [
                "phishing",
                "password",
                "mfa",
                "authentication",
                "breach",
                "gdpr",
                "privacy",
                "security",
                "incident",
                "утеч",
                "фиш",
                "парол",
            ]
            relevant = any(word in lowered for word in keywords)
            return ModerationDecision(
                is_relevant=relevant,
                reason=(
                    "Query is in cybersecurity scope."
                    if relevant
                    else "Query is outside cybersecurity scope."
                ),
            )

        if self._schema is WriterOutput:
            try:
                payload = json.loads(last_human)
            except json.JSONDecodeError:
                payload = {"retrieved_documents": [], "moderation_result": None}
            moderation_result = payload.get("moderation_result") or {}
            docs = payload.get("retrieved_documents") or []
            stats = payload.get("document_stats") or {}
            if moderation_result and not moderation_result.get("is_relevant", True):
                return WriterOutput(
                    answer=f"Sorry, this request is out of scope. {moderation_result.get('reason', '')}".strip(),
                    used_document_ids=[],
                )
            if stats:
                top_items = sorted(stats.items(), key=lambda item: item[1], reverse=True)[:5]
                stats_lines = [f"{key}: {value}" for key, value in top_items]
                return WriterOutput(
                    answer="Document statistics (top groups):\n- " + "\n- ".join(stats_lines),
                    used_document_ids=[],
                )
            if not docs:
                return WriterOutput(
                    answer="No supporting evidence was retrieved from the knowledge base. Please rephrase your question.",
                    used_document_ids=[],
                )
            used = [str(doc.get("document_id", "")) for doc in docs[:2] if doc.get("document_id")]
            snippets = []
            for doc in docs[:2]:
                text = str(doc.get("chunk_text", "")).strip().replace("\n", " ")
                snippets.append(text[:180])
            answer = "Based on retrieved evidence:\n- " + "\n- ".join(snippets)
            return WriterOutput(answer=answer, used_document_ids=used)

        raise ValueError(f"Unsupported mock structured schema: {self._schema}")


class MockToolChatModel:
    def __init__(self, tools: list[Any]) -> None:
        self._tool_names = {tool.name for tool in tools}

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        if messages and isinstance(messages[-1], ToolMessage):
            return AIMessage(content="Tool output accepted. Proceeding.")

        user_query = ""
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                user_query = str(message.content)
                break
        lowered = user_query.lower()

        if any(term in lowered for term in ["count", "how many", "distribution", "by source", "by topic"]):
            tool_name = "document_stats_tool"
            args = {"group_by": "topic" if "topic" in lowered else "source"}
        else:
            tool_name = "vector_search_tool"
            args = {"query": user_query, "top_k": settings.TOP_K}

        if tool_name not in self._tool_names:
            return AIMessage(content="No available tool for this request.")

        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "mock_tool_call_1",
                    "name": tool_name,
                    "args": args,
                    "type": "tool_call",
                }
            ],
        )


class MockChatModel:
    """Minimal chat model adapter to support graph execution in local mock mode."""

    def with_structured_output(self, schema: type) -> MockStructuredChatModel:
        return MockStructuredChatModel(schema=schema)

    def bind_tools(self, tools: list[Any]) -> MockToolChatModel:
        return MockToolChatModel(tools=tools)

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        return AIMessage(content="Mock response")


def get_chat_model() -> BaseChatModel | MockChatModel:
    provider = settings.LLM_PROVIDER.lower()
    if provider == "openai":
        return ChatOpenAI(
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            openai_api_key=settings.OPENAI_API_KEY,
        )
    if provider == "openrouter":
        headers = {
            "HTTP-Referer": settings.OPENROUTER_HTTP_REFERER,
            "X-Title": settings.OPENROUTER_APP_TITLE,
        }
        return ChatOpenAI(
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            openai_api_key=settings.OPENROUTER_API_KEY,
            openai_api_base=settings.OPENROUTER_BASE_URL,
            default_headers=headers,
        )
    if provider == "ollama":
        return ChatOllama(
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            base_url=settings.OLLAMA_BASE_URL,
        )
    if provider == "mock":
        return MockChatModel()
    raise ValueError(f"Неподдерживаемый LLM провайдер: {settings.LLM_PROVIDER}")


def get_embeddings_model() -> Embeddings:
    provider = settings.EMBEDDING_PROVIDER.lower()
    if provider == "openai":
        return OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
        )
    if provider == "openrouter":
        headers = {
            "HTTP-Referer": settings.OPENROUTER_HTTP_REFERER,
            "X-Title": settings.OPENROUTER_APP_TITLE,
        }
        return OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            openai_api_key=settings.OPENROUTER_API_KEY,
            openai_api_base=settings.OPENROUTER_BASE_URL,
            default_headers=headers,
        )
    if provider == "ollama":
        return OllamaEmbeddings(
            model=settings.EMBEDDING_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
        )
    if provider == "local_hf":
        return LocalHFEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            device=settings.LOCAL_EMBEDDING_DEVICE,
            normalize=settings.LOCAL_EMBEDDING_NORMALIZE,
        )
    if provider == "mock":
        return MockEmbeddings()
    raise ValueError(f"Неподдерживаемый embedding провайдер: {settings.EMBEDDING_PROVIDER}")

