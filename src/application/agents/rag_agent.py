"""Основной RAG-агент с доступом к tools."""

from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from src.application.agents.base_agent import BaseAgent
from src.application.graph.state import GraphState
from src.domain.models import RetrievedDocument


class RagAgent(BaseAgent):
    def __init__(self, llm, tools: list[BaseTool]) -> None:
        super().__init__(name="rag_agent", llm=llm)
        self._tools = tools
        self._tool_enabled_llm = self.llm.bind_tools(tools)

    async def __call__(self, state: GraphState) -> GraphState:
        # Deterministic pre-router for stats-like queries to reduce tool-misrouting.
        query = self.latest_user_query(state)
        if self._should_force_document_stats(state, query):
            result = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "forced_stats_call_1",
                        "name": "document_stats_tool",
                        "args": self._build_document_stats_args(query),
                        "type": "tool_call",
                    }
                ],
            )
        else:
            prompt_messages = [SystemMessage(content=self.load_prompt()), *state.get("messages", [])]
            result = await self._tool_enabled_llm.ainvoke(prompt_messages)
        retrieved_docs = self._extract_retrieved_documents(state)
        document_stats = self._extract_document_stats(state)
        return {
            "messages": [result],
            "retrieved_documents": retrieved_docs,
            "document_stats": document_stats,
        }

    @staticmethod
    def _should_force_document_stats(state: GraphState, query: str) -> bool:
        messages = state.get("messages", [])
        if messages and isinstance(messages[-1], ToolMessage) and messages[-1].name == "document_stats_tool":
            return False

        lowered = query.lower()
        patterns = [
            r"\bhow many\b",
            r"\bcount\b",
            r"\bnumber of\b",
            r"\bdistribution\b",
            r"\bby source\b",
            r"\bby topic\b",
            r"\bmost often\b",
            r"\bmost frequent\b",
            r"\bstats?\b",
            r"\bstatistics\b",
            r"\bcoverage\b",
            r"\bcorpus\b",
        ]
        return any(re.search(pattern, lowered) for pattern in patterns)

    @staticmethod
    def _build_document_stats_args(query: str) -> dict[str, str]:
        lowered = query.lower()

        if any(token in lowered for token in ["by source", "source distribution", "distribution by source"]):
            group_by = "source"
        elif any(token in lowered for token in ["by topic", "topic appears", "most often", "most frequent"]):
            group_by = "topic"
        elif any(token in lowered for token in ["how many", "count", "number of"]):
            group_by = "none"
        else:
            group_by = "source"

        contains = None
        for keyword in [
            "phishing",
            "privacy",
            "gdpr",
            "breach",
            "password",
            "mfa",
            "incident",
            "authentication",
        ]:
            if keyword in lowered:
                contains = keyword
                break

        args: dict[str, str] = {"group_by": group_by}
        if contains:
            args["contains"] = contains
        return args

    @staticmethod
    def _extract_retrieved_documents(state: GraphState) -> list[RetrievedDocument]:
        messages = state.get("messages", [])
        for message in reversed(messages):
            if isinstance(message, ToolMessage) and message.name == "vector_search_tool":
                try:
                    raw_payload = json.loads(message.content)
                except json.JSONDecodeError:
                    return state.get("retrieved_documents", [])

                documents: list[RetrievedDocument] = []
                for item in raw_payload:
                    try:
                        documents.append(RetrievedDocument.model_validate(item))
                    except Exception:
                        continue
                return documents
        return state.get("retrieved_documents", [])

    @staticmethod
    def _extract_document_stats(state: GraphState) -> dict[str, int]:
        messages = state.get("messages", [])
        for message in reversed(messages):
            if isinstance(message, ToolMessage) and message.name == "document_stats_tool":
                try:
                    parsed = json.loads(message.content)
                except json.JSONDecodeError:
                    return state.get("document_stats", {})
                if isinstance(parsed, dict):
                    result: dict[str, int] = {}
                    for key, value in parsed.items():
                        try:
                            result[str(key)] = int(value)
                        except (TypeError, ValueError):
                            continue
                    return result
        return state.get("document_stats", {})

    @staticmethod
    def needs_tool(state: GraphState) -> bool:
        messages = state.get("messages", [])
        if not messages:
            return False
        last_message = messages[-1]
        return isinstance(last_message, AIMessage) and bool(last_message.tool_calls)

    @staticmethod
    def latest_user_query(state: GraphState) -> str:
        for message in reversed(state.get("messages", [])):
            if isinstance(message, HumanMessage):
                return message.content
        return ""

