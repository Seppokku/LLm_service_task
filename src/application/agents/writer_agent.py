"""Writer-агент для финального ответа."""

import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.application.agents.base_agent import BaseAgent
from src.application.graph.state import GraphState
from src.domain.models import WriterOutput


class WriterAgent(BaseAgent):
    async def __call__(self, state: GraphState) -> GraphState:
        user_query = self._extract_last_user_query(state)
        moderation = state.get("moderation_result")
        documents = [doc.model_dump() for doc in state.get("retrieved_documents", [])]
        document_stats = state.get("document_stats", {})

        payload = {
            "user_query": user_query,
            "moderation_result": moderation.model_dump() if moderation else None,
            "retrieved_documents": documents,
            "document_stats": document_stats,
        }

        chain = self.llm.with_structured_output(WriterOutput)
        result = await chain.ainvoke(
            [
                SystemMessage(content=self.load_prompt()),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ]
        )
        return {"writer_output": result, "messages": [AIMessage(content=result.answer)]}

    @staticmethod
    def _extract_last_user_query(state: GraphState) -> str:
        messages = state.get("messages", [])
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                return message.content
        return ""

