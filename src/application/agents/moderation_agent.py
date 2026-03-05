"""Агент модерации/guardrail."""

from langchain_core.messages import HumanMessage, SystemMessage

from src.application.agents.base_agent import BaseAgent
from src.application.graph.state import GraphState
from src.domain.models import ModerationDecision


class ModerationAgent(BaseAgent):
    async def __call__(self, state: GraphState) -> GraphState:
        user_message = self.extract_last_user_query(state)
        chain = self.llm.with_structured_output(ModerationDecision)
        result = await chain.ainvoke(
            [
                SystemMessage(content=self.load_prompt()),
                HumanMessage(content=user_message),
            ]
        )
        return {"moderation_result": result}

