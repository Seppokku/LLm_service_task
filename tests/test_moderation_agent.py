from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage

from src.application.agents.moderation_agent import ModerationAgent
from src.domain.models import ModerationDecision


class _FakeStructuredChain:
    def __init__(self, result: ModerationDecision) -> None:
        self._result = result

    async def ainvoke(self, _messages):
        return self._result


class _FakeChatModel:
    def __init__(self, result: ModerationDecision) -> None:
        self._result = result

    def with_structured_output(self, _schema):
        return _FakeStructuredChain(self._result)


@pytest.mark.asyncio
async def test_moderation_agent_marks_relevant_query() -> None:
    agent = ModerationAgent(
        name="moderation_agent",
        llm=_FakeChatModel(
            ModerationDecision(
                is_relevant=True,
                reason="Query is in cybersecurity scope.",
            )
        ),
    )
    state = {"messages": [HumanMessage(content="How to detect phishing emails?")]}

    result = await agent(state)

    assert result["moderation_result"].is_relevant is True
    assert "cybersecurity" in result["moderation_result"].reason.lower()


@pytest.mark.asyncio
async def test_moderation_agent_marks_irrelevant_query() -> None:
    agent = ModerationAgent(
        name="moderation_agent",
        llm=_FakeChatModel(
            ModerationDecision(
                is_relevant=False,
                reason="Out of scope.",
            )
        ),
    )
    state = {"messages": [HumanMessage(content="Tell me a joke about cats.")]}

    result = await agent(state)

    assert result["moderation_result"].is_relevant is False
    assert result["moderation_result"].reason == "Out of scope."

