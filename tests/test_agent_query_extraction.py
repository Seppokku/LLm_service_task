from langchain_core.messages import AIMessage, HumanMessage

from src.application.agents.base_agent import BaseAgent


def test_extract_last_user_query_returns_last_human_message() -> None:
    state = {
        "messages": [
            HumanMessage(content="first"),
            AIMessage(content="assistant"),
            HumanMessage(content="last user message"),
        ]
    }

    query = BaseAgent.extract_last_user_query(state)
    assert query == "last user message"


def test_extract_last_user_query_handles_missing_human_messages() -> None:
    state = {"messages": [AIMessage(content="assistant only")]}
    query = BaseAgent.extract_last_user_query(state)
    assert query == ""

