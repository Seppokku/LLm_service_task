"""Сборка мультиагентного графа."""

from functools import lru_cache

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from src.application.agents.moderation_agent import ModerationAgent
from src.application.agents.rag_agent import RagAgent
from src.application.agents.writer_agent import WriterAgent
from src.application.graph.state import GraphState
from src.application.tools.document_stats_tool import DocumentStatsTool
from src.application.tools.vector_search_tool import VectorSearchTool
from src.infrastructure.llm.factory import get_chat_model
from src.infrastructure.vector_db.qdrant_gateway import QdrantGateway

_gateway: QdrantGateway | None = None


def get_gateway() -> QdrantGateway:
    global _gateway
    if _gateway is None:
        _gateway = QdrantGateway()
    return _gateway


def _moderation_router(state: GraphState) -> str:
    moderation_result = state.get("moderation_result")
    if moderation_result and moderation_result.is_relevant:
        return "rag_agent"
    return "writer_agent"


def _rag_router(state: GraphState) -> str:
    messages = state.get("messages", [])
    if not messages:
        return "writer_agent"
    last_message = messages[-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return "writer_agent"


@lru_cache(maxsize=1)
def get_compiled_graph():
    gateway = get_gateway()
    tools = [VectorSearchTool(gateway), DocumentStatsTool(gateway)]

    moderation_agent = ModerationAgent(name="moderation_agent", llm=get_chat_model())
    rag_agent = RagAgent(llm=get_chat_model(), tools=tools)
    writer_agent = WriterAgent(name="writer_agent", llm=get_chat_model())

    graph = StateGraph(GraphState)
    graph.add_node("moderation_agent", moderation_agent)
    graph.add_node("rag_agent", rag_agent)
    graph.add_node("tools", ToolNode(tools=tools))
    graph.add_node("writer_agent", writer_agent)

    graph.add_edge(START, "moderation_agent")
    graph.add_conditional_edges(
        "moderation_agent",
        _moderation_router,
        {"rag_agent": "rag_agent", "writer_agent": "writer_agent"},
    )
    graph.add_conditional_edges(
        "rag_agent",
        _rag_router,
        {"tools": "tools", "writer_agent": "writer_agent"},
    )
    graph.add_edge("tools", "rag_agent")
    graph.add_edge("writer_agent", END)
    return graph.compile(checkpointer=MemorySaver())


async def close_graph_resources() -> None:
    gateway = get_gateway()
    await gateway.close()

