"""Р‘Р°Р·РѕРІС‹Р№ РєР»Р°СЃСЃ Р°РіРµРЅС‚Р°."""

from abc import ABC
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from src.application.graph.state import GraphState
from src.settings.app_settings import settings


class BaseAgent(ABC):
    def __init__(self, name: str, llm: BaseChatModel) -> None:
        self.name = name
        self.llm = llm

    def load_prompt(self) -> str:
        prompt_path = Path(settings.PROMPTS_PATH) / f"{self.name}.txt"
        return prompt_path.read_text(encoding="utf-8")

    @staticmethod
    def extract_last_user_query(state: GraphState) -> str:
        messages = state.get("messages", [])
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                return str(message.content)
        return ""
