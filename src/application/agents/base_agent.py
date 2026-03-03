"""Базовый класс агента."""

from abc import ABC
from pathlib import Path

from langchain_core.language_models import BaseChatModel

from src.settings.app_settings import settings


class BaseAgent(ABC):
    def __init__(self, name: str, llm: BaseChatModel) -> None:
        self.name = name
        self.llm = llm

    def load_prompt(self) -> str:
        prompt_path = Path(settings.PROMPTS_PATH) / f"{self.name}.txt"
        return prompt_path.read_text(encoding="utf-8")

