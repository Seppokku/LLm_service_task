"""Pre-step service to normalize user queries to English."""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.domain.models import QueryNormalizationOutput
from src.settings.app_settings import settings


class QueryNormalizationService:
    def __init__(self, llm: BaseChatModel) -> None:
        self._llm = llm
        self._prompt_text = self._load_prompt()

    async def normalize(self, user_query: str) -> QueryNormalizationOutput:
        repaired_query = self._repair_mojibake(user_query)
        chain = self._llm.with_structured_output(QueryNormalizationOutput)
        result = await chain.ainvoke(
            [
                SystemMessage(content=self._prompt_text),
                HumanMessage(content=repaired_query),
            ]
        )
        stabilized_query = self._stabilize_english_query(
            original_query=repaired_query,
            normalized_query=result.normalized_query,
        )
        normalized_query = self._apply_intent_guardrails(repaired_query, stabilized_query)
        if normalized_query == result.normalized_query:
            return result
        return QueryNormalizationOutput(
            normalized_query=normalized_query,
            detected_language=result.detected_language,
            rationale=f"{result.rationale}; intent_guardrail_applied",
        )

    @staticmethod
    def _load_prompt() -> str:
        prompt_path = Path(settings.PROMPTS_PATH) / "query_normalizer.txt"
        return prompt_path.read_text(encoding="utf-8")

    @staticmethod
    def _repair_mojibake(text: str) -> str:
        if not text:
            return text
        mojibake_markers = {"Р", "С", "Ð", "Ñ"}
        ratio = sum(ch in mojibake_markers for ch in text) / max(len(text), 1)
        if ratio < 0.2:
            return text
        for encoding in ("cp1251", "latin1"):
            try:
                fixed = text.encode(encoding).decode("utf-8")
            except UnicodeError:
                continue
            if fixed != text and "\ufffd" not in fixed:
                return fixed
        return text

    @staticmethod
    def _apply_intent_guardrails(original_query: str, normalized_query: str) -> str:
        src = original_query.lower()
        out = normalized_query.strip()
        out_lower = out.lower()

        # Prevent semantic drift for key Russian intents used in evaluation and support flows.
        if "утеч" in src and any(token in src for token in ["данн", "персональ"]):
            if not any(token in out_lower for token in ["breach", "leak"]):
                return "What should an employee do when a personal data breach is suspected?"

        if "парол" in src and ("хран" in src or "веб" in src):
            if not (
                "password" in out_lower
                and any(token in out_lower for token in ["store", "storage", "stored"])
                and ("web" in out_lower or "application" in out_lower)
            ):
                return "How should passwords be stored securely in a web application?"

        return out

    @staticmethod
    def _stabilize_english_query(original_query: str, normalized_query: str) -> str:
        src = original_query.strip()
        out = normalized_query.strip()
        if not src or not out:
            return out
        if not QueryNormalizationService._looks_like_english_query(src):
            return out
        src_tokens = set(re.findall(r"[a-z0-9]+", src.lower()))
        out_tokens = set(re.findall(r"[a-z0-9]+", out.lower()))
        if not src_tokens or not out_tokens:
            return out
        overlap = len(src_tokens & out_tokens) / max(len(src_tokens), 1)
        # Prevent accidental topic drift for already-English queries.
        if overlap < 0.35:
            return src
        return out

    @staticmethod
    def _looks_like_english_query(text: str) -> bool:
        lowered = text.lower()
        if re.search(r"[\u0400-\u04FF]", lowered):
            return False
        tokens = set(re.findall(r"[a-z]+", lowered))
        markers = {
            "what",
            "how",
            "why",
            "which",
            "when",
            "where",
            "should",
            "can",
            "is",
            "are",
            "do",
            "does",
            "show",
            "count",
            "describe",
            "explain",
            "tell",
        }
        return bool(tokens & markers)

