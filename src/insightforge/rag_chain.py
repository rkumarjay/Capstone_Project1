"""Steps 5 and 6 - RAG system setup and memory integration.

InsightForgeAssistant wires the custom retriever, the three chained prompts, and
a conversation memory into one object that the Streamlit UI and the evaluation
harness both drive.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from .analyzer import SalesAnalyzer
from .config import LLM_MODEL, has_api_key
from .knowledge_base import KnowledgeBase
from .prompts import ANSWER_PROMPT, CONDENSE_PROMPT, RECOMMEND_PROMPT
from .retriever import InsightForgeRetriever, format_documents


def build_llm(model: str | None = None, **kwargs) -> BaseChatModel:
    """Construct the chat model.

    Note: Claude Opus 5 rejects sampling parameters (temperature/top_p/top_k),
    so none are passed here.
    """
    from langchain_anthropic import ChatAnthropic

    if not has_api_key():
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    kwargs.setdefault("max_tokens", 2048)
    return ChatAnthropic(model=model or LLM_MODEL, **kwargs)


def message_text(message: Any) -> str:
    """Flatten an AIMessage's content to plain text.

    Thinking-capable models return a list of content blocks rather than a
    string, so reading `.content` directly is not safe.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts).strip()
    return str(content).strip()


@dataclass
class ConversationMemory:
    """Step 6 - a windowed buffer of prior turns, injected into every prompt."""

    max_turns: int = 6
    turns: list[tuple[str, str]] = field(default_factory=list)

    def add(self, question: str, answer: str) -> None:
        self.turns.append((question, answer))
        self.turns = self.turns[-self.max_turns:]

    def as_text(self) -> str:
        if not self.turns:
            return "(no previous turns)"
        return "\n".join(
            f"User: {q}\nInsightForge: {a}" for q, a in self.turns
        )

    def clear(self) -> None:
        self.turns.clear()

    def __len__(self) -> int:
        return len(self.turns)


class InsightForgeAssistant:
    """The full RAG pipeline: condense -> retrieve -> answer -> recommend."""

    def __init__(
        self,
        analyzer: SalesAnalyzer,
        knowledge_base: KnowledgeBase,
        llm: BaseChatModel | None = None,
        *,
        memory: ConversationMemory | None = None,
        recommend: bool = True,
    ):
        self.analyzer = analyzer
        self.kb = knowledge_base
        self.retriever = InsightForgeRetriever(kb=knowledge_base)
        self.llm = llm if llm is not None else build_llm()
        # Not `memory or ...`: ConversationMemory defines __len__, so an empty
        # (but caller-owned) memory is falsy and would be silently replaced.
        self.memory = memory if memory is not None else ConversationMemory()
        self.recommend = recommend

    # ------------------------------------------------------------------ build
    @classmethod
    def from_dataframe(cls, df, *, use_embeddings: bool = True, **kwargs):
        analyzer = SalesAnalyzer(df)
        kb = KnowledgeBase.from_analyzer(analyzer, use_embeddings=use_embeddings)
        return cls(analyzer, kb, **kwargs)

    # -------------------------------------------------------------- pipeline
    def condense(self, question: str) -> str:
        """Resolve a follow-up against memory. Skipped on the first turn."""
        if not self.memory.turns:
            return question
        msg = self.llm.invoke(
            CONDENSE_PROMPT.format_messages(
                history=self.memory.as_text(), question=question
            )
        )
        return message_text(msg) or question

    def retrieve(self, question: str) -> list[Document]:
        return self.retriever.invoke(question)

    def ask(self, question: str, *, use_memory: bool = True) -> dict:
        """Answer one question and return the answer plus its provenance."""
        standalone = self.condense(question) if use_memory else question
        docs = self.retrieve(standalone)
        context = format_documents(docs)

        answer = message_text(self.llm.invoke(ANSWER_PROMPT.format_messages(
            context=context,
            history=self.memory.as_text() if use_memory else "(memory disabled)",
            question=standalone,
        )))

        recommendations = ""
        if self.recommend:
            recommendations = message_text(self.llm.invoke(
                RECOMMEND_PROMPT.format_messages(context=context, answer=answer)
            ))

        if use_memory:
            self.memory.add(question, answer)

        return {
            "question": question,
            "standalone_question": standalone,
            "answer": answer,
            "recommendations": recommendations,
            "sources": [d.page_content for d in docs],
            "source_metadata": [d.metadata for d in docs],
            "retrieval_trace": dict(self.retriever.last_trace),
        }

    def reset(self) -> None:
        self.memory.clear()
