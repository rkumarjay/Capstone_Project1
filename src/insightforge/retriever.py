"""Step 3 (part 2) - "Develop a custom retriever to extract relevant statistics".

The brief asks for a retriever that extracts *statistics*, so this is a hybrid:

  1. a deterministic pass that reads entities out of the question (products,
     regions, years, quarters, months, genders, age groups) and pulls exactly
     the matching stat documents by metadata, and
  2. a semantic pass over the FAISS index for free-form phrasing.

The overview documents are always injected, which is what stops the model
inventing headline figures when a question is vague.
"""
from __future__ import annotations

import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

from .config import MAX_CONTEXT_DOCS, SEMANTIC_K
from .knowledge_base import KnowledgeBase

YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
QUARTER_RE = re.compile(r"\b((?:19|20)\d{2})\s*[-\s]?\s*[Qq]([1-4])\b")
MONTH_RE = re.compile(r"\b((?:19|20)\d{2})-(0[1-9]|1[0-2])\b")
MONTH_NAMES = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}
AGE_HINTS = {
    "18-24": ["18-24", "18 to 24", "under 25", "youngest", "young"],
    "25-34": ["25-34", "25 to 34", "twenties", "thirties"],
    "35-44": ["35-44", "35 to 44"],
    "45-54": ["45-54", "45 to 54"],
    "55+": ["55+", "55 plus", "over 55", "oldest", "senior"],
}


class InsightForgeRetriever(BaseRetriever):
    """Hybrid statistic retriever over the InsightForge knowledge base."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    kb: KnowledgeBase
    semantic_k: int = SEMANTIC_K
    max_docs: int = MAX_CONTEXT_DOCS
    always_include_overview: bool = True
    last_trace: dict[str, Any] = Field(default_factory=dict)

    # ------------------------------------------------------------- entrypoint
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun | None = None
    ) -> list[Document]:
        selected: list[Document] = []
        seen: set[str] = set()
        trace: dict[str, Any] = {"keyword": 0, "semantic": 0, "overview": 0}

        def push(docs: list[Document], bucket: str) -> None:
            for d in docs:
                key = d.page_content
                if key not in seen:
                    seen.add(key)
                    selected.append(d)
                    trace[bucket] += 1

        if self.always_include_overview:
            push(self.kb.by_metadata(scope="overview"), "overview")

        push(self._keyword_documents(query), "keyword")

        remaining = max(self.max_docs - len(selected), 0)
        if remaining:
            push(self.kb.similarity_search(query, k=min(self.semantic_k, remaining)),
                 "semantic")

        trace["returned"] = len(selected[: self.max_docs])
        trace["semantic_enabled"] = self.kb.semantic_enabled
        self.last_trace = trace
        return selected[: self.max_docs]

    # --------------------------------------------------------- keyword routing
    def _keyword_documents(self, query: str) -> list[Document]:
        q = query.lower()
        docs: list[Document] = []

        products = [p for p in self._values("product")
                    if p.lower() in q or p.lower().replace("widget ", "") == q.strip()]
        regions = [r for r in self._values("region") if r.lower() in q]
        genders = [g for g in self._values("gender") if g.lower() in q]

        for p in products:
            docs += self.kb.by_metadata(topic="product", key=p)
        for r in regions:
            docs += self.kb.by_metadata(topic="region", key=r)
        for g in genders:
            docs += self.kb.by_metadata(topic="gender", key=g)

        # product x region: naming both pulls the exact cell. Naming one side
        # while asking about the other ("which product sold best in the West?")
        # pulls that whole row or column, so the answer can rank within it.
        for p in products:
            for r in regions:
                docs += self.kb.by_metadata(topic="product_region", key=f"{p}|{r}")
        cells = self.kb.by_metadata(topic="product_region")
        if regions and not products and any(w in q for w in ("product", "widget")):
            docs += [d for d in cells if d.metadata["key"].split("|")[1] in regions]
        if products and not regions and "region" in q:
            docs += [d for d in cells if d.metadata["key"].split("|")[0] in products]

        for m in QUARTER_RE.finditer(query):
            docs += self.kb.by_metadata(topic="quarter", key=f"{m.group(1)}-Q{m.group(2)}")
        for m in MONTH_RE.finditer(query):
            docs += self.kb.by_metadata(topic="month", key=f"{m.group(1)}-{m.group(2)}")
        for name, num in MONTH_NAMES.items():
            if name in q:
                for y in YEAR_RE.finditer(query):
                    docs += self.kb.by_metadata(topic="month", key=f"{y.group(0)}-{num}")
        for m in YEAR_RE.finditer(query):
            docs += self.kb.by_metadata(topic="year", key=m.group(0))

        for group, hints in AGE_HINTS.items():
            if any(h in q for h in hints):
                docs += self.kb.by_metadata(topic="age_group", key=group)

        if any(w in q for w in ("segment", "demographic", "gender", "age")):
            docs += self.kb.by_metadata(topic="age_group")[:5]
        if any(w in q for w in ("satisfaction", "satisfied", "happy", "rating")):
            docs += self.kb.by_metadata(topic="satisfaction_band")
        if any(w in q for w in ("day of week", "weekday", "weekend", "monday", "friday")):
            docs += self.kb.by_metadata(topic="day_of_week")
        if any(w in q for w in ("all products", "each product", "compare products",
                                "which product", "best product", "product performance")):
            docs += self.kb.by_metadata(topic="product")
        if any(w in q for w in ("all regions", "each region", "compare regions",
                                "which region", "best region", "regional")):
            docs += self.kb.by_metadata(topic="region")
        return docs

    def _values(self, topic: str) -> list[str]:
        return [d.metadata["key"] for d in self.kb.by_metadata(topic=topic)]


def format_documents(docs: list[Document]) -> str:
    """Render retrieved documents as the numbered context block the prompt expects."""
    return "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, 1))
