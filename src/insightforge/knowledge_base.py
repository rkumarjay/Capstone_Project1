"""Step 2 - Knowledge base creation.

Turns the analyzer's numeric output into embedded, retrievable documents.
Embeddings are local (sentence-transformers) so the project needs no second
API key; if that model cannot load, the KB still works and the retriever falls
back to its deterministic keyword path.
"""
from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.documents import Document

from .analyzer import SalesAnalyzer
from .config import EMBEDDING_MODEL, FAISS_INDEX_DIR

log = logging.getLogger(__name__)


class KnowledgeBase:
    """Holds the stat documents plus an optional FAISS index over them."""

    def __init__(self, documents: list[Document], vectorstore=None):
        self.documents = documents
        self.vectorstore = vectorstore

    # ------------------------------------------------------------------ build
    @classmethod
    def from_analyzer(
        cls,
        analyzer: SalesAnalyzer,
        *,
        use_embeddings: bool = True,
        cache_dir: Path | None = FAISS_INDEX_DIR,
    ) -> "KnowledgeBase":
        documents = [
            Document(page_content=d["text"], metadata=d["metadata"])
            for d in analyzer.to_documents()
        ]
        vectorstore = None
        if use_embeddings:
            vectorstore = _build_vectorstore(documents, cache_dir)
        return cls(documents, vectorstore)

    # ----------------------------------------------------------------- access
    @property
    def semantic_enabled(self) -> bool:
        return self.vectorstore is not None

    def by_metadata(self, **filters) -> list[Document]:
        """Exact-match metadata lookup - the deterministic half of retrieval."""
        out = []
        for doc in self.documents:
            if all(doc.metadata.get(k) == v for k, v in filters.items()):
                out.append(doc)
        return out

    def similarity_search(self, query: str, k: int) -> list[Document]:
        if self.vectorstore is None:
            return []
        return self.vectorstore.similarity_search(query, k=k)

    def summary(self) -> dict:
        topics: dict[str, int] = {}
        for d in self.documents:
            topics[d.metadata.get("topic", "unknown")] = (
                topics.get(d.metadata.get("topic", "unknown"), 0) + 1
            )
        return {
            "documents": len(self.documents),
            "topics": dict(sorted(topics.items())),
            "semantic_enabled": self.semantic_enabled,
            "embedding_model": EMBEDDING_MODEL if self.semantic_enabled else None,
        }


def _build_vectorstore(documents: list[Document], cache_dir: Path | None):
    """Build (or load) a FAISS index. Returns None if embeddings are unavailable."""
    try:
        from langchain_community.vectorstores import FAISS
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:  # pragma: no cover - depends on optional extras
        log.warning("Embedding stack unavailable (%s); using keyword retrieval only.", exc)
        return None

    try:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        if cache_dir is not None and (cache_dir / "index.faiss").exists():
            return FAISS.load_local(
                str(cache_dir), embeddings, allow_dangerous_deserialization=True
            )
        store = FAISS.from_documents(documents, embeddings)
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            store.save_local(str(cache_dir))
        return store
    except Exception as exc:  # network/model-download failures shouldn't be fatal
        log.warning("Could not build FAISS index (%s); using keyword retrieval only.", exc)
        return None
