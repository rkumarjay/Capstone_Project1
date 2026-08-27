"""Central configuration for InsightForge.

Every tunable lives here so a grader can retarget the model, the embedding
backend, or the data file without touching application code.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

SALES_DATA_PATH = Path(os.getenv("INSIGHTFORGE_DATA", DATA_DIR / "sales_data.csv"))
FAISS_INDEX_DIR = ARTIFACTS_DIR / "faiss_index"

# The capstone brief is provider-neutral; Claude is our choice, swappable here.
LLM_MODEL = os.getenv("INSIGHTFORGE_MODEL", "claude-opus-5")
EMBEDDING_MODEL = os.getenv(
    "INSIGHTFORGE_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# Retrieval sizing.
SEMANTIC_K = 6          # documents pulled by vector similarity
MAX_CONTEXT_DOCS = 14   # hard cap handed to the LLM

CURRENCY = "$"

for _d in (REPORTS_DIR, ARTIFACTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def has_api_key() -> bool:
    """True when an Anthropic credential is present in the environment."""
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def money(value: float) -> str:
    return f"{CURRENCY}{value:,.2f}"
