"""Provenance and recorded model inputs for repeatable CookMate experiments."""

import hashlib
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cookmate_schema import RECIPE_EXTRACTION_VERSION
from src.agents.review import AgentTools
from src.config import settings

RECORDINGS = Path(__file__).parent / "recordings"


def run_record(parameters: dict, *datasets: Path) -> dict:
    """Capture the selected settings and content fingerprints at execution time."""
    return {
        "UTC": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "Configured provider": settings.PRIMARY_LLM_PROVIDER,
        "Configured LLM": settings.PRIMARY_LLM_MODEL,
        "Configured embedding model": settings.EMBEDDING_MODEL,
        "Extraction schema": RECIPE_EXTRACTION_VERSION,
        "Collection": settings.RECIPE_COLLECTION,
        **{
            f"{path.name} · SHA-256": hashlib.sha256(path.read_bytes()).hexdigest()
            for path in datasets
        },
        **parameters,
    }


def recorded_review() -> dict:
    """Load raw Ollama response text and the configuration used for its capture."""
    return json.loads((RECORDINGS / "review_replies.json").read_text(encoding="utf-8"))


@contextmanager
def replay_queries(*, aliases=None):
    """Supply recorded vectors only at the query embedding boundary."""
    with np.load(RECORDINGS / "query_vectors.npz", allow_pickle=False) as data:
        vectors = dict(zip(data["queries"].tolist(), data["vectors"].tolist(), strict=True))

    def get_vector(query: str) -> list[float]:
        prefix, separator, message = query.rpartition("\nQuery: ")
        if separator and aliases and message in aliases:
            query = prefix + separator + aliases[message]
        if query not in vectors:
            raise ValueError(f"No recorded vector for {query!r}. Use live embeddings.")
        return vectors[query]

    with patch("src.retrieval.qdrant.embed_query", new=get_vector):
        yield


@contextmanager
def replay_review():
    """Replay single-turn model text through the current validators and decision logic."""
    replies = recorded_review()["replies"]

    def reply(self, instructions, data, schema=None):
        message = data["message"]
        if data["pending_request"] or data["version"] != 0 or message not in replies:
            raise ValueError(f"No matching single-turn recording for {message!r}.")
        return replies[message]["content"]

    with patch.object(AgentTools, "_chat", new=reply):
        yield
