"""Non-truncating Ollama embeddings for source documents and search queries."""

from collections.abc import Iterable, Sequence
from contextlib import closing

import numpy as np
import ollama

from src.config import settings


def prepare_chunks(documents: Iterable[dict]) -> list[dict]:
    chunks = []

    for document in documents:
        embedding_text = f"Recipe: {document['recipe_name']}\n\n{document['text']}"
        chunks.append(
            {
                "id": document["recipe_id"],
                "recipe_name": document["recipe_name"],
                "text": embedding_text,
                "source": document["source"],
                "url": document["url"],
                "revision_id": document["revision_id"],
            }
        )

    return chunks


def embed(texts: Sequence[str], *, timeout: float | None = None) -> list[list[float]]:
    """Embed a single batch and require one vector for each input."""
    if not texts:
        return []
    args = dict(model=settings.EMBEDDING_MODEL, input=list(texts), truncate=False)
    if timeout is None:
        result = ollama.embed(**args)
    else:
        with closing(ollama.Client(timeout=timeout)) as client:
            result = client.embed(**args)
    vectors = result["embeddings"]
    if len(vectors) != len(texts):
        raise ValueError("Embedding response does not match the input batch size.")
    return vectors


def generate_embeddings(chunks: Sequence[dict]) -> list[list[float]]:
    """Embed document batches without truncating source text."""
    embeddings = []
    size = settings.EMBEDDING_BATCH_SIZE
    for i in range(0, len(chunks), size):
        texts = [chunk["text"] for chunk in chunks[i : i + size]]
        embeddings.extend(embed(texts))
    return embeddings


def embed_query(query: str) -> list[float]:
    return embed([query])[0]


def unit_vectors(texts: Sequence[str], *, timeout: float | None = None) -> dict[str, np.ndarray]:
    """Embed distinct passages in batches and normalize them for cosine comparisons."""
    unique = list(dict.fromkeys(texts))
    if not unique:
        return {}
    size = settings.EMBEDDING_BATCH_SIZE
    options = {'timeout': timeout} if timeout is not None else {}
    result = [vector for i in range(0, len(unique), size)
              for vector in embed(unique[i:i + size], **options)]
    vectors = np.asarray(result, dtype=float)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or (norms <= 0).any():
        raise ValueError('Invalid passage embedding.')
    return dict(zip(unique, vectors / norms[:, None], strict=True))
