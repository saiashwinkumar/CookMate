"""Non-truncating Ollama embeddings for source documents and search queries."""

from collections.abc import Iterable, Sequence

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


def embed(texts: Sequence[str]) -> list[list[float]]:
    """Embed a single batch and require one vector for each input."""
    if not texts:
        return []
    result = ollama.embed(model=settings.EMBEDDING_MODEL, input=list(texts), truncate=False)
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
