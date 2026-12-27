"""Qdrant collection lifecycle, page upserts and semantic search."""

from collections.abc import Sequence
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from src.config import settings
from src.retrieval.embeddings import embed, embed_query, generate_embeddings, prepare_chunks


def open_client(path: Path = settings.QDRANT_PATH) -> QdrantClient:
    """Open the local store. The caller owns and closes this client."""
    return QdrantClient(path=str(path))


def _ensure_collection(client: QdrantClient, name: str, size: int) -> None:
    distance = models.Distance(settings.DISTANCE_METRIC)
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=size, distance=distance),
        )
    else:
        config = client.get_collection(name).config.params.vectors
        if config.size != size or config.distance != distance:
            raise ValueError(f"{name} is incompatible with {size}-dimensional {distance} vectors.")


def index_docs(
    client: QdrantClient,
    collection: str,
    docs: Sequence[dict],
    batch_size: int = settings.EMBEDDING_BATCH_SIZE,
    *,
    preserve_fields: Sequence[str] = (),
) -> int:
    """Upsert changed documents with stable IDs, allowing interrupted jobs to resume."""
    if batch_size < 1:
        raise ValueError("Use a positive embedding batch size.")
    if len({doc["key"] for doc in docs}) != len(docs):
        raise ValueError("Each document must have a unique key within the batch.")
    if not docs:
        return 0
    ids = [str(uuid5(NAMESPACE_URL, doc["key"])) for doc in docs]
    existing = {}
    if client.collection_exists(collection):
        existing = {
            point.id: point.payload for point in client.retrieve(collection, ids, with_payload=True)
        }
    changed = []
    for point_id, doc in zip(ids, docs, strict=True):
        payload = {**doc, "embedding_model": settings.EMBEDDING_MODEL}
        previous = existing.get(point_id) or {}
        if previous.get('revision_id') == payload.get('revision_id'):
            for field in preserve_fields:
                if field not in payload and field in previous:
                    payload[field] = previous[field]
        if previous == payload:
            continue
        if previous and all(previous.get(field) == payload.get(field) for field in ('title', 'text', 'embedding_model')):
            client.overwrite_payload(collection, payload, points=[point_id])
        else:
            changed.append((point_id, payload))
    for start in range(0, len(changed), batch_size):
        batch = changed[start : start + batch_size]
        vectors = embed([f"{doc['title']}\n{doc['text']}" for _, doc in batch])
        if start == 0:
            _ensure_collection(client, collection, len(vectors[0]))
        points = [
            models.PointStruct(id=point_id, vector=vector, payload=doc)
            for (point_id, doc), vector in zip(batch, vectors, strict=True)
        ]
        client.upsert(collection_name=collection, points=points, wait=True)
        print(f"{collection}: {start + len(batch)}/{len(changed)} changed documents")
    return client.count(collection_name=collection, exact=True).count


def collection_docs(client: QdrantClient, collection: str) -> list[dict]:
    """Read saved payloads for offline inspection, including all scroll pages."""
    documents = []
    offset = None
    while True:
        points, offset = client.scroll(collection, offset=offset, limit=128, with_payload=True)
        documents.extend(p.payload for p in points)
        if offset is None:
            return documents


def instructed_query(collection: str, question: str) -> str:
    """Use the embedding task specific to this collection."""
    tasks = {
        settings.INDIA_RECIPE_COLLECTION: "Find recipes matching the requested dish or ingredients.",
        settings.INDIA_TIPS_COLLECTION: "Find cooking guidance that explains or solves the user's problem.",
        settings.RAG_RECIPE_COLLECTION: "Find recipes matching the requested dish or ingredients.",
        settings.CULINARY_COLLECTION: "Find cooking guidance that explains or solves the user's problem.",
    }
    if collection not in tasks:
        raise ValueError(f"Unknown RAG collection: {collection}")
    return f"Instruct: {tasks[collection]}\nQuery: {question}"


def search(
    client: QdrantClient,
    collection: str,
    question: str,
    k: int = settings.RAG_SOURCE_COUNT,
    max_minutes: int | None = None,
) -> list[models.ScoredPoint]:
    """Rank recipes or guidance, excluding unknown durations for a timed request."""
    filters = None
    if max_minutes is not None:
        filters = models.Filter(
            must=[models.FieldCondition(key="minutes", range=models.Range(lte=max_minutes))]
        )
    return client.query_points(
        collection_name=collection,
        query=embed_query(instructed_query(collection, question)),
        query_filter=filters,
        limit=k,
        with_payload=True,
    ).points


def index_recipes(
    client: QdrantClient, chunks: Sequence[dict], embeddings: Sequence[Sequence[float]]
) -> int:
    """Upsert page IDs and return the exact collection size."""
    name = settings.RECIPE_COLLECTION
    points = [
        models.PointStruct(
            id=chunk["id"],
            vector=list(vector),
            payload={
                key: chunk[key] for key in ("recipe_name", "text", "source", "url", "revision_id")
            },
        )
        for chunk, vector in zip(chunks, embeddings, strict=True)
    ]
    if not points:
        return 0
    _ensure_collection(client, name, len(embeddings[0]))
    client.upsert(collection_name=name, points=points, wait=True)
    return client.count(collection_name=name, exact=True).count


def sync_wikibooks(client: QdrantClient, documents: Sequence[dict]) -> int:
    """Extend the graph's numeric page-ID index without re-embedding saved revisions."""
    name = settings.RECIPE_COLLECTION
    chunks = prepare_chunks(documents)
    if client.collection_exists(name):
        saved = client.retrieve(name, [c["id"] for c in chunks], with_payload=True)
        revisions = {p.id: p.payload["revision_id"] for p in saved}
        chunks = [c for c in chunks if revisions.get(c["id"]) != c["revision_id"]]
        if not chunks:
            return client.count(collection_name=name, exact=True).count
    return index_recipes(client, chunks, generate_embeddings(chunks))


def search_recipes(
    client: QdrantClient,
    query: str,
    *,
    limit: int = settings.RETRIEVAL_TOP_K,
    ids: list[int | str] | None = None,
    with_payload: bool = True,
) -> list[models.ScoredPoint]:
    """Search an optional subset of page IDs with one query embedding."""
    filters = {}
    if ids is not None:
        if not ids:
            return []
        filters["query_filter"] = models.Filter(must=[models.HasIdCondition(has_id=ids)])
    return client.query_points(
        collection_name=settings.RECIPE_COLLECTION,
        query=embed_query(query),
        limit=limit,
        with_payload=with_payload,
        **filters,
    ).points
