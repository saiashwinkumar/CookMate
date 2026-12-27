"""Run from the folder's parent with python -m cookmate_india.catalog."""

import argparse, json, re
from collections import Counter
from pathlib import Path
import numpy as np
from qdrant_client import QdrantClient, models
from .transform import CATEGORIES, QUOTAS

BASE = Path(__file__).resolve().parent
COLLECTION = "cookmate_india_qwen3_onnx_v1"
PROMPT = "Instruct: Find recipes matching the requested dish or ingredients.\nQuery: "


def read_data():
    data = [
        json.loads(line)
        for line in (BASE / "recipes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    with np.load(BASE / "index.npz", allow_pickle=False) as archive:
        ids = archive["ids"].tolist()
        vectors = archive["vectors"]
    if len(data) != 200 or any(
        len({r[f] for r in data}) != 200 for f in ("id", "title", "url", "revision_id")
    ):
        raise ValueError("Missing or duplicate recipe")
    for source in ("Swasthi", "Dassana"):
        if Counter(d["category"] for d in data if d["source"] == source) != dict(
            zip(CATEGORIES, QUOTAS)
        ):
            raise ValueError("Unexpected category counts")
    if (
        ids != [d["id"] for d in data]
        or vectors.shape != (200, 1024)
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1)
    ):
        raise ValueError("Vector alignment or normalization error")
    return data, vectors


def populate(client, data, vectors):
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(
                size=1024, distance=models.Distance.COSINE
            ),
        )
    points = [
        models.PointStruct(id=d["id"], payload=d, vector=v.tolist())
        for d, v in zip(data, vectors, strict=True)
    ]
    client.upsert(COLLECTION, points, wait=True)


def terms(text):
    text = text.casefold().replace("cottage cheese", "paneer")
    synonyms = dict(
        palak="spinach",
        kadala="chickpea",
        chickpeas="chickpea",
        aloo="potato",
        peanuts="peanut",
        gajar="carrot",
        imli="tamarind",
        poondhu="garlic",
        curd="yogurt",
        potatoes="potato",
        carrots="carrot",
        lentils="lentil",
    )
    ignore = set(
        "i a the an in and of or with for south indian recipe make me some how do can".split()
    )
    return {synonyms.get(w, w) for w in re.findall(r"[a-z]+", text) if w not in ignore}


def rank(client, q, v, collection=COLLECTION):
    """Lightweight reranking for positive ingredient requests, not dietary filters."""
    hits = client.query_points(
        collection,
        query=v.tolist(),
        limit=200,
        with_payload=["title", "ingredients", "url", "search_hint"],
    ).points
    query = terms(q)

    def score(h):
        dish = terms(h.payload["title"] + " " + h.payload["search_hint"])
        ingredients = terms(" ".join(h.payload["ingredients"]))
        return h.score + (
            0.22 * len(query & (dish | ingredients)) + 0.25 * len(query & dish)
        ) / max(1, len(query))

    return hits, sorted(hits, key=score, reverse=True)


def verify(client, data, vectors):
    saved = client.retrieve(
        COLLECTION, [d["id"] for d in data], with_vectors=True, with_payload=True
    )
    points = {p.id: p for p in saved}
    if len(points) != len(data) or client.count(COLLECTION, exact=True).count != len(
        data
    ):
        raise ValueError("Qdrant count mismatch")
    for d, v in zip(data, vectors, strict=True):
        point = points[d["id"]]
        if point.payload != d or not np.allclose(point.vector, v, atol=1e-6):
            raise ValueError("Readback failed for " + d["url"])
    print("Qdrant readback verified:", len(points))
    rows = []
    for case, v in zip(
        json.loads((BASE / "tests.json").read_text()),
        np.load(BASE / "queries.npy"),
        strict=True,
    ):
        raw, ordered = rank(client, case["question"], v)

        def pos(seq):
            return 1 + next(i for i, h in enumerate(seq) if h.id == case["expected_id"])

        rows.append(
            {
                **case,
                "dense_rank": pos(raw),
                "hybrid_rank": pos(ordered),
                "hybrid_first": ordered[0].payload["title"],
            }
        )
        print(
            case["question"], pos(raw), "->", pos(ordered), ordered[0].payload["title"]
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["test", "rebuild", "search"], default="test", nargs="?"
    )
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--query")
    parser.add_argument("--db", type=Path, default=BASE / "db")
    args = parser.parse_args()
    data, vectors = read_data()
    client = QdrantClient(path=str(args.db))
    try:
        if args.mode == "rebuild" or not client.collection_exists(COLLECTION):
            populate(client, data, vectors)
        if args.mode == "search":
            if not args.model_dir or not args.query:
                parser.error("Use --model-dir and --query")
            from .encoder import Encoder

            v = Encoder(args.model_dir).encode(PROMPT + args.query)
            for hit in rank(client, args.query, v)[1][:5]:
                print(hit.payload["title"], hit.payload["url"])
        else:
            verify(client, data, vectors)
    finally:
        client.close()


if __name__ == "__main__":
    main()
