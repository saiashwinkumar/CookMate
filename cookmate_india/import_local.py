"""Optional integration with the user's CookMate checkout. Run from its root."""

import argparse
import json
import time
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser
from .catalog import BASE, read_data
from .transform import clean, recipe_record

CACHE = BASE / "private"
NAME = "cookmate_india_ollama_v1"
FULL = NAME + "_steps"
ALLOWED = {"www.indianhealthyrecipes.com", "www.vegrecipesofindia.com"}
AGENT = "CookMate/0.1"
POLICY = {}
BLOCKED = set()


def fetch(url):
    import requests
    from recipe_scrapers import scrape_html

    host = urlsplit(url).netloc
    if host not in ALLOWED or urlsplit(url).scheme != "https" or host in BLOCKED:
        raise ValueError("Host unavailable or not approved")

    def download(target):
        r = requests.get(
            target, headers={"User-Agent": AGENT}, timeout=30, allow_redirects=False
        )
        if r.status_code in (401, 403, 429, 503):
            BLOCKED.add(host)
        r.raise_for_status()
        if r.status_code != 200:
            raise ValueError(f"Unexpected HTTP {r.status_code}, inspect URL manually")
        return r.content.decode("utf-8")

    if host not in POLICY:
        policy = RobotFileParser()
        policy.parse(download("https://" + host + "/robots.txt").splitlines())
        POLICY[host] = policy
    rules = POLICY[host]
    if not rules.can_fetch(AGENT, url):
        raise ValueError("Access disallowed by robots.txt")
    time.sleep(max(2, rules.crawl_delay(AGENT) or 0))
    raw = scrape_html(download(url), org_url=url).to_json()
    return dict(raw, source_url=url)


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def as_document(row, with_steps=False):
    d = dict(row)
    d.pop("embedding_model")
    d["text"] = d["search_hint"] + "\n" + d["text"]
    d.update(
        recipe_name=d["title"],
        kind="recipe",
        pageid=d["id"],
        recipe_id=d["id"],
        credit=d["author"],
        publisher=d["source"],
        source=d["url"],
    )
    if with_steps:
        path = CACHE / "cards" / (d["id"] + ".json")
        raw = (
            json.loads(path.read_text(encoding="utf-8"))
            if path.exists()
            else fetch(d["url"])
        )
        current = recipe_record(raw, d["category"])
        if any(
            d[f] != current[f]
            for f in ("id", "revision_id", "yield_text", "minutes", "title")
        ):
            raise ValueError(
                "Source card has changed. Review this URL separately before using it."
            )
        steps = [clean(t) for t in raw["instructions_list"] if clean(t)]
        if not path.exists():
            save(path, json.dumps(raw, ensure_ascii=False))
        d["instructions"] = steps
        d["text"] = "\n".join(
            [
                d["category"],
                d["search_hint"],
                f"Reported yield: {d['yield_text']}",
                f"Total minutes: {d['minutes']}",
                "Ingredients:",
                *d["ingredients"],
                "Instructions:",
                *[f"{i}. {t}" for i, t in enumerate(steps, 1)],
            ]
        )
    return d


def structured_path(row):
    return CACHE / "structured" / (row["id"] + ".json")


def structure(row):
    from cookmate_schema import StructuredRecipe
    from src.ingestion.extraction import extract_recipe

    p = structured_path(row)
    result = (
        StructuredRecipe.model_validate_json(p.read_text(encoding="utf-8"))
        if p.exists()
        else extract_recipe(row)
    )
    if (
        str(result.metadata.revision_id) != row["revision_id"]
        or not result.instructions
        or not result.ingredients
    ):
        raise ValueError("Review structured recipe before using it")
    if not p.exists():
        save(p, result.model_dump_json(indent=2))
    return result


def load_indian_catalog(client):
    """Use in a dedicated Indian recipe session after importing with --guided."""
    from cookmate_schema import StructuredRecipe
    from src.config import settings
    from src.retrieval.catalog import build_catalog

    data, _ = read_data()
    rows = [r for r in data if structured_path(r).is_file()]
    if not rows:
        raise ValueError("No guided recipes found. Run --guided first.")
    recipes = [
        StructuredRecipe.model_validate_json(
            structured_path(r).read_text(encoding="utf-8")
        )
        for r in rows
    ]
    points = client.retrieve(
        FULL, ids=[r["id"] for r in rows], with_vectors=True, with_payload=True
    )
    vectors = {
        p.id: p.vector
        for p in points
        if p.payload["embedding_model"] == settings.EMBEDDING_MODEL
        and p.payload["revision_id"]
        == next(r["revision_id"] for r in rows if p.id == r["id"])
    }
    if len(vectors) != len(rows):
        raise ValueError(
            "Guided cache and local collection disagree. Re-run the import."
        )
    verified = {r["id"]: {"total_minutes": r["minutes"]} for r in rows}
    return build_catalog(
        rows,
        [vectors[r["id"]] for r in rows],
        recipes,
        client=client,
        verified=verified,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=200, help="Total count, alternating publishers"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Fetch and index ordered publisher steps for authorized local use",
    )
    parser.add_argument(
        "--guided",
        action="store_true",
        help="Implies --full and calls the configured extraction LLM",
    )
    args = parser.parse_args()
    if not 1 <= args.limit <= 200:
        parser.error("Choose 1 to 200")
    from src.retrieval.qdrant import open_client, index_docs

    data, _ = read_data()
    order = [d for pair in zip(data[:100], data[100:]) for d in pair][: args.limit]
    full = args.guided or args.full
    name = FULL if full else NAME
    failures = []
    client = open_client()
    try:
        for i in range(0, len(order), 5):
            batch = []
            for r in order[i : i + 5]:
                try:
                    batch.append(as_document(r, full))
                except Exception as exc:
                    failures.append((r["url"], str(exc)))
                    print("Skipped", *failures[-1])
            if not batch:
                continue
            total = index_docs(client, name, batch, batch_size=2)
            print(name, total, "indexed")
            if args.guided:
                for d in batch:
                    try:
                        structure(d)
                    except Exception as exc:
                        failures.append((d["url"], str(exc)))
                        print("Guided extraction failed", *failures[-1])
    finally:
        client.close()
    if failures:
        save(CACHE / "failures.json", json.dumps(failures, indent=2))
        raise SystemExit(
            f"{len(failures)} failures. See private/failures.json and retry after review."
        )
    print("Completed", len(order), "recipes in", name)


if __name__ == "__main__":
    main()
