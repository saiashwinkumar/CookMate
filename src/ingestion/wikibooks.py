"""Collect, clean and explicitly persist Wikibooks recipe pages."""

import json
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator

import httpx
from bs4 import BeautifulSoup

from src.config import settings
from src.ingestion.extraction import section_chunks


def _request(params: dict) -> dict:
    response = httpx.get(
        settings.API_URL,
        params=params,
        headers=settings.HEADERS,
        timeout=settings.REQUEST_TIMEOUT,
        follow_redirects=True,
    )
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        raise RuntimeError(data["error"])
    return data


def get_recipe_list(category: str, *, namespace: int = 102) -> list[dict]:
    """Collect all cookbook pages in a category, following continuations."""

    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "list": "categorymembers",
        "cmtitle": f"Category:{category}",
        "cmnamespace": namespace,
        "cmlimit": settings.CATEGORY_PAGE_SIZE,
    }

    records = []

    while True:
        data = _request(params)
        records.extend(data["query"]["categorymembers"])
        if "continue" not in data:
            break
        params.update(data["continue"])
        time.sleep(settings.REQUEST_INTERVAL)

    return records


def recipe_pages(categories: Iterable[str] = settings.RECIPE_CATEGORIES) -> list[dict]:
    """Walk regional subcategories once, deduplicating overlapping cookbook pages."""
    pending = list(dict.fromkeys(categories))
    pages = {}
    for category in pending:
        for row in get_recipe_list(category):
            pages.setdefault(row["pageid"], row)
        time.sleep(settings.REQUEST_INTERVAL)
        for row in get_recipe_list(category, namespace=14):
            name = row["title"].removeprefix("Category:")
            if name not in pending:
                pending.append(name)
        time.sleep(settings.REQUEST_INTERVAL)
    return list(pages.values())


def fetch_recipe(page_id: int) -> dict:
    """Fetch a page with its revision ID and HTML."""

    params = {
        "action": "parse",
        "pageid": int(page_id),
        "prop": "text|revid",
        "format": "json",
        "formatversion": 2,
    }

    data = _request(params)

    return data["parse"]


def clean_recipe(recipe: dict) -> dict:
    """Strip navigation and preserve revision-specific attribution."""

    soup = BeautifulSoup(recipe["text"], "html.parser")

    unwanted_elements = [
        "style",
        "script",
        ".mw-editsection",
        ".navbox",
        ".noprint",
        "#toc",
        ".mw-cite-backlink",
    ]

    for element in soup.select(", ".join(unwanted_elements)):
        element.decompose()

    text = soup.get_text(separator="\n", strip=True)

    title = recipe["title"].replace("Cookbook:", "")

    return {
        "recipe_id": recipe["pageid"],
        "recipe_name": title,
        "revision_id": recipe["revid"],
        "source": "Wikibooks",
        "url": f"https://en.wikibooks.org/w/index.php?oldid={recipe['revid']}",
        "text": text,
    }


def recipe_doc(document: dict) -> dict:
    """Keep one complete recipe and its source revision in the combined index."""
    return {
        "key": f"wiki:{document['recipe_id']}",
        "title": document["recipe_name"],
        "kind": "recipe",
        "pageid": document["recipe_id"],
        "revision_id": document["revision_id"],
        "text": document["text"],
        "source": document["url"],
        "credit": "Wikibooks contributors",
        "license": "CC BY-SA 4.0",
        "minutes": None,
    }


def technique_docs(page: dict) -> Iterator[dict]:
    """Separate cooking concepts by heading, excluding navigation and references."""
    soup = BeautifulSoup(page["text"], "html.parser")
    for tag in soup.select(
        "table, .mw-editsection, .reference, .reflist, .navbox, #toc, .noprint, style, script"
    ):
        tag.decompose()
    sections = defaultdict(list)
    heading = "Overview"
    for tag in soup.select("h2,h3,h4,p,ol > li,ul > li,dt,dd"):
        text = tag.get_text(" ", strip=True)
        if tag.name in ("h2", "h3", "h4"):
            heading = text or "Overview"
        elif text and not tag.find_parent(["li", "dd", "dt"]) and "Cookbook |" not in text:
            sections[heading].append(text)
    for heading, parts in sections.items():
        if heading.casefold() in {
            "references",
            "references and links",
            "see also",
            "external links",
            "bibliography",
            "contents",
            "index",
        }:
            continue
        if heading.casefold().startswith("recipes that call for"):
            continue
        for number, text in enumerate(section_chunks(parts), 1):
            suffix = f":{number}" if number > 1 else ""
            yield {
                "key": f"wiki:{page['pageid']}:{heading}{suffix}",
                "title": f"{page['title'].removeprefix('Cookbook:')} / {heading}",
                "kind": "cooking_technique",
                "pageid": page["pageid"],
                "revision_id": page["revid"],
                "section": heading,
                "part": number,
                "text": text,
                "source": f"https://en.wikibooks.org/w/index.php?oldid={page['revid']}",
                "credit": "Wikibooks contributors",
                "license": "CC BY-SA 4.0",
            }


def fetch_pages(
    pages: Iterable[dict], *, cached: Iterable[dict] = ()
) -> tuple[list[dict], list[dict]]:
    """Reuse saved revisions where available and report any failed page IDs."""
    saved = {page["pageid"]: page for page in cached}
    raw, failed = [], []
    for page_id in dict.fromkeys(row["pageid"] for row in pages):
        if page_id in saved:
            raw.append(saved[page_id])
            continue
        try:
            raw.append(fetch_recipe(page_id))
        except (httpx.HTTPError, RuntimeError, KeyError) as exc:
            failed.append({"page_id": int(page_id), "error": str(exc)})
        time.sleep(settings.REQUEST_INTERVAL)
    return raw, failed


def collect_recipes(
    categories: Iterable[str] = settings.RECIPE_CATEGORIES,
    limit: int | None = settings.RECIPE_FETCH_LIMIT,
    *,
    cached: Iterable[dict] = (),
) -> tuple[list[dict], list[dict]]:
    """Collect all unique pages unless an explicit pilot limit is supplied."""
    return fetch_pages(recipe_pages(categories)[:limit], cached=cached)


def save_recipes(raw: list[dict]) -> list[dict]:
    """Write both snapshots and return the cleaned documents for indexing."""
    documents = [clean_recipe(recipe) for recipe in raw]
    for path, data in [
        (settings.RAW_RECIPES_PATH, raw),
        (settings.PROCESSED_RECIPES_PATH, documents),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=4), encoding="utf-8")
    return documents
