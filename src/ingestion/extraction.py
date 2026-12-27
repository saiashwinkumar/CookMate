"""Extract structured recipes and source-attributed RAG documents."""

import json
import warnings
from collections.abc import Iterable, Iterator, Mapping
from hashlib import sha256

import httpx
from src.llm.client import chat
from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning
from pydantic import ValidationError

from cookmate_schema import (
    RECIPE_EXTRACTION_VERSION,
    RecipeContent,
    RecipeMetadata,
    StructuredRecipe,
)
from src.config import settings
from src.prompts.extraction import CORRECT_RECIPE, EXTRACT_RECIPE


def download_source(url: str) -> httpx.Response:
    """Download the published UniTools JSON or BCcampus XHTML export."""
    response = httpx.get(url, headers=settings.HEADERS, timeout=60, follow_redirects=True)
    response.raise_for_status()
    return response


def unitools_docs(data: dict) -> list[dict]:
    """Prepare complete English recipes with source attribution and the original record."""
    cuisines = {c["code"]: c["cuisine"]["en"] for c in data["countries"]}
    docs = []
    for recipe in data["recipes"]:
        ingredients = [item["name"]["en"] for item in recipe["ingredients"]]
        steps = [step["text"]["en"] for step in recipe["steps"]]
        if not ingredients or not steps:
            continue
        cuisine = cuisines[recipe["country"]]
        times = [recipe["prepMinutes"], recipe["cookMinutes"]]
        docs.append(
            {
                "key": "unitools:" + recipe["slug"],
                "kind": "recipe",
                "title": recipe["name"]["en"],
                "cuisine": cuisine,
                "ingredients": ingredients,
                "difficulty": recipe["difficulty"],
                "diets": recipe["diets"],
                "minutes": sum(times) if None not in times else None,
                "source": settings.UNITOOLS_URL,
                "version": data["version"],
                "license": data["license"],
                "credit": data["attribution"],
                "text": "\n".join(
                    [
                        cuisine,
                        recipe["category"],
                        recipe["summary"]["en"],
                        ", ".join(ingredients),
                        " ".join(steps),
                    ]
                ),
                "recipe": recipe,
            }
        )
    if len({doc["key"] for doc in docs}) != len(docs):
        raise ValueError("UniTools contains duplicate recipe slugs.")
    return docs


def section_chunks(
    parts: Iterable[str], max_chars: int = settings.SECTION_MAX_CHARS
) -> Iterator[str]:
    """Aim for 200–500 tokens of English, keeping short concepts independent."""
    if max_chars < 1:
        raise ValueError("Chunk size must be positive.")
    paragraphs = []
    for part in parts:
        text = " ".join(part.split())
        while len(text) > max_chars:
            # Only split inside a paragraph if it cannot fit on its own.
            boundary = text.rfind(". ", max_chars // 2, max_chars)
            cut = boundary + 1 if boundary >= 0 else text.rfind(" ", 0, max_chars + 1)
            if cut <= 0:
                cut = max_chars
            paragraphs.append(text[:cut])
            text = text[cut:].lstrip()
        if text:
            paragraphs.append(text)
    chunks = []
    for paragraph in paragraphs:
        if chunks and len(chunks[-1]) + len(paragraph) + 2 <= max_chars:
            chunks[-1] += "\n\n" + paragraph
        else:
            chunks.append(paragraph)
    yield from chunks


def _table_docs(table: Tag, metadata: dict, number: int) -> Iterator[dict]:
    """Keep each row, its column names and any substitution constraints together."""
    rows = table.select("tr")
    if not rows:
        return
    caption = table.caption.get_text(" ", strip=True) if table.caption else f"Table {number}"
    headers = [cell.get_text(" ", strip=True) for cell in rows[0].select("th, td")]
    for index, row in enumerate(rows[1:], 1):
        values = [cell.get_text(" ", strip=True) for cell in row.select("th, td")]
        if not any(values):
            continue
        fields = dict(zip(headers, values, strict=True))
        normalized = {name.casefold().replace(" ", "_"): value for name, value in fields.items()}
        doc = {
            **metadata,
            "key": f"{metadata['key']}:table:{number}:{index}",
            "title": f"{metadata['title']} / {caption} / {values[0]}",
            "kind": "culinary_reference",
            "row": fields,
            "text": "\n".join(f"{key}: {value}" for key, value in fields.items()),
        }
        if {"replacement", "substitute", "replacement_quantity", "reimagined"} & normalized.keys():
            doc.update(
                kind="substitution",
                original=normalized.get("original", normalized.get("component", values[0])),
                original_quantity=normalized.get("original_quantity"),
                replacement=normalized.get("replacement")
                or normalized.get("substitute")
                or normalized.get("reimagined"),
                replacement_quantity=normalized.get("replacement_quantity"),
                application=normalized.get("application", caption),
                limitations=normalized.get("limitations"),
            )
        yield doc


def _chapter_chunks(sections: dict[str, list[str]]) -> Iterator[tuple[str, int, str]]:
    """Keep adjacent short subsections together with their headings in the text."""
    labels, parts = [], []
    for heading, paragraphs in sections.items():
        for part, text in enumerate(section_chunks(paragraphs), 1):
            if len(text) < settings.SECTION_MIN_CHARS and part == 1:
                candidate = f"{heading}\n{text}"
                if len("\n\n".join([*parts, candidate])) <= settings.SECTION_MAX_CHARS:
                    labels.append(heading)
                    parts.append(candidate)
                    continue
            if parts:
                yield " · ".join(labels), 1, "\n\n".join(parts)
                labels, parts = [], []
            yield heading, part, text
    if parts:
        yield " · ".join(labels), 1, "\n\n".join(parts)


def bccampus_docs(xhtml: str) -> list[dict]:
    """Extract chapter concepts and table rows from the BCcampus Pressbooks export."""
    # The export is XHTML with HTML-compatible tags. Use the built-in parser.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(xhtml, "html.parser")
    book = soup.select_one('meta[name="pb-title"]')
    author = soup.select_one('meta[name="pb-authors"]')
    if not book or not author or not soup.select_one(".chapter-ugc"):
        raise ValueError("Expected the BCcampus Pressbooks XHTML export.")
    source = {
        "book": book["content"],
        "credit": author["content"],
        "license": "CC BY 4.0",
        "version": sha256(xhtml.encode()).hexdigest(),
    }
    docs = []
    for chapter in soup.select("div.chapter"):
        title = chapter.select_one(".chapter-title").get_text(" ", strip=True)
        body = chapter.select_one(".chapter-ugc")
        if title == "Activities" or not body:
            continue
        slug = chapter["id"].removeprefix("chapter-")
        metadata = {
            **source,
            "key": f"bc:{slug}",
            "title": title,
            "source": f"{settings.BCCAMPUS_BOOK}chapter/{slug}/",
        }
        for number, table in enumerate(body.select("table"), 1):
            docs.extend(_table_docs(table, metadata, number))
            table.decompose()
        for tag in body.select("figure, .wp-caption, .footnotes, sup"):
            tag.decompose()
        headings = {}
        sections = {}
        for tag in body.select("h1,h2,h3,h4,h5,h6,p,ol > li,ul > li"):
            text = tag.get_text(" ", strip=True)
            if not text or tag.find_parent("li"):
                continue
            if tag.name.startswith("h"):
                if text.casefold() in {"media attributions", "references", "external links"}:
                    break
                level = int(tag.name[1])
                headings = {k: v for k, v in headings.items() if k < level}
                headings[level] = text
            else:
                label = " / ".join(headings.values()) or "Overview"
                sections.setdefault(label, []).append(text)
        for heading, part, text in _chapter_chunks(sections):
            docs.append(
                {
                    **metadata,
                    "key": f"bc:{slug}:{heading}:{part}",
                    "title": f"{title} / {heading}",
                    "kind": "culinary_science",
                    "section": heading,
                    "part": part,
                    "text": text,
                }
            )
        if slug == "gelatinization" and "cornstarch" in body.get_text().casefold():
            # The supplied troubleshooting summary is separate from the chapter text.
            docs.append(
                {
                    **metadata,
                    "key": "bc:gelatinization:slurry",
                    "title": "Preventing lumps in gravy",
                    "kind": "cooking_troubleshooting",
                    "adapted": True,
                    "text": "Cornstarch can clump as it hydrates. Disperse it in cool liquid first, "
                    "then whisk the slurry into the sauce.",
                }
            )
    return docs


def extract_recipe(
    recipe_input: str | Mapping,
    *,
    source: str | None = None,
    revision_id: int | str | None = None,
    model: str | None = None,
    extraction_version: str = RECIPE_EXTRACTION_VERSION,
    max_attempts: int = settings.EXTRACTION_ATTEMPTS,
    ingestion: bool = True,
) -> StructuredRecipe:
    """Extract one recipe from a KB document/Qdrant payload or an LLM answer string.

    For raw text, supply source explicitly. Mapping inputs use text, recipe_name,
    source, and revision_id. Missing facts stay null/empty; metadata is supplied
    by the caller, never generated by the LLM. Invalid JSON/schema/graphs are
    retried up to max_attempts; connection/model errors propagate immediately.
    """
    if not isinstance(max_attempts, int) or not 1 <= max_attempts <= 3:
        raise ValueError("max_attempts must be an integer between 1 and 3.")

    recipe_name = None
    if isinstance(recipe_input, Mapping):
        recipe_text = recipe_input.get("text")
        recipe_name = recipe_input.get("recipe_name")
        if source is None:
            source = recipe_input.get("source")
        if revision_id is None:
            revision_id = recipe_input.get("revision_id")
    elif isinstance(recipe_input, str):
        recipe_text = recipe_input
    else:
        raise TypeError("recipe_input must be recipe text or a document/payload mapping.")

    if not isinstance(recipe_text, str) or not recipe_text.strip():
        raise ValueError("Recipe text must be a non-empty string.")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Supply source explicitly or include it in the document/payload.")

    metadata = RecipeMetadata(
        source=source,
        revision_id=revision_id,
        extraction_version=extraction_version,
    )
    extraction_model = model or (settings.INGESTION_LLM_MODEL if ingestion else settings.PRIMARY_LLM_MODEL)
    schema = RecipeContent.model_json_schema()
    messages = [
        {
            "role": "system",
            "content": EXTRACT_RECIPE + json.dumps(schema, ensure_ascii=False),
        },
        {
            "role": "user",
            "content": json.dumps(
                {"recipe_name": recipe_name, "text": recipe_text}, ensure_ascii=False
            ),
        },
    ]

    for attempt in range(max_attempts):
        extraction_response = chat(
            task="recipe_extraction",
            ingestion=ingestion,
            model=extraction_model,
            messages=messages,
            format=schema,
            stream=False,
            think=settings.LLM_THINK,
            options=settings.EXTRACTION_OPTIONS,
        )
        content = extraction_response["message"]["content"]
        try:
            extracted = RecipeContent.model_validate_json(content)
            return StructuredRecipe(**extracted.model_dump(), metadata=metadata)
        except ValidationError as exc:
            if attempt + 1 == max_attempts:
                raise ValueError(
                    f"Recipe extraction failed validation after {max_attempts} attempt(s): {exc}"
                ) from exc
            messages.extend(
                [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": (
                            CORRECT_RECIPE + exc.json(include_input=False, include_url=False)
                        ),
                    },
                ]
            )


def load_structured_recipes() -> tuple[list[StructuredRecipe], StructuredRecipe]:
    """Read the source recipes and the generated suggestion saved from extraction."""
    snapshot = json.loads(settings.STRUCTURED_RECIPES_PATH.read_text(encoding="utf-8"))
    return (
        [StructuredRecipe.model_validate(row) for row in snapshot["knowledge_base"]],
        StructuredRecipe.model_validate(snapshot["llm_suggestion"]),
    )
