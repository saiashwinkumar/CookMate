"""Build and cache advisory enrichment without modifying recipe snapshots."""

import hashlib
import json
import logging
import re
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import ValidationError

from cookmate_schema import StructuredRecipe
from src.config import settings
from src.llm.base import GenerationError, ProviderError
from src.llm.client import chat
from src.retrieval.catalog import RecipeCatalog, enrichment_evidence
from src.schemas.enrichment import EnrichmentFinding, EnrichmentReport, RecipeEnrichment
from src.tools.amounts import _parse_amount, _servings
from src.tools.validation import unsafe_change
from src.utils.text import _key

logger = logging.getLogger(__name__)

# Missing safety guidance stays open. A generic cooking reference is insufficient.
_SAFETY_CONTEXT = re.compile(
    r"\b(?:poultry|chicken|turkey|duck|eggs?|pork|beef|lamb|veal|meat|fish|salmon|tuna|"
    r"shellfish|shrimps?|prawns?|mussels?|raw milk|unpasteuri\w+|pressure cook\w*|"
    r"sous[ -]vide|canning|(?:home|pressure) can\w*|preserv\w+|ferment\w+|curing|"
    r"pasteuri\w+|sterili\w+)\b",
    re.I,
)
_PRESERVATION = re.compile(
    r"\b(?:canning|(?:home|pressure) can\w*|preserv\w+|ferment\w+|curing|"
    r"pasteuri\w+|sterili\w+|shelf[- ]stable)\b",
    re.I,
)
_SAFETY_DETAIL = re.compile(
    r"\d\s*(?:°\s*[CF]?\b|degrees?\b|[CF]\b)|"
    r"\b(?:internal temperature|shelf[- ]stable|botulism|pasteuri\w+|sterili\w+|"
    r"ferment\w+|(?:home|pressure) can\w*|water[- ]bath can\w+)\b",
    re.I,
)


def _digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def recipe_fingerprint(recipe: StructuredRecipe) -> str:
    """Bind advice to the actual batch. A confirmed serving label alone changes no food."""
    data = recipe.model_dump(mode="json")
    data["recipe"].pop("servings")
    return _digest(data)


def applicable_enrichment(state: dict, recipe: StructuredRecipe) -> dict | None:
    """Hide stale batch-specific advice after scaled quantities or recipe edits."""
    report = state.get("recipe_enrichment")
    if not report or report["recipe_fingerprint"] != recipe_fingerprint(recipe):
        return None
    if serving_count(recipe) is not None:
        return {
            **report,
            "findings": [
                finding
                for finding in report["findings"]
                if finding["field"] != "servings"
                or finding["provenance"] in {"source_provided", "derived"}
            ],
        }
    return report


def serving_count(recipe: StructuredRecipe) -> int | None:
    """Return a usable source or previously scaled baseline, if one exists."""
    try:
        return _servings(recipe.recipe.servings)
    except ValueError:
        return None


def _source_yield(recipe: StructuredRecipe) -> EnrichmentFinding | None:
    raw = recipe.recipe.servings
    count = serving_count(recipe)
    if count is None and not raw:
        return None
    if count is not None and raw != str(count):
        return EnrichmentFinding(
            field="servings",
            value=str(count),
            provenance="derived",
            explanation=f"The source gives the yield as {raw}.",
        )
    return EnrichmentFinding(
        field="servings",
        value=raw,
        provenance="source_provided",
        explanation=(
            "Serving count given in the recipe."
            if count is not None
            else "Confirm a single starting yield before scaling."
        ),
    )


def _unknown_yield() -> EnrichmentFinding:
    return EnrichmentFinding(
        field="servings",
        provenance="unknown",
        explanation="How many servings do the original quantities make? Confirm a starting count before scaling.",
    )


def _gap_context(recipe: StructuredRecipe) -> dict:
    return {
        "missing_or_unscalable_yield": serving_count(recipe) is None,
        "unmeasured_ingredients": [
            i for i, ingredient in enumerate(recipe.ingredients) if ingredient.quantity is None
        ],
        "ingredients_without_preparation": [
            i
            for i, ingredient in enumerate(recipe.ingredients)
            if ingredient.preparation_state is None
        ],
        "steps_without_duration": [
            step.step_id for step in recipe.instructions if step.duration is None
        ],
        "equipment_list_missing": not recipe.equipment,
        "steps_with_conditions": [
            condition.model_dump(mode="json", exclude_none=True)
            for condition in recipe.cooking_conditions
        ],
    }


def _validated_findings(
    report: EnrichmentReport, recipe: StructuredRecipe, evidence: list[dict]
) -> list[EnrichmentFinding]:
    """Ground model findings in IDs and keep inferred safety guidance out."""
    steps = {step.step_id: step for step in recipe.instructions}
    known_ingredients = {
        _key(name) for item in recipe.ingredients for name in (item.name, *item.aliases)
    }
    numbers = {source["number"] for source in evidence}
    recipe_text = recipe.model_dump_json()
    sensitive = bool(_SAFETY_CONTEXT.search(recipe_text))
    preservation = bool(_PRESERVATION.search(recipe_text))
    accepted = {}
    for finding in report.findings:
        ingredient, step = finding.ingredient_index, finding.step_id
        if (
            ingredient is not None
            and ingredient >= len(recipe.ingredients)
            or step is not None
            and step not in steps
            or finding.provenance not in {"estimated", "retrieved", "unknown"}
            or not set(finding.reference_numbers) <= numbers
        ):
            continue
        if (
            finding.field in {"quantity", "source_quantity", "measurement", "preparation"}
            and ingredient is None
            and step is None
        ):
            continue
        if finding.field == "servings" and (
            ingredient is not None or step is not None or serving_count(recipe) is not None
        ):
            continue
        if finding.field in {"quantity", "preparation"} and ingredient is not None:
            item = recipe.ingredients[ingredient]
            if (finding.field == "quantity" and item.quantity is not None) or (
                finding.field == "preparation" and item.preparation_state is not None
            ):
                continue
        if finding.field == "unlisted_ingredient":
            if step is None or not finding.value:
                continue
            name = _key(finding.value)
            if (
                not name
                or name in known_ingredients
                or f" {name} " not in f" {_key(steps[step].action)} "
            ):
                continue
        if finding.field == "duration" and step is not None and steps[step].duration:
            continue
        if finding.field == "quantity" and finding.value is not None:
            try:
                if not _parse_amount(finding.value):
                    continue
            except ValueError:
                continue
        safety_related = (
            finding.field == "safety"
            or _SAFETY_DETAIL.search(f"{finding.value or ''} {finding.explanation}")
            or sensitive
            and finding.field in {"duration", "heat", "doneness"}
            or preservation
            and finding.field
            in {
                "duration",
                "heat",
                "doneness",
                "quantity",
                "proportions",
                "equipment",
                "preparation",
            }
        )
        if safety_related:
            finding = EnrichmentFinding(
                field=finding.field,
                ingredient_index=ingredient,
                step_id=step,
                provenance="unknown",
                explanation="Check reliable food-safety guidance for this method before proceeding.",
            )
        elif unsafe_change(f"{finding.value or ''} {finding.explanation}"):
            continue
        # An ambiguity or possible source error is a flag, not a substitute value.
        if finding.field in {"source_quantity", "measurement"} and finding.value is not None:
            continue
        label = finding.value if finding.field == "unlisted_ingredient" else None
        accepted.setdefault((finding.field, ingredient, step, label), finding)
    findings = list(accepted.values())
    source_yield = _source_yield(recipe)
    if source_yield:
        findings.insert(0, source_yield)
    if not any(f.field == "servings" for f in findings):
        findings.insert(0, _unknown_yield())
    return findings[:20]


def _cache_key(
    recipe_id: int | str, recipe: StructuredRecipe, prompt: str, profile: str, retrieve: bool
) -> str:
    models = (
        [settings.INGESTION_LLM_PROVIDER, settings.INGESTION_LLM_MODEL]
        if profile == "ingestion"
        else [
            settings.PRIMARY_LLM_PROVIDER,
            settings.PRIMARY_LLM_MODEL,
            settings.ENABLE_LLM_FALLBACK,
            settings.FALLBACK_LLM_PROVIDER,
            settings.FALLBACK_LLM_MODEL,
        ]
    )
    return _digest(
        {
            "version": 1,
            "id": recipe_id,
            "recipe": recipe.model_dump(mode="json"),
            "schema": EnrichmentReport.model_json_schema(),
            "prompt": prompt,
            "profile": profile,
            "models": models,
            "options": settings.ENRICHMENT_OPTIONS,
            "retrieve": retrieve,
            "evidence_version": settings.RECIPE_ENRICHMENT_EVIDENCE_VERSION,
            "collection": settings.CULINARY_COLLECTION,
            "embedding": settings.EMBEDDING_MODEL,
        }
    )


def _read(path: Path, key: str) -> RecipeEnrichment | None:
    try:
        result = RecipeEnrichment.model_validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return None
    return result if result.cache_key == key else None


def _write(path: Path, result: RecipeEnrichment) -> None:
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(result.model_dump_json())
        temporary.replace(path)
    except OSError:
        logger.debug("Could not cache recipe enrichment", exc_info=True)
    finally:
        if temporary:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                logger.debug("Could not remove temporary enrichment cache file", exc_info=True)


def enrich_recipe(
    catalog: RecipeCatalog,
    recipe_id: int | str,
    *,
    generate: bool = True,
    ingestion: bool = False,
    cache_dir: Path | None = None,
) -> RecipeEnrichment:
    """Read cached guidance or enrich once using the selected provider profile."""
    recipe = catalog.recipes[recipe_id]
    path = cache_dir if cache_dir is not None else settings.RECIPE_ENRICHMENT_CACHE
    prompt = (settings.SKILLS_DIR / "recipe_enrichment" / "SKILL.md").read_text(encoding="utf-8")
    retrieve = catalog.client is not None
    profile = "ingestion" if ingestion else "interactive"
    key = _cache_key(recipe_id, recipe, prompt, profile, retrieve)
    keys = [key]
    if not ingestion:
        # Allow an ingestion run to warm the cache even if live generation is disabled.
        keys.append(_cache_key(recipe_id, recipe, prompt, "ingestion", retrieve))
        if retrieve:
            keys.append(_cache_key(recipe_id, recipe, prompt, "ingestion", False))
    for candidate in keys:
        if result := _read(path / f"{candidate}.json", candidate):
            return result

    metadata = {
        "recipe_id": recipe_id,
        "source_revision": recipe.metadata.revision_id,
        "cache_key": key,
        "recipe_fingerprint": recipe_fingerprint(recipe),
    }
    if generate:
        try:
            evidence = enrichment_evidence(catalog, recipe_id, recipe)
            context = {
                "recipe": recipe.model_dump(mode="json", exclude={"metadata"}),
                "candidate_gaps": _gap_context(recipe),
                "evidence": evidence,
                "safety_sensitive_context": bool(_SAFETY_CONTEXT.search(recipe.model_dump_json())),
            }
            response = chat(
                task="recipe_enrichment",
                ingestion=ingestion,
                options=settings.ENRICHMENT_OPTIONS,
                format=EnrichmentReport.model_json_schema(),
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
                ],
            )
            report = EnrichmentReport.model_validate_json(response["message"]["content"])
            findings = _validated_findings(report, recipe, evidence)
            cited = {n for finding in findings for n in finding.reference_numbers}
            result = RecipeEnrichment(
                **metadata,
                findings=findings,
                sources=[
                    {k: v for k, v in source.items() if k != "text"}
                    for source in evidence
                    if source["number"] in cited
                ],
                provider=response["diagnostics"]["actual_provider"],
                model=response["model"],
            )
        except (ProviderError, GenerationError, ValidationError):
            logger.debug(
                "Recipe enrichment unavailable. Serving guidance remains unverified.", exc_info=True
            )
        else:
            _write(path / f"{key}.json", result)
            return result
    # Do not store offline or failed calls as successful enrichment.
    return RecipeEnrichment(
        **metadata,
        findings=_validated_findings(EnrichmentReport(findings=[]), recipe, []),
        sources=[],
    )


def enrich_catalog(
    catalog: RecipeCatalog,
    recipe_ids: Iterable[int | str] | None = None,
    *,
    cache_dir: Path | None = None,
) -> dict[int | str, RecipeEnrichment]:
    """Optionally warm the catalog cache with the ingestion profile."""
    ids = catalog.recipes if recipe_ids is None else recipe_ids
    return {rid: enrich_recipe(catalog, rid, ingestion=True, cache_dir=cache_dir) for rid in ids}
