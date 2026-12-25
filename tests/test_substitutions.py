"""Check every swap that matched the original sources and fixtures."""

import json

from evaluations.substitutions import evaluate_swaps
from src.config import settings
from src.ingestion.extraction import load_structured_recipes
from src.retrieval.catalog import match_revisions
from src.retrieval.embeddings import prepare_chunks
from src.tools.substitutions import prepare_substitutions
from src.tools.summary import _recipe_key
from tests.fixtures import _sample_chilli_rice, _version_example


def test_reviewed_swaps():
    recipes, generated = load_structured_recipes()
    rice = _sample_chilli_rice()
    chunks = prepare_chunks(json.loads(settings.PROCESSED_RECIPES_PATH.read_text(encoding="utf-8")))
    sources = match_revisions(chunks, recipes)
    prepared, swaps = prepare_substitutions(
        {**sources, "demo": _version_example()[0], _recipe_key(rice): rice}, generated
    )
    results = evaluate_swaps(prepared, swaps)
    assert len(results) == 37
    failures = results[results["status"] == "FAIL"]
    assert failures.empty, failures.to_dict("records")
