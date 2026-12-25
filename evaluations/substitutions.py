"""Report reviewed swaps and check their measured amounts and validation results."""

from collections.abc import Mapping

import pandas as pd

from src.tools.edits import substitute_ingredient
from src.tools.ingredients import _ingredient
from src.tools.validation import validate_modified_recipe


def swap_summary(swap_recipes: Mapping, swaps: Mapping) -> tuple[pd.DataFrame, pd.DataFrame]:
    swap_df = pd.DataFrame(
        [
            {
                "recipe_id": rid,
                "recipe_name": swap_recipes[rid].recipe.name,
                "original": original,
                "replacement": replacement,
                "guidance": guidance,
            }
            for (rid, original, replacement), guidance in swaps.items()
        ]
    )
    counts = (
        swap_df.groupby("recipe_name")
        .size()
        .reset_index(name="swap_count")
        .sort_values("swap_count", ascending=False)
    )
    return swap_df, counts


def evaluate_swaps(swap_recipes: Mapping, swaps: Mapping) -> pd.DataFrame:
    test_results = []
    for rid, original, replacement in swaps:
        recipe = swap_recipes[rid]
        try:
            before = _ingredient(recipe, original)
            modified = substitute_ingredient(recipe, original, replacement)
            after = _ingredient(modified, replacement)
            validation = validate_modified_recipe(modified)
            assert before.quantity == after.quantity
            assert before.unit == after.unit
            assert validation["valid"], validation["errors"]
            test_results.append(
                {
                    "recipe": recipe.recipe.name,
                    "original": original,
                    "replacement": replacement,
                    "status": "PASS",
                    "warnings": validation["warnings"],
                }
            )
        except Exception as exc:
            test_results.append(
                {
                    "recipe": recipe.recipe.name,
                    "original": original,
                    "replacement": replacement,
                    "status": "FAIL",
                    "error": str(exc),
                }
            )
    return pd.DataFrame(test_results)
