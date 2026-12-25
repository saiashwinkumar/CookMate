"""Inspect extraction warnings and potential unit issues."""

import re
from collections.abc import Iterable

import pandas as pd

from cookmate_schema import StructuredRecipe
from src.tools.validation import validate_modified_recipe


def evaluate_quality(available_recipes: Iterable[StructuredRecipe]) -> pd.DataFrame:
    quality_issues = []
    for recipe in available_recipes:
        name = recipe.recipe.name
        report = validate_modified_recipe(recipe)
        for error in report["errors"]:
            quality_issues.append(
                {"recipe": name, "ingredient": None, "issue": "Validation error", "details": error}
            )
        for warning in report["warnings"]:
            quality_issues.append(
                {
                    "recipe": name,
                    "ingredient": None,
                    "issue": "Validation warning",
                    "details": warning,
                }
            )
        for item in recipe.ingredients:
            quantity = (item.quantity or "").strip()
            unit = (item.unit or "").strip()
            if (
                unit
                and any(c.isnumeric() for c in quantity)
                and re.search(rf"(?<![a-z]){re.escape(unit)}$", quantity, re.I)
            ):
                quality_issues.append(
                    {
                        "recipe": name,
                        "ingredient": item.name,
                        "issue": "Repeated unit",
                        "details": f"{quantity} | {unit}",
                    }
                )
            if any(c.isnumeric() for c in unit):
                quality_issues.append(
                    {
                        "recipe": name,
                        "ingredient": item.name,
                        "issue": "Review embedded measurement",
                        "details": f"{quantity} | {unit}",
                    }
                )
            if unit.lower() in {"optional", "required", "as needed"}:
                quality_issues.append(
                    {
                        "recipe": name,
                        "ingredient": item.name,
                        "issue": "Potential incorrect unit",
                        "details": unit,
                    }
                )
    return pd.DataFrame(quality_issues, columns=["recipe", "ingredient", "issue", "details"])
