"""Provenance and validation for advisory recipe information."""

from typing import Literal

from pydantic import Field, JsonValue, model_validator

from cookmate_schema import RecipeSchemaModel

FindingField = Literal[
    "servings",
    "quantity",
    "proportions",
    "preparation",
    "duration",
    "heat",
    "equipment",
    "terminology",
    "doneness",
    "measurement",
    "source_quantity",
    "unlisted_ingredient",
    "safety",
]
Provenance = Literal[
    "source_provided",
    "derived",
    "retrieved",
    "estimated",
    "user_confirmed",
    "unknown",
]


class EnrichmentFinding(RecipeSchemaModel):
    field: FindingField
    ingredient_index: int | None = Field(default=None, ge=0)
    step_id: int | None = Field(default=None, gt=0)
    value: str | None = None
    explanation: str
    provenance: Provenance
    reference_numbers: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_provenance(self):
        if (self.value is None) != (self.provenance == "unknown"):
            raise ValueError("Only unknown findings have no value.")
        if (self.provenance == "retrieved") != bool(self.reference_numbers):
            raise ValueError("Retrieved findings require supporting reference numbers.")
        if len(set(self.reference_numbers)) != len(self.reference_numbers):
            raise ValueError("Use each supporting reference number once.")
        return self


class EnrichmentReport(RecipeSchemaModel):
    findings: list[EnrichmentFinding] = Field(max_length=20)


class RecipeEnrichment(EnrichmentReport):
    """A sidecar tied to one extracted recipe and one enrichment configuration."""

    recipe_id: int | str
    source_revision: int | str | None
    cache_key: str
    recipe_fingerprint: str
    sources: list[dict[str, JsonValue]]
    provider: str | None = None
    model: str | None = None
