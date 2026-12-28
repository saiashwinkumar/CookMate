"""The shared Pydantic recipe schema for extraction and offline customisation."""

from graphlib import CycleError, TopologicalSorter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from src.schemas.recipe_extras import SourceReference


RECIPE_EXTRACTION_VERSION = "1.2.0"


class RecipeSchemaModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, str_min_length=1
    )


class RecipeDetails(RecipeSchemaModel):
    name: str | None
    cuisine: str | None
    description: str | None
    servings: str | None = Field(description="Preserve the stated count or range as text, or null if absent.")
    difficulty: str | None = Field(
        description="Actual difficulty rating only; null for navigation labels such as 'Cookbook'."
    )
    cooking_time: str | None = Field(
        default=None,
        description="Stated cooking time or overall recipe time with units. Never sum individual steps.",
    )
    remarks: list[str] = Field(description="Notes, variations, or source ambiguities; [] if absent.")


class RecipeIngredient(RecipeSchemaModel):
    ingredient_id: int | None = Field(default=None, gt=0, description="Unique positive ID within this recipe.")
    name: str
    aliases: list[str] = Field(default_factory=list, description="Other names used for this item in the source.")
    quantity: str | None = Field(
        description="Only the numeric value, fraction or range when measurable. Preserve qualitative amounts."
    )
    unit: str | None = Field(description="Copy the complete measurement label here, separately from the amount. Null if absent.")
    preparation_state: str | None = Field(description="For example, chopped, peeled, or par-boiled.")
    scaling: Literal["linear", "fixed", "damped"] = Field(
        default="linear", exclude_if=lambda value: value == "linear",
        description="Source scaling rule. Damped requires explicit review before changing yield.",
    )
    optionality: bool | None = Field(
        description="True if optional, false if clearly required, null if unspecified."
    )


class RecipeEquipment(RecipeSchemaModel):
    name: str
    necessity: Literal["required", "optional", "unspecified"]


class SourceInstruction(RecipeSchemaModel):
    position: int = Field(gt=0, description="One-based paragraph position in the original recipe card.")
    quote: str


class RecipeInstruction(RecipeSchemaModel):
    step_id: int = Field(gt=0)
    action: str = Field(
        description="Full procedural instruction with ingredients, technique and details, not just a heading."
    )
    duration: str | None = Field(description="Stated time with its units or range.")
    ingredient_ids: list[int] | None = Field(
        default=None,
        description="IDs used directly in this step and its conditions. [] means none, null means unknown.",
    )
    dependencies: list[int] = Field(
        description="IDs of prerequisite steps, not subsequent steps; [] for independent roots."
    )
    title: str | None = Field(default=None, exclude_if=lambda value: value is None)
    monitoring_checks: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    conditional_corrections: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    tips: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    equipment: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    source_instruction_refs: list[SourceInstruction] = Field(default_factory=list, exclude_if=lambda value: not value)
    article_sources: list[SourceReference] = Field(default_factory=list, exclude_if=lambda value: not value)
    quantity_hint_ids: list[int] = Field(default_factory=list, exclude_if=lambda value: not value)


class RecipeCookingCondition(RecipeSchemaModel):
    step_id: int | None = Field(description="Associated instruction ID; null for recipe-wide conditions.")
    temperature: str | None = Field(description="Stated temperature including units; do not infer.")
    flame_intensity: str | None = Field(description="Stated heat level, e.g. low, medium, or high.")
    completion_indicator: str | None = Field(description="Observable endpoint, e.g. golden brown.")


class RecipeMetadata(RecipeSchemaModel):
    source: str = Field(description="Caller-supplied provenance, e.g. Wikibooks or LLM:qwen3.5:4b.")
    revision_id: int | str | None = Field(description="Source revision; null if unavailable.")
    extraction_version: str


class RecipeContent(RecipeSchemaModel):
    recipe: RecipeDetails
    ingredients: list[RecipeIngredient]
    equipment: list[RecipeEquipment]
    instructions: list[RecipeInstruction]
    cooking_conditions: list[RecipeCookingCondition]
    method_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    method_name: str | None = Field(default=None, exclude_if=lambda value: value is None)
    serving_guidance: list[SourceInstruction] = Field(default_factory=list, exclude_if=lambda value: not value)
    storage_guidance: list[SourceInstruction] = Field(default_factory=list, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def validate_process_graph(self):
        steps = {step.step_id: step for step in self.instructions}
        if len(steps) != len(self.instructions):
            raise ValueError("Instruction step_id values must be unique.")

        ids = [item.ingredient_id for item in self.ingredients if item.ingredient_id is not None]
        known = set(ids)
        if len(ids) != len(known):
            raise ValueError("Ingredient IDs must be unique within a recipe.")

        for step in self.instructions:
            positions = [ref.position for ref in step.source_instruction_refs]
            if len(positions) != len(set(positions)):
                raise ValueError(f"Step {step.step_id} repeats a source paragraph.")
            refs = step.ingredient_ids or []
            if len(refs) != len(set(refs)) or not set(refs) <= known:
                raise ValueError(f"Step {step.step_id} has duplicate or unknown ingredient IDs.")
            if len(step.dependencies) != len(set(step.dependencies)):
                raise ValueError(f"Step {step.step_id} has duplicate dependencies.")
            if step.step_id in step.dependencies:
                raise ValueError(f"Step {step.step_id} cannot depend on itself.")
            missing = set(step.dependencies) - steps.keys()
            if missing:
                raise ValueError(f"Step {step.step_id} references unknown steps: {sorted(missing)}.")

        try:
            TopologicalSorter({key: step.dependencies for key, step in steps.items()}).prepare()
        except CycleError as exc:
            raise ValueError("Instruction dependencies must form an acyclic process graph.") from exc

        for condition in self.cooking_conditions:
            if condition.step_id is not None and condition.step_id not in steps:
                raise ValueError(f"Cooking condition references unknown step {condition.step_id}.")
        return self

    def to_process_graph(self) -> dict:
        """Return JSON-compatible nodes and edges directed prerequisite -> dependent step."""
        return {
            "nodes": [step.model_dump(mode="json") for step in self.instructions],
            "edges": [
                {"source": dependency, "target": step.step_id}
                for step in self.instructions
                for dependency in step.dependencies
            ],
        }


class StructuredRecipe(RecipeContent):
    metadata: RecipeMetadata

    @classmethod
    def from_recipe(cls, recipe):
        """Accept a current recipe, saved data, or an instance from an older notebook kernel."""
        if isinstance(recipe, cls):
            return recipe
        if isinstance(recipe, BaseModel):
            recipe = recipe.model_dump(warnings=False)
        return cls.model_validate(recipe)
