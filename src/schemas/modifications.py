"""Discriminated recipe operations and ordered modification plans."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from cookmate_schema import RecipeSchemaModel


class CustomisationRequest(RecipeSchemaModel):
    intent: str
    ingredient: int | str | None = None
    quantity: int | float | str | None = None
    target_servings: int | str | None = None


class ScaleServings(RecipeSchemaModel):
    operation: Literal["scale_servings"]
    target_servings: int = Field(gt=0)
    # Supplied only when the source did not give one unambiguous serving count.
    base_servings: int | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)


class RemoveIngredient(RecipeSchemaModel):
    operation: Literal["remove_ingredient"]
    ingredient: str


class SubstituteIngredient(RecipeSchemaModel):
    operation: Literal["substitute_ingredient"]
    original: str
    replacement: str

    @model_validator(mode="after")
    def different_ingredients(self):
        if self.original.casefold() == self.replacement.casefold():
            raise ValueError("The replacement must differ from the original ingredient.")
        return self


class MeasuredChange(RecipeSchemaModel):
    operation: str
    ingredient: str
    quantity: str | None = Field(
        default=None, description="Amount only. Preserve fractions and ranges."
    )
    unit: str | None = None

    @model_validator(mode="after")
    def separate_unit(self):
        if self.unit and not self.quantity:
            raise ValueError("A unit needs a quantity.")
        if self.unit and self.quantity.casefold().endswith(self.unit.casefold()):
            amount = self.quantity[: -len(self.unit)].strip()
            if not amount:
                raise ValueError("A unit alone is not an amount.")
            self.quantity = amount
        return self


class UpdateQuantity(MeasuredChange):
    operation: Literal["update_ingredient_quantity"]
    quantity: str = Field(description="Explicit amount only, excluding the unit.")


class AddIngredient(MeasuredChange):
    operation: Literal["add_ingredient"]


class ConvertUnits(RecipeSchemaModel):
    operation: Literal["convert_units"]
    from_unit: str | None = None
    to_unit: str
    ingredient: str | None = None


class AdjustQuantity(RecipeSchemaModel):
    operation: Literal["adjust_quantity"]
    ingredient: str = Field(description="One ingredient in the draft.")
    factor: str | float = Field(
        description="Positive multiplier of its scaled quantity, as a fraction or decimal."
    )

    @model_validator(mode="after")
    def check_factor(self):
        from fractions import Fraction

        try:
            value = Fraction(str(self.factor))
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError("Supply the multiplier as a decimal or fraction.") from exc
        if value <= 0:
            raise ValueError("The multiplier must be positive.")
        self.factor = str(value)
        return self


class AdaptDiet(RecipeSchemaModel):
    operation: Literal["adapt_diet"]
    requirement: str = Field(description="A stated dietary restriction or eating pattern.")


class SubstituteEquipment(RecipeSchemaModel):
    operation: Literal["substitute_equipment"]
    equipment: str
    replacement: str | None = None


class SetTimeLimit(RecipeSchemaModel):
    operation: Literal["set_time_limit"]
    duration: str = Field(description="Preserve the requested time limit with its unit.")


class ModifyProcess(RecipeSchemaModel):
    operation: Literal["modify_process"]
    goal: str


# The operation tag determines which fields are allowed and required for each edit.
Modification = Annotated[
    ScaleServings
    | RemoveIngredient
    | SubstituteIngredient
    | UpdateQuantity
    | AddIngredient
    | ConvertUnits
    | AdjustQuantity
    | AdaptDiet
    | SubstituteEquipment
    | SetTimeLimit
    | ModifyProcess,
    Field(discriminator="operation"),
]


class ModificationPlan(RecipeSchemaModel):
    modifications: list[Modification]
    requires_clarification: bool
    clarification_question: str | None = None

    @model_validator(mode="after")
    def check_clarification(self):
        if self.requires_clarification != bool(self.clarification_question):
            raise ValueError("Provide a question only when clarification is needed.")
        for edit in self.modifications:
            for value in edit.model_dump().values():
                if isinstance(value, str) and value.casefold() in {
                    "unknown",
                    "unspecified",
                    "not specified",
                    "?",
                }:
                    raise ValueError(
                        "Omit the incomplete operation entirely and ask for the missing detail."
                    )
        if not self.requires_clarification:
            if not self.modifications:
                raise ValueError("An empty plan needs a clarification question.")
            targets = {
                m.target_servings for m in self.modifications if isinstance(m, ScaleServings)
            }
            if len(targets) > 1:
                raise ValueError("Conflicting serving targets need clarification.")
        return self


AdaptationFailure = Literal[
    "technical",
    "missing_information",
    "safety",
    "identity",
    "feasibility",
    "cooking_progress",
]


IngredientRole = Literal[
    "identity_defining",
    "structurally_essential",
    "variation_defining",
    "flavour_enhancing",
    "optional",
    "adjustable",
]
AdaptationAction = Literal[
    "omit",
    "substitute",
    "adjust_quantity",
    "add_ingredient",
    "modify_preparation",
    "modify_technique",
    "adapt_recipe",
    "suggest_variation",
    "suggest_alternative_recipe",
    "request_clarification",
    "decline_modification",
]


class ReplacementOption(RecipeSchemaModel):
    name: str
    compatibility: str
    differences: str
    limitations: str
    preparation: str | None = None
    quantity: str | None = None
    unit: str | None = None
    equivalent_form: bool = False
    use_existing: bool = False
    quantity_estimated: bool = False


class IngredientAssessment(RecipeSchemaModel):
    """One ingredient's importance and its possibly overlapping culinary functions."""

    ingredient: str
    primary_role: IngredientRole
    functional_roles: list[str] = Field(
        description="Functions in this dish, such as binding, thickening, leavening, moisture, fat, flavour, aroma, texture, colour, garnishing and preparation.",
    )


class IngredientChange(IngredientAssessment):
    """Contextual role and the specific operation proposed for one item."""

    action: Literal["omit", "substitute", "add_ingredient", "adjust_quantity", "modify_preparation"]
    can_omit: bool = False
    replacement_required: bool = False
    replacement: ReplacementOption | None = None
    preparation: str | None = None
    quantity: str | None = None
    unit: str | None = None

    quantity_estimated: bool = False

    @model_validator(mode="after")
    def compatible_change(self):
        if (self.action == "substitute") != bool(self.replacement):
            raise ValueError("Specify one replacement only for a substitution.")
        if self.action == "adjust_quantity" and not self.quantity:
            raise ValueError("Specify a supported final quantity.")
        if self.action == "modify_preparation" and not self.preparation:
            raise ValueError("Specify the new preparation.")
        return self


class CompoundReplacement(RecipeSchemaModel):
    """One coordinated swap where the original and replacement counts can differ."""

    originals: list[IngredientAssessment] = Field(min_length=1)
    replacements: list[ReplacementOption] = Field(min_length=1)

    @model_validator(mode="after")
    def compound_swap(self):
        if len(self.originals) == len(self.replacements) == 1:
            raise ValueError("Use an ingredient substitution for a one-to-one swap.")
        if any(part.equivalent_form for part in self.replacements):
            raise ValueError("A compound replacement is not a single equivalent preparation.")
        return self


class StepRevision(RecipeSchemaModel):
    step_id: int = Field(gt=0)
    action: str | None = Field(description="Full revised instruction, or null to remove the step.")
    uses: list[str] = Field(default_factory=list)
    dependencies: list[int] | None = None
    duration_minutes: int | None = Field(default=None, gt=0)


class ExpectedImpact(RecipeSchemaModel):
    taste: str
    texture: str
    cooking_time: str
    appearance: str | None = None


class AdaptationObjective(RecipeSchemaModel):
    """What the cook wants to achieve and what would benefit from a reference."""

    goal: str
    focus: list[str] = Field(default_factory=list, max_length=6)
    step_ids: list[int] = Field(default_factory=list, max_length=10)
    current_method: str | None = None
    proposed_method: str | None = None
    lookup: Literal["none", "culinary", "recipes", "both"] = "none"
    lookup_question: str | None = None


class AdaptationDecision(RecipeSchemaModel):
    """One combined proposal. The model never provides executable code or approval."""

    recommended_action: AdaptationAction
    user_explanation: str
    objective: AdaptationObjective | None = None
    changes: list[IngredientChange] = Field(default_factory=list)
    instruction_changes: list[StepRevision] = Field(default_factory=list)
    compound_replacements: list[CompoundReplacement] = Field(default_factory=list)
    expected_impact: ExpectedImpact | None = None
    preserves_dish_identity: bool = True
    variation_name: str | None = None
    clarification_question: str | None = None
    failure_reason: AdaptationFailure | None = None
    evidence_references: list[int] = Field(default_factory=list)
    uncertainty: Literal["low", "medium", "high"]
    equipment_required: list[str] = Field(default_factory=list)
    equipment_removed: list[str] = Field(default_factory=list)
    requires_user_approval: Literal[True] = True

    @model_validator(mode="before")
    @classmethod
    def no_edits_for_non_executable_decisions(cls, data):
        if isinstance(data, dict) and data.get("recommended_action") in {
            "request_clarification",
            "decline_modification",
            "suggest_alternative_recipe",
        }:
            return {
                **data,
                "changes": [],
                "instruction_changes": [],
                "compound_replacements": [],
                "equipment_required": [],
                "equipment_removed": [],
            }
        return data

    @model_validator(mode="after")
    def consistent_decision(self):
        if self.recommended_action == "request_clarification" and not self.clarification_question:
            raise ValueError("A clarification needs a specific question.")
        if self.recommended_action in {
            "request_clarification",
            "decline_modification",
            "suggest_alternative_recipe",
        }:
            return self
        if self.failure_reason is not None:
            raise ValueError("Only a non-executable decision can have a failure reason.")
        blocked = [
            c
            for c in self.changes
            if c.action == "omit" and (not c.can_omit or c.replacement_required)
        ]
        if blocked:
            names = ", ".join(c.ingredient for c in blocked)
            self.recommended_action = "request_clarification"
            self.user_explanation = (
                f"Leaving out {names} would change the dish itself."
                if not self.preserves_dish_identity
                or any(c.primary_role == "identity_defining" for c in blocked)
                else f"The recipe needs something to do the job of {names}."
            )
            self.clarification_question = "What alternatives do you have available?"
            self.failure_reason = (
                "identity"
                if not self.preserves_dish_identity
                or any(c.primary_role == "identity_defining" for c in blocked)
                else "feasibility"
            )
            self.instruction_changes = []
            self.compound_replacements = []
            return self
        if (
            self.recommended_action == "suggest_variation"
            and self.changes
            and not self.compound_replacements
            and not self.equipment_removed
            and not self.equipment_required
            and all(
                c.action == "omit"
                and c.primary_role in {"flavour_enhancing", "optional", "adjustable"}
                for c in self.changes
            )
            and all(
                r.dependencies is None and r.duration_minutes is None
                for r in self.instruction_changes
            )
        ):
            self.recommended_action = "omit"
            self.preserves_dish_identity = True
            self.variation_name = None
            names = ", ".join(change.ingredient for change in self.changes)
            self.user_explanation = f"You can leave out {names} and keep the same dish."
        if not self.preserves_dish_identity and self.recommended_action != "suggest_variation":
            raise ValueError("Explain the change of dish before offering an alternative.")
        if self.recommended_action == "suggest_variation" and not self.variation_name:
            raise ValueError("Give the proposed variation a distinct name.")
        if not (
            self.changes
            or self.compound_replacements
            or self.instruction_changes
            or self.equipment_required
            or self.equipment_removed
        ):
            raise ValueError("No executable change was supplied.")
        if self.recommended_action in {
            "omit",
            "substitute",
            "adjust_quantity",
            "add_ingredient",
            "modify_preparation",
        } and not (
            any(c.action == self.recommended_action for c in self.changes)
            or self.recommended_action == "substitute"
            and self.compound_replacements
        ):
            raise ValueError("The proposed changes do not match the recommendation.")
        return self


class ConsistencyResolution(RecipeSchemaModel):
    """Whether a suspected conflict is real, limited to the presented issue ID."""

    issue_id: int = Field(gt=0)
    conflict: bool
    reason: str


class ConsistencyReview(RecipeSchemaModel):
    resolutions: list[ConsistencyResolution]
