"""Decisions and in-memory state for conversational recipe review."""

from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import Field, PrivateAttr, ValidationError, model_validator
from typing_extensions import TypedDict

from cookmate_schema import RecipeSchemaModel, StructuredRecipe
from src.schemas.cooking import AdviceIntent, ChangeIntent, CookingSession
from src.schemas.modifications import Modification, ModificationPlan

if TYPE_CHECKING:
    from src.tools.history import RecipeHistory


Operation = Modification  # Same typed operations used by ModificationPlan and RecipeHistory.


class AgentDecision(RecipeSchemaModel):
    intent: Literal[
        AdviceIntent,
        ChangeIntent,
        "modify_recipe",
        "ask_question",
        "clarify",
        "recommend_another",
        "approve_recipe",
        "end_session",
    ]
    operations: list[Operation] = Field(default_factory=list)
    _needs_final_amount: str | None = PrivateAttr(default=None)
    _needs_base_servings: bool = PrivateAttr(default=False)
    constraints: list[str] = Field(default_factory=list)
    requires_clarification: bool
    clarification_question: str | None = None

    @model_validator(mode="after")
    def check_decision(self):
        if self.requires_clarification != (self.intent == "clarify"):
            raise ValueError("Only clarify can request more information.")
        if self.requires_clarification != bool(self.clarification_question):
            raise ValueError("A clarification needs exactly one question.")
        if self.intent in {"modify_recipe", "clarify"}:
            self.as_plan()  # Check incomplete arguments and conflicting serving targets.
        elif self.operations:
            raise ValueError("This intent cannot carry recipe edits.")
        return self

    def as_plan(self) -> ModificationPlan:
        return ModificationPlan(
            modifications=self.operations,
            requires_clarification=self.requires_clarification,
            clarification_question=self.clarification_question,
        )


class _ReviewReply(RecipeSchemaModel):
    """The optional answer travels in the same model call, outside the decision."""

    decision: AgentDecision
    answer: str | None = None

    @model_validator(mode="before")
    @classmethod
    def keep_incomplete_requests_pending(cls, data):
        # Some models mark a partial plan as a modification while asking for missing details.
        d = data.get("decision") if isinstance(data, dict) else None
        if not isinstance(d, dict) or d.get("intent") not in ("modify_recipe", "clarify"):
            return data
        if not isinstance(d.get("operations", []), list):
            return data
        if d.get("requires_clarification") is False and d.get("operations") == []:
            d = {**d, "requires_clarification": True}
        for op in d.get("operations", []):
            if not isinstance(op, dict) or op.get("operation") != "adjust_quantity":
                continue
            if not op.get("ingredient") or op.get("factor") is None:
                name = op.get("ingredient")
                question = (
                    f"How much should the amount of {name} change?"
                    if name
                    else "Which ingredient should change, and by how much?"
                )
                d = {**d, "requires_clarification": True, "clarification_question": question}
                break
        if not (
            d.get("requires_clarification") is True
            or d.get("clarification_question")
            or d.get("intent") == "clarify"
        ):
            return data
        d = {
            **d,
            "requires_clarification": True,
            "clarification_question": d.get("clarification_question")
            or "Which change did you have in mind?",
        }
        known = []
        for operation in d.get("operations", []):
            try:
                ModificationPlan(
                    modifications=[operation],
                    requires_clarification=True,
                    clarification_question=d["clarification_question"],
                )
            except ValidationError:
                continue  # Ignore incomplete operations only while the user is being asked.
            known.append(operation)
        return {**data, "decision": {**d, "intent": "clarify", "operations": known}}


class AgentState(TypedDict, total=False):
    session_id: str
    original_recipe: StructuredRecipe
    draft_recipe: StructuredRecipe
    approved_recipe: StructuredRecipe | None
    user_input: str
    conversation_history: list[dict]
    intent: str
    decision: AgentDecision | None
    modification_plan: list[dict]
    pending_request: dict | None
    tool_results: list[dict]
    recipe_versions: list[StructuredRecipe]
    intermediate_recipes: list[StructuredRecipe]
    response: str
    status: Literal["initialising", "reviewing", "awaiting_clarification", "approved", "ended"]

    recipe_id: int | str
    recipe_version: int
    recipe_history: "RecipeHistory"
    cooking_session: CookingSession | None
    recommendation_query: str
    seen_recipe_ids: list[int | str]


def initialise_agent_state() -> AgentState:
    """Create an independent review session."""
    return AgentState(
        session_id=str(uuid4()),
        user_input="",
        conversation_history=[],
        intent="",
        decision=None,
        modification_plan=[],
        pending_request=None,
        tool_results=[],
        recipe_versions=[],
        intermediate_recipes=[],
        approved_recipe=None,
        cooking_session=None,
        response="",
        status="initialising",
        recommendation_query="",
        seen_recipe_ids=[],
    )
