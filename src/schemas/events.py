"""Strict event payloads and their permitted phases and destinations."""

from typing import Annotated, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from src.schemas.state import SessionPhase

Text = Annotated[str, Field(min_length=1)]
ID = Annotated[int, Field(ge=0)]
Count = Annotated[int, Field(gt=0)]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Search(Payload):
    query: Text


class SelectRecipe(Payload):
    recipe_id: ID | Text


class RecipeRef(SelectRecipe):
    version: ID


class Message(Payload):
    message: Text


class Missing(Payload):
    ingredient_ids: list[ID] = Field(min_length=1)

    @field_validator("ingredient_ids")
    @classmethod
    def unique_ids(cls, ids):
        if len(ids) != len(set(ids)):
            raise ValueError("Select each ingredient only once.")
        return ids


class TimeBudget(Payload):
    minutes: Count


class Proposal(Payload):
    proposal_id: Text


class Servings(Payload):
    servings: Count


class ServingBaseline(RecipeRef):
    servings: Count


class UnitChange(Payload):
    ingredient_id: ID
    to_unit: Literal["g", "kg", "mL", "L", "tsp", "tbsp", "cup"]


class StepRef(Payload):
    step_id: ID


class TimerRequest(StepRef):
    seconds: Count
    label: Text | None = None


class Feedback(Payload):
    rating: int = Field(ge=1, le=5)
    comment: Text | None = None


DISCOVERY = "discovery"
REVIEW = "recipe_review"
INGREDIENTS = "ingredient_check"
TIME = "time_check"
SERVINGS = "serving_selection"
FINAL = "final_review"
COOK = "cooking"
DONE = "completed"
ENDED = "ended"
PHASES = set(get_args(SessionPhase))
PREP = {REVIEW, INGREDIENTS, TIME, SERVINGS, FINAL}
OPEN = PHASES - {ENDED}
LIVE = OPEN - {DONE}


RULES = {
    "load_home": (Payload, {DISCOVERY}, None),
    "browse_recipes": (Payload, {DISCOVERY}, None),
    "search_recipes": (Search, {DISCOVERY}, None),
    "select_recipe": (SelectRecipe, {DISCOVERY, REVIEW}, REVIEW),
    "back_to_home": (Payload, PREP, DISCOVERY),
    "user_message": (Message, LIVE, None),
    "cancel": (Payload, LIVE, None),
    "undo": (Payload, {REVIEW}, None),
    "redo": (Payload, {REVIEW}, None),
    "missing_ingredients": (Payload, {REVIEW, FINAL}, INGREDIENTS),
    "clear_constraints": (Payload, {REVIEW}, None),
    "submit_ingredients": (Missing, {INGREDIENTS}, REVIEW),
    "insufficient_time": (Payload, {REVIEW, FINAL}, TIME),
    "submit_time": (TimeBudget, {TIME}, REVIEW),
    "accept_proposal": (Proposal, {REVIEW, COOK}, None),
    "reject_proposal": (Proposal, {REVIEW, COOK}, None),
    "back_to_review": (Payload, PREP - {REVIEW}, REVIEW),
    "accept_recipe": (Payload, {REVIEW}, SERVINGS),
    "confirm_serving_baseline": (ServingBaseline, {SERVINGS}, None),
    "set_servings": (Servings, {SERVINGS, FINAL}, FINAL),
    "convert_unit": (UnitChange, {FINAL}, None),
    "confirm_checklist": (RecipeRef, {FINAL}, None),
    "start_cooking": (RecipeRef, {FINAL}, COOK),
    "start_step": (StepRef, {COOK}, None),
    "complete_step": (StepRef, {COOK}, None),
    "previous_step": (Payload, {COOK}, None),
    "return_to_active": (Payload, {COOK}, None),
    "show_instructions": (Payload, {FINAL, COOK}, None),
    "start_timer": (TimerRequest, {COOK}, None),
    "check_timers": (Payload, {COOK}, None),
    "pause_cooking": (Payload, {COOK}, None),
    "resume_cooking": (Payload, {COOK}, None),
    "question": (Message, {COOK}, None),
    "problem": (Message, {COOK}, None),
    "finish_cooking": (Payload, {COOK}, DONE),
    "submit_feedback": (Feedback, {DONE}, None),
    "end_session": (Payload, OPEN, ENDED),
}


class UserEvent(Payload):
    event: Text
    payload: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_payload(self):
        if self.event not in RULES:
            raise ValueError(f"Unknown event: {self.event}")
        schema = RULES[self.event][0]
        validated_payload = schema.model_validate(self.payload)
        self.payload = validated_payload.model_dump(exclude_none=True)
        return self


ResponseType = Literal[
    "recipe_cards",
    "recipe_preview",
    "text",
    "multi_select",
    "numeric_input",
    "clarification",
    "modification_proposal",
    "ingredient_checklist",
    "preparation_overview",
    "cooking_tasks",
    "recovery_proposal",
    "completion",
    "error",
]
RESPONSE_TYPES = list(get_args(ResponseType))


class GraphResponse(Payload):
    """The public display contract. The rest of the workflow state stays server-side."""

    type: ResponseType
    message: Text
    data: dict[str, JsonValue]
    available_actions: list[Text]

    @field_validator("available_actions")
    @classmethod
    def registered_actions(cls, actions: list[str]) -> list[str]:
        if len(set(actions)) != len(actions) or set(actions) - RULES.keys():
            raise ValueError("Actions must be unique registered CookMate events.")
        return actions
