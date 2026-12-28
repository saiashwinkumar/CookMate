"""Serializable session state and graph-specific channels."""

from typing import Annotated, Literal
from uuid import uuid4

from langgraph.channels import EphemeralValue
from typing_extensions import TypedDict

from src.schemas.cooking import CookingSession

SessionPhase = Literal[
    "discovery",
    "recipe_review",
    "ingredient_check",
    "time_check",
    "serving_selection",
    "final_review",
    "cooking",
    "completed",
    "ended",
]


class CookMateState(TypedDict):
    session_id: str
    recommendation_seed: str | None
    phase: SessionPhase
    preferences: dict
    recommendation_query: str
    recommendations: list[dict]
    seen_recipe_ids: list[int | str]
    recipe_history: dict | None
    recipe_enrichment: dict | None
    serving_baseline: dict | None
    pending_request: dict | None
    pending_proposal: dict | None
    missing_ingredient_ids: list[int]
    missing_names: list[str]
    role_assessments: dict
    available_time_minutes: int | None
    available_equipment: list[str] | None
    target_servings: int | None
    unit_preferences: dict
    checklist_for: dict | None
    cooking_session: dict | None
    conversation_history: list[dict]
    feedback: dict | None
    event: str | None
    payload: dict
    decision: dict | None
    tool_results: list[dict]
    response: dict | None


class DiscoveryState(CookMateState, total=False):
    search_criteria: dict
    candidate_recipes: list[dict]
    selected_ids: list


class CustomState(DiscoveryState, total=False):
    branch: str
    action: str
    adaptation_request: str


class SessionInput(TypedDict):
    """Each invocation replaces the whole request, including an omitted payload."""

    request: Annotated[dict, EphemeralValue]


class SessionState(CustomState, SessionInput):
    """Only serialized conversation data and the current event are checkpointed."""


class SessionOutput(TypedDict):
    response: dict


class CookingState(CookMateState, total=False):
    """Private channels for a single turn. Only CookMateState is persisted."""

    session: CookingSession
    route: str
    tasks: list[dict]
    sources: list[dict]
    matched_faq: dict
    assessment: dict


def initialise_cookmate_state(session_id: str | None = None) -> CookMateState:
    return CookMateState(
        session_id=session_id or str(uuid4()),
        recommendation_seed=None,
        phase="discovery",
        preferences={},
        recommendation_query="",
        recommendations=[],
        seen_recipe_ids=[],
        recipe_history=None,
        recipe_enrichment=None,
        serving_baseline=None,
        pending_request=None,
        pending_proposal=None,
        missing_ingredient_ids=[],
        missing_names=[],
        role_assessments={},
        available_time_minutes=None,
        available_equipment=None,
        target_servings=None,
        unit_preferences={},
        checklist_for=None,
        cooking_session=None,
        conversation_history=[],
        feedback=None,
        event=None,
        payload={},
        decision=None,
        tool_results=[],
        response=None,
    )
