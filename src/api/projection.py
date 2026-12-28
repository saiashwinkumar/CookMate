"""Allowlisted browser state, reconstructed from a committed checkpoint."""
from datetime import datetime, timezone

from pydantic import BaseModel, Field
from cookmate_schema import RecipeContent
from src.schemas.events import GraphResponse, Feedback
from src.schemas.state import SessionPhase
from src.tools.history import restore_history
from src.tools.sessions import restore_cooking_session, cooking_tasks
from src.tools.scheduling import _duration, cooking_schedule
from src.tools.ingredients import ingredient_groups
from src.tools.glossary import terms_in
from src.tools.editorial import display_content
from src.tools.recipe_faq import generated_faqs, public_faqs
from src.tools.step_questions import publisher_faqs, step_questions
from src.workflows.state import blocking_request, render_response


class Message(BaseModel):
    role: str
    content: str
    sources: list[dict] = Field(default_factory=list)


def chat_messages(history):
    """Hide workflow narration, including untagged narration in older checkpoints."""
    messages = []
    awaiting = False
    for row in history:
        kind = row.get('kind')
        if kind == 'workflow':
            awaiting = False
            continue
        if row.get('role') == 'user':
            messages.append(row)
            awaiting = True
        elif row.get('role') == 'assistant' and (kind == 'chat' or awaiting):
            messages.append(row)
            awaiting = False
    return [Message(**row) for row in messages]


class SessionView(BaseModel):
    session_id: str
    revision: int
    phase: SessionPhase
    response: GraphResponse
    recommendations: list[dict]
    query: str
    recipe_id: int | str | None
    version: int | None
    approved_version: int | None
    recipe: RecipeContent | None
    modifications: dict
    servings: int | None
    checklist_confirmed: bool
    pending_question: str | None
    pending_proposal: dict | None
    cooking: dict | None
    cooking_methods: list[dict[str, str]] = Field(default_factory=list)
    ingredient_groups: dict[str, list[dict]] = Field(default_factory=dict)
    conversation: list[Message]
    feedback: Feedback | None
    recipe_faqs: list[dict] = Field(default_factory=list)


def project(state, revision, catalog):
    request = blocking_request(state)
    if state.get("pending_request") and not request:
        state = {**state, "pending_request": None}
        state["response"] = render_response(state, catalog)
    history = restore_history(state["recipe_history"]) if state["recipe_history"] else None
    recipe = history.draft_recipe if history else None
    reviewed = generated_faqs(catalog, history.recipe_id, recipe) if history else []
    pending = state["pending_proposal"] or {}
    proposal = {key: pending[key] for key in (
        "proposal_id", "summary", "operations", "notes", "instruction", "alternatives",
        "reason", "preview", "sources", "step_id", "adaptation",
    ) if key in pending}
    cooking = None
    methods = catalog.cooking_methods.get(history.recipe_id, []) if history else []
    if state["cooking_session"]:
        session = restore_cooking_session(state["cooking_session"])
        now = datetime.now(timezone.utc)
        active_instruction = next((step for step in session.recipe.instructions
                                   if step.step_id == session.current_step), None)
        duration = _duration(active_instruction.duration) if active_instruction else None
        cooking = dict(status=session.status, current_step=session.current_step,
                       suggested_timer_seconds=round(duration) if duration and duration >= 1 else None,
                       active_steps=session.active_steps, completed_steps=session.completed_steps,
                       available_steps=session.available_next_steps, tasks=cooking_tasks(session),
                       schedule=cooking_schedule(session, now=now, equipment=state["available_equipment"],
                           unavailable=tuple(state["preferences"].get("unavailable_equipment", [])),
                           pending=bool(pending or state["pending_request"])),
                       timers=[{**timer.model_dump(mode="json"), "remaining": timer.remaining(now)}
                               for timer in session.active_timers])
        if active_instruction:
            cooking['suggested_questions'] = step_questions(session, publisher_faqs(catalog, history.recipe_id), reviewed)
            from src.ingestion.step_context import step_assistance
            from src.ingestion.procedure import previous_method
            instruction_text = ' '.join([active_instruction.action, *active_instruction.monitoring_checks,
                                         *active_instruction.conditional_corrections])
            cooking['glossary'] = terms_in(instruction_text)
            recipe = session.recipe
            method = next((item for item in methods if item.method_id == recipe.method_id), None)
            listing = catalog.listings.get(history.recipe_id)
            extras = listing.detail.get('extras') if listing else None
            unavailable = state["preferences"].get("unavailable_equipment", [])
            baseline = state.get('serving_baseline') or {}
            options = dict(verified_page_hash=extras['page_hash'] if extras else None,
                baseline_servings=baseline.get('servings') if baseline.get('provenance') == 'user_confirmed'
                    and baseline.get('recipe_id') == history.recipe_id else None,
                available_equipment=state['available_equipment'], unavailable_equipment=unavailable)
            assistance = step_assistance(history.recipe_id, recipe, active_instruction, method=method, **options)
            if not assistance:
                previous = previous_method(history.recipe_id, recipe.method_id, recipe.metadata)
                assistance = step_assistance(history.recipe_id, recipe, active_instruction, method=previous, **options)
            cooking['step_assistance'] = assistance
    cards = []
    for card in state["recommendations"]:
        if catalog.exclusive and card['recipe_id'] not in catalog.recipes:
            continue
        if card['recipe_id'] in catalog.listings:
            cards.append(catalog.listings[card['recipe_id']].card)
            continue
        info = catalog.recipes.get(card["recipe_id"])
        cards.append({**card, "description": info.recipe.description if info else None,
                      "cuisine": info.recipe.cuisine if info else None})
    response = GraphResponse.model_validate(state["response"])
    if catalog.exclusive and response.type == 'recipe_cards':
        response.data['recipes'] = cards
    if state["phase"] == "discovery":
        response.available_actions = list(dict.fromkeys([*response.available_actions, "load_home", "browse_recipes"]))
        if state["event"] == "browse_recipes":
            response.data["mode"] = "browse"
    view = SessionView(
        session_id=state["session_id"], revision=revision, phase=state["phase"],
        response=response, recommendations=cards, query=state["recommendation_query"],
        recipe_id=history.recipe_id if history else None, version=history.current_version if history else None,
        approved_version=history.approved_version if history else None,
        recipe=RecipeContent.model_validate(recipe.model_dump(exclude={"metadata"})) if recipe else None,
        modifications={k: v for k, v in history.compare().items() if k != "metadata"} if history and history.current_version else {},
        servings=state["target_servings"], checklist_confirmed=bool(history and state["checklist_for"] ==
            {"recipe_id": history.recipe_id, "version": history.current_version}),
        pending_question=(request or {}).get("question"), pending_proposal=proposal or None,
        cooking=cooking, conversation=chat_messages(state['conversation_history']), feedback=state["feedback"],
        recipe_faqs=public_faqs(reviewed),
        cooking_methods=[{'id': method.method_id, 'name': method.method_name} for method in methods
                         if method.method_id and method.method_name],
        ingredient_groups=ingredient_groups(recipe, {(name, replacement): note
            for (rid, name, replacement), note in catalog.reviewed_swaps.items() if rid == history.recipe_id}) if recipe else {})
    return SessionView.model_validate(display_content(view.model_dump()))
