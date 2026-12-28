"""Choose recommendations and classify a review turn without executing edits."""

import json
import random
import re
from collections.abc import Sequence
from copy import deepcopy

from qdrant_client import QdrantClient

from cookmate_schema import StructuredRecipe
from src.agents.grounding import _has_amount, _resolve_operations
from src.config import settings
from src.ingestion.extraction import extract_recipe
from src.llm.client import chat
from src.prompts.generation import (
    COOKING_INTENT,
    COOKING_QUESTION,
    COOKING_RECOVERY,
    REVIEW_INTENT,
)
from src.prompts.review import (
    AMOUNT_PROMPT,
    CLARIFICATION_EXAMPLE,
    FINAL_AMOUNT_PROMPT,
    PLANNER_PROMPT,
    QUESTION_PROMPT,
)
from src.retrieval.qdrant import search_recipes
from src.schemas.cooking import CookingAnswer, CookingIntent, RecoveryAssessment
from src.schemas.review import AgentDecision, AgentState, _ReviewReply
from src.skills import conversational_response, cooking_skill
from src.tools.summary import _recipe_key


def _random_recipe(recipes, seen):
    if not recipes:
        raise ValueError(
            "No recipes are available. Pass extracted recipes to AgentTools(recipes=...)."
        )
    seen = set(seen)
    candidates = recipes if not seen else [r for r in recipes if _recipe_key(r) not in seen]
    if not candidates:
        raise ValueError("All available recipes have been shown in this session.")
    recipe = random.choice(candidates)
    return _recipe_key(recipe), recipe


def _read_only_message(message: str) -> bool:
    """Protect feasibility questions even if the model proposes a valid operation."""
    text = " ".join(message.casefold().split())
    if re.search(
        r"\b(?:can|could|may|might|should|would)\s+(?:i|we)\b|\bwhat if\b|"
        r"\b(?:is|would) (?:it|that|this) (?:be )?(?:possible|okay|ok|feasible)\b",
        text,
    ):
        return True
    return bool(
        re.match(
            r"(?:why|when|where|how (?:do|would|can|much|many|long)|"
            r"what (?:is|are|does|happens)|would (?:it|this|that)|"
            r"(?:can|could|would) you (?:tell|explain|advise))\b",
            text,
        )
    )


def _review_context(state: AgentState, message: str) -> dict:
    recipe = state["recipe_history"].draft_recipe
    draft = recipe.model_dump(exclude_none=True, exclude={"metadata"})
    if not state["pending_request"] and not _read_only_message(message):
        draft = {
            "recipe": draft["recipe"],
            "ingredients": [item.name for item in recipe.ingredients],
            "equipment": [item.name for item in recipe.equipment],
        }
    return {
        "version": state["recipe_version"],
        "current_draft": draft,
        # Includes the original, identified operations, constraints and last question.
        "pending_request": deepcopy(state["pending_request"]),
        "recent_messages": deepcopy(state["conversation_history"][-settings.RECENT_MESSAGES :]),
        "read_only": _read_only_message(message),
        "message": message,
    }


class AgentTools:
    """Choose a recommendation strategy independently of language interpretation."""

    def __init__(
        self,
        *,
        recipes: Sequence[StructuredRecipe] | None = None,
        db: QdrantClient | None = None,
        model: str | None = None,
    ):
        if recipes is not None and db is not None:
            raise ValueError("Choose a recipe list or a search client.")
        self.recipes = recipes
        self.db = db
        self.model = model

    def recommend(self, query: str, seen: list[int | str]) -> tuple[int | str, StructuredRecipe]:
        if self.db is None:
            return _random_recipe(self.recipes, seen)

        if not query:
            raise ValueError("Enter a search request for Qdrant.")

        hits = search_recipes(self.db, query, limit=len(seen) + 1)
        for hit in hits:
            if hit.id not in seen and hit.payload and hit.payload.get("text"):
                return hit.id, extract_recipe(hit.payload)
        raise ValueError("No further recipe was found. Try changing the search preferences.")

    def _chat(self, instructions: str, data: dict, schema: dict | None = None) -> str:
        reply = chat(
            task=(schema or {}).get("title", "recipe_review"),
            model=self.model,
            think=settings.LLM_THINK,
            stream=False,
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ],
            options=settings.PLANNER_OPTIONS,
            **({"format": schema} if schema else {}),
        )
        text = reply["message"]["content"].strip()
        if not text:
            raise ValueError("The model returned an empty response.")
        return text

    def interpret(
        self, state: AgentState, message: str, *, context: dict | None = None
    ) -> _ReviewReply:
        schema = _ReviewReply.model_json_schema()
        # Only an explicit reply to a missing-baseline question may supply this value.
        schema["$defs"]["ScaleServings"]["properties"].pop("base_servings", None)
        if context is not None:
            guidance = (
                FINAL_AMOUNT_PROMPT
                if (context["pending_request"] or {}).get("needs_final_amount")
                else AMOUNT_PROMPT
            )
            raw = self._chat(
                REVIEW_INTENT + guidance + "\n" + conversational_response(), context, schema
            )
            return _ReviewReply.model_validate_json(raw)
        context = _review_context(state, message)
        decision = schema["$defs"]["AgentDecision"]
        decision["required"] = list(decision["properties"])
        if context["read_only"]:
            # Restrict the output grammar as well as the execution path.
            decision["properties"]["intent"] = {"const": "ask_question"}
            decision["properties"]["operations"] = {"const": []}
            decision["properties"]["requires_clarification"] = {"const": False}
            decision["properties"]["clarification_question"] = {"type": "null"}
            schema["required"] = ["decision", "answer"]
            schema["properties"]["answer"] = {"type": "string"}
            prompt = QUESTION_PROMPT
        else:
            prompt = PLANNER_PROMPT
            pending = context["pending_request"]
            if pending or not _has_amount(message):
                prompt += CLARIFICATION_EXAMPLE
            else:
                prompt += AMOUNT_PROMPT
            if pending and pending.get("needs_final_amount"):
                # The old multiplier cannot be used without a baseline. Ask the model for
                # the answer to this question only. Python restores the other known edits.
                decision["properties"]["operations"]["items"] = {"$ref": "#/$defs/UpdateQuantity"}
                prompt = FINAL_AMOUNT_PROMPT
        raw = self._chat(prompt, context, schema)
        return _ReviewReply.model_validate_json(raw)

    def cooking_intent(self, context: dict) -> CookingIntent:
        """Classify and answer routine questions in one generation."""
        raw = self._chat(
            COOKING_INTENT + cooking_skill("cooking_guidance") + conversational_response(),
            context,
            CookingIntent.model_json_schema(),
        )
        return CookingIntent.model_validate_json(raw)

    def cooking_guidance(self, context: dict, *, recovery: bool) -> dict:
        """Generate a contextual reply restricted to the retrieved source IDs."""
        model = RecoveryAssessment if recovery else CookingAnswer
        prompt = COOKING_RECOVERY if recovery else COOKING_QUESTION
        prompt += cooking_skill("cooking_recovery" if recovery else "cooking_guidance")
        schema = model.model_json_schema()
        sources = context["sources"]
        citations = schema["properties"]["source_numbers"]
        if sources:
            citations["items"]["enum"] = list(range(1, len(sources) + 1))
        else:
            citations["maxItems"] = 0
        raw = self._chat(prompt + conversational_response(), context, schema)
        result = model.model_validate_json(raw).model_dump()
        numbers = result.pop("source_numbers")
        if any(n < 1 or n > len(sources) for n in numbers):
            raise ValueError("The cooking response cited an unavailable source.")
        result["sources"] = [
            {key: value for key, value in sources[n - 1].items() if key != "text"}
            for n in dict.fromkeys(numbers)
        ]
        return result


_APPROVAL_QUESTION = "Would you like to approve this draft and start cooking?"


def pan_hazard(message: str, instruction: str) -> str | None:
    """Withhold recipe interventions during a reported pan fire or overheating oil.

    https://www.usfa.fema.gov/prevention/home-fires/prevent-fires/cooking/
    """
    text = message.casefold()
    fire = re.search(r"\b(on fire|caught fire|in flames|grease fire|oil fire|pan fire)\b", text)
    hot_pan = re.search(
        r"\b(oil|ghee|grease|pan|skillet|wok|frying)\b", f"{text} {instruction.casefold()}"
    )
    overheating = re.search(
        r"\b(?:is|are|started|keeps?|now|already|still|it's|there's)\s+"
        r"(?:burning|smoking|overheating|smoke)\b"
        r"|\b(?:see|smell|producing|giving off) smoke\b"
        r"|\b(?:burning|smoking) (?:oil|pan|grease)\b",
        text,
    )
    if fire or (hot_pan and overheating):
        return (
            "Turn off the heat if safe. Do not move the pan or add liquid. "
            "If there is a fire or you feel unsafe, get out and call local emergency services "
            "from outside. Only return to the recipe once it is safe."
        )
    return None


def _simple_reply(intent):
    return _ReviewReply(decision=AgentDecision(intent=intent, requires_clarification=False))


def _command(message: str) -> str:
    return " ".join(message.casefold().split()).rstrip(".!").removeprefix("please ")


def _route_review(
    state: AgentState, message: str, tools: AgentTools, *, context: dict | None = None
) -> _ReviewReply:
    if state["status"] not in {"reviewing", "awaiting_clarification"}:
        raise ValueError("Start a recipe review first.")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Enter a non-empty message.")
    # Keep exact commands usable offline. All other requests use one structured call.
    commands = {
        "approve": "approve_recipe",
        "approve recipe": "approve_recipe",
        "i approve": "approve_recipe",
        "approve this recipe": "approve_recipe",
        "approve the recipe": "approve_recipe",
        "start cooking": "approve_recipe",
        "approve and start cooking": "approve_recipe",
        "end": "end_session",
        "end session": "end_session",
        "close session": "end_session",
        "different recipe": "recommend_another",
        "another recipe": "recommend_another",
    }
    command = _command(message)
    if command in commands:
        return _simple_reply(commands[command])

    message = message.strip()
    if context is not None:
        reply = tools.interpret(state, message, context=context)
        if reply.decision.intent in {"approve_recipe", "end_session"}:
            return _ReviewReply(
                decision=AgentDecision(intent="ask_question", requires_clarification=False),
                answer="Choose Accept recipe to continue or Exit to close the session.",
            )
        if (
            reply.decision.intent in {"modify_recipe", "clarify"}
            and not context["pending_proposal"]
        ):
            return _ReviewReply(decision=_resolve_operations(state, message, reply.decision))
        return reply
    reply = tools.interpret(state, message)
    intent = reply.decision.intent
    if intent == "ask_question":
        return reply
    if _read_only_message(message):
        return _simple_reply("ask_question")
    if intent in {"modify_recipe", "approve_recipe", "end_session"} and "?" in message:
        if not re.match(r"(?:please )?(?:can|could|would|will) you\b", _command(message)):
            return _simple_reply("ask_question")
    if intent == "approve_recipe" and not re.search(
        r"\b(approve|accept|start|begin|ready|proceed|go ahead|let['’]s (?:do|cook)|looks good)\b",
        message,
        re.I,
    ):
        return _ReviewReply(
            decision=AgentDecision(
                intent="clarify",
                requires_clarification=True,
                clarification_question=_APPROVAL_QUESTION,
            )
        )
    if intent in {"modify_recipe", "clarify"}:
        return _ReviewReply(decision=_resolve_operations(state, message, reply.decision))
    return reply


def decide_recipe_intent(
    state: AgentState, message: str, *, tools: AgentTools | None = None
) -> AgentDecision:
    """Preview the interpretation and plan without executing it or updating the session."""
    return _route_review(state, message, tools or AgentTools()).decision


def plan_user_request(state: AgentState, *, tools: AgentTools | None = None) -> AgentDecision:
    """Preview the same complete decision used by agent_turn, without applying it."""
    return decide_recipe_intent(state, state["user_input"], tools=tools)
