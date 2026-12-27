"""One checkpointed LangGraph invocation per CookMate user event."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import httpx
import ollama
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from src.config import settings
from src.retrieval.catalog import RecipeCatalog
from src.schemas.events import COOK, DISCOVERY, ENDED, UserEvent
from src.schemas.state import (
    SessionInput,
    SessionOutput,
    SessionState,
    initialise_cookmate_state,
)
from src.workflows.customization import customize
from src.workflows.discovery import discover
from src.workflows.events import CookingContext, EventError, cook, validate_event
from src.workflows.state import render_response, unanswered_question
from src.tools.validation import ScalingReviewRequired
from src.ingestion.guided import RecipePreparationError


def build_session_graph(
    catalog: RecipeCatalog, *, checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    """Bind live dependencies outside the checkpoints. A fresh saver is isolated by default."""
    graph = StateGraph(
        SessionState,
        input_schema=SessionInput,
        output_schema=SessionOutput,
        context_schema=CookingContext,
    )

    def handle_event(
        state: SessionState, config: RunnableConfig, runtime: Runtime[CookingContext]
    ) -> dict:
        thread_id = config["configurable"]["thread_id"]
        current = state if "session_id" in state else initialise_cookmate_state(thread_id)
        request = state.get("request") or {}
        if not isinstance(request, dict):
            request = {}
        try:
            if catalog.exclusive and current.get('recipe_history') and current['recipe_history']['recipe_id'] not in catalog.recipes:
                raise EventError('Recipe catalog changed. Start a new session from Discover.')
            event = UserEvent.model_validate(request)
            name, payload = event.event, event.payload
            if name in {'user_message', 'question', 'problem'} and (current.get('pending_request') or {}).get('kind') == 'unanswered_question':
                current = {**current, 'pending_request': None}
            if name == "end_session":
                validate_event(current, request)
                result = {
                    **current,
                    **event.model_dump(),
                    "phase": ENDED,
                    "pending_request": None,
                    "pending_proposal": None,
                    "response": {"type": "text", "message": "Session closed."},
                }
                result["response"] = render_response(result)
            elif name == "submit_feedback":
                validate_event(current, request)
                result = {
                    **current,
                    **event.model_dump(),
                    "feedback": payload,
                    "response": {
                        "type": "text",
                        "message": "Thanks for cooking with me and sharing your feedback!",
                    },
                }
                result["response"] = render_response(result)
            elif current["phase"] == DISCOVERY:
                result = discover(current, name, catalog=catalog, **payload)
            elif current["phase"] == COOK or name == "start_cooking":
                result = cook(
                    current,
                    name,
                    client=catalog.client,
                    catalog=catalog,
                    now=runtime.context.now if runtime.context else None,
                    **payload,
                )
            else:
                result = customize(current, name, catalog=catalog, **payload)
        except (ValueError, ConnectionError, httpx.HTTPError, ollama.ResponseError) as exc:
            logging.getLogger(__name__).debug("CookMate event failed", exc_info=exc)
            if isinstance(exc, (EventError, ScalingReviewRequired, RecipePreparationError)):
                message = str(exc)
            elif isinstance(exc, ValueError):
                message = "I couldn’t process that request. Try rephrasing it or choose an available action."
            else:
                message = "Cooking help is temporarily unavailable. Your progress is unchanged."
            result = {
                **current,
                "event": request.get("event"),
                "payload": request.get("payload", {}),
                "decision": None,
                "tool_results": [],
                "response": {"type": "error", "message": message},
            }
            if request.get('event') in {'user_message', 'question', 'problem'} and current['phase'] != DISCOVERY:
                message = (
                    'I don’t have a reliable answer to that yet. Try asking about one ingredient or step, '
                    'or cancel this request to continue.' if isinstance(exc, ValueError) else
                    'I can’t reach cooking help right now. You can retry your question or cancel this request to continue.'
                )
                log = [*current['conversation_history'],
                       {'role': 'user', 'content': request['payload']['message'], 'kind': 'chat'},
                       {'role': 'assistant', 'content': message, 'kind': 'chat'}]
                result.update(response={'type': 'text', 'message': message},
                              pending_request=current.get('pending_request') or unanswered_question(message),
                              conversation_history=log)
                if current.get('cooking_session'):
                    result['cooking_session'] = {**current['cooking_session'], 'conversation_history': log}
            result["response"] = render_response(result, catalog)
        # Repeated requests still need a fresh output even when the screen is identical.
        return {
            k: v for k, v in result.items() if k == "response" or k not in state or state[k] != v
        }

    graph.add_node("handle_event", handle_event)
    graph.add_edge(START, "handle_event")
    graph.add_edge("handle_event", END)
    return graph.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())


@contextmanager
def open_session_graph(
    catalog: RecipeCatalog, path: Path = settings.SESSION_DB_PATH
) -> Iterator[CompiledStateGraph]:
    """Open a durable local graph and release the SQLite connection on exit."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(path)) as saver:
        yield build_session_graph(catalog, checkpointer=saver)


def initialise_session(graph: CompiledStateGraph, session_id: str | None = None, *, recommendation_seed: str | None = None) -> RunnableConfig:
    """Create a thread on the home screen or reopen one without replaying its last event."""
    if session_id is None:
        session_id = uuid4().hex
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("Provide a non-empty session ID.")
    config: RunnableConfig = {"configurable": {"thread_id": session_id}}
    if not graph.get_state(config).values:
        if recommendation_seed is not None:
            graph.update_state(config, {**initialise_cookmate_state(session_id),
                                        'recommendation_seed': recommendation_seed}, as_node='handle_event')
        invoke_event(graph, config, "load_home")
    return config


def invoke_event(
    graph: CompiledStateGraph,
    config: RunnableConfig,
    event: str,
    *,
    now: datetime | None = None,
    **payload,
) -> dict:
    """Send only the next event. Return the public response after the graph reaches END."""
    result = graph.invoke(
        {"request": {"event": event, "payload": payload}},
        config,
        context=CookingContext(now=now),
    )
    return result["response"]
