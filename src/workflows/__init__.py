"""One checkpointed LangGraph invocation per CookMate user event."""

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
from pydantic import ValidationError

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
from src.workflows.events import CookingContext, cook, validate_event
from src.workflows.state import render_response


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
            event = UserEvent.model_validate(request)
            name, payload = event.event, event.payload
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
            if isinstance(exc, ValidationError):
                message = exc.errors(include_input=False)[0]["msg"]
            elif isinstance(exc, ValueError):
                message = str(exc) or "That event could not be processed."
            else:
                message = "Model service unavailable. Check Ollama and retry."
            result = {
                **current,
                "event": request.get("event"),
                "payload": request.get("payload", {}),
                "decision": None,
                "tool_results": [],
                "response": {"type": "error", "message": message},
            }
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


def initialise_session(graph: CompiledStateGraph, session_id: str | None = None) -> RunnableConfig:
    """Create a thread on the home screen or reopen one without replaying its last event."""
    if session_id is None:
        session_id = uuid4().hex
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("Provide a non-empty session ID.")
    config: RunnableConfig = {"configurable": {"thread_id": session_id}}
    if not graph.get_state(config).values:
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
