"""Request context shared by API orchestration and existing LLM diagnostics."""
from contextvars import ContextVar
import json
import logging

context: ContextVar[dict | None] = ContextVar("cookmate_request", default=None)


def log(**fields):
    logging.getLogger("uvicorn.error").info(json.dumps({
        "component": "cookmate.api", **(context.get() or {}), **fields,
    }, default=str))


def record_generation(diagnostics):
    current = context.get()
    if current is not None:
        current.update(provider=diagnostics["actual_provider"], model=diagnostics["actual_model"],
                       fallback=current.get("fallback", False) or diagnostics["fallback"])
