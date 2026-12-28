"""Run from the project root with uvicorn src.api.main:app."""
import json
import logging
import os
import time
from uuid import uuid4
from contextlib import asynccontextmanager, closing
from pathlib import Path
from secrets import compare_digest
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.api.projection import SessionView
from src.api.service import Sessions
from src.config import settings
from src.retrieval.catalog import load_catalog
from src.retrieval.qdrant import open_client
from src.schemas.events import Count, Payload, Text, UserEvent
from src.workflows import open_session_graph
from src.utils.request_log import context, log


class SavedRevision(Payload):
    session_id: Text
    revision: Count


@asynccontextmanager
async def lifespan(app):
    secret = os.environ.get("COOKMATE_PROXY_SECRET", "")
    if len(secret) < 32:
        raise RuntimeError("Set COOKMATE_PROXY_SECRET to a shared random secret of at least 32 characters.")
    with closing(open_client()) as client:
        verified_path = os.environ.get("COOKMATE_VERIFIED_CATALOG")
        verified = None
        if verified_path:
            rows = json.loads(Path(verified_path).read_text(encoding="utf-8"))
            verified = {row["recipe_id"]: row for row in rows}
        catalog = load_catalog(client, verified=verified, include_references=True)
        with open_session_graph(catalog) as graph:
            app.state.sessions = Sessions(graph, catalog, settings.SESSION_DB_PATH)
            app.state.secret = secret
            yield


app = FastAPI(title="CookMate", lifespan=lifespan)
base = "/api/cookmate"
bearer = HTTPBearer(auto_error=False)


@app.middleware("http")
async def trace(request: Request, call_next):
    # Generate IDs locally; never copy arbitrary client values into logs.
    request_id = uuid4().hex
    token = context.set({"request_id": request_id, "fallback": False})
    start = time.perf_counter()
    try:
        response = await call_next(request)
        log(status=response.status_code, latency_ms=round((time.perf_counter() - start) * 1000, 2))
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception as exc:
        log(status=500, error=type(exc).__name__, latency_ms=round((time.perf_counter() - start) * 1000, 2))
        return JSONResponse({"detail": "CookMate could not complete the request."}, 500,
                            headers={"X-Request-ID": request_id})
    finally:
        context.reset(token)


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    log(error="validation_failure", fields=[e["loc"] for e in exc.errors()])
    return JSONResponse({"detail": "Invalid request.", "fields": [e["loc"] for e in exc.errors()]}, 422)


@app.exception_handler(Exception)
async def failed(request, exc):
    log(error=type(exc).__name__)
    return JSONResponse({"detail": "CookMate could not complete the request."}, 500)


def owner(request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
          x_cookmate_owner: Annotated[str, Header(min_length=1, max_length=256)]):
    if not credentials or not compare_digest(credentials.credentials.encode(), request.app.state.secret.encode()):
        raise HTTPException(401, "Trusted frontend authentication required.")
    return x_cookmate_owner


Owner = Annotated[str, Depends(owner)]
Key = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128)]


@app.get(base + "/health")
def health(request: Request):
    service = request.app.state.sessions
    return {
        "status": "ready",
        "catalog": len(service.catalog.discovery_cards()),
        "guided_cooking": len(service.catalog.recipes),
        "on_demand_preparation": not service.catalog.exclusive,
        "checkpointer": "sqlite",
        "retrieval": "ready",
        "model_provider": "checked on use",
    }


@app.post(base + "/sessions", status_code=201)
def create(request: Request, identity: Owner, idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=128)] = None, source: SavedRevision | None = None) -> SessionView:
    return request.app.state.sessions.create(identity, idempotency_key, source)


@app.get(base + "/library")
def library(request: Request, identity: Owner):
    return request.app.state.sessions.library(identity)


@app.get(base + "/recipes")
def recipe_detail(request: Request, identity: Owner, recipe_id: str):
    catalog = request.app.state.sessions.catalog
    rid = int(recipe_id) if recipe_id.isdecimal() and int(recipe_id) in catalog.listings else recipe_id
    row = catalog.listings.get(rid)
    if row is None:
        raise HTTPException(404, "Recipe not found.")
    from src.tools.editorial import display_content
    from src.tools.recipe_faq import generated_faqs, public_faqs
    return display_content({**row.detail, 'generated_faqs': public_faqs(generated_faqs(catalog, rid))})


@app.get(base + "/sessions/{session_id}")
def read(session_id: str, request: Request, identity: Owner, revision: int | None = None) -> SessionView:
    return request.app.state.sessions.get(session_id, identity, revision)


@app.post(base + "/sessions/{session_id}/events")
def event(session_id: str, body: UserEvent, request: Request, identity: Owner, idempotency_key: Key,
          expected_revision: Annotated[int, Header(alias="X-Expected-Revision", ge=1)]) -> SessionView:
    return request.app.state.sessions.event(session_id, identity, expected_revision, idempotency_key, body)
