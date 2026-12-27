"""An owned session points to exactly one published graph checkpoint."""
from contextlib import closing
import json
import sqlite3
from threading import Lock
from uuid import uuid4

from fastapi import HTTPException

from src.api.projection import project
from src.workflows import initialise_session, invoke_event
from src.schemas.review import initialise_agent_state
from src.tools.history import restore_history
from src.tools.summary import get_recipe_summary
from src.workflows.review import begin_recipe_review
from src.workflows.state import review_update, render_response
from src.workflows.events import EventError, validate_event
from src.utils.request_log import context, log


class Sessions:
    @staticmethod
    def observe(view, event):
        if context.get() is not None:
            context.get().update(session_id=view.session_id, event=event,
                                 resulting_phase=view.phase, response_type=view.response.type,
                                 recipe_id=view.recipe_id, version=view.version)
        return view

    def __init__(self, graph, catalog, path):
        self.graph, self.catalog, self.path = graph, catalog, path
        # Local Qdrant is exclusively opened by one service process.
        self.locks = [Lock() for _ in range(128)]
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS api_sessions (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, creation_key TEXT,
                    revision INTEGER NOT NULL, head TEXT NOT NULL, initial_head TEXT NOT NULL, source TEXT NOT NULL, UNIQUE(owner, creation_key));
                CREATE TABLE IF NOT EXISTS api_events (
                    session_id TEXT, key TEXT, request TEXT NOT NULL, revision INTEGER NOT NULL,
                    head TEXT NOT NULL, PRIMARY KEY(session_id, key));
            """)

    def lock(self, value):
        return self.locks[hash(value) % len(self.locks)]

    def snapshot(self, sid, head=None):
        cfg = {"thread_id": sid}
        if head:
            cfg["checkpoint_id"] = head
        return self.graph.get_state({"configurable": cfg})

    def current_catalog(self, state):
        if not self.catalog.exclusive:
            return
        history = state.get('recipe_history')
        ids = [row['recipe_id'] for row in state.get('recommendations', [])]
        if (history and history['recipe_id'] not in self.catalog.recipes) or any(
                rid not in self.catalog.recipes for rid in ids):
            raise HTTPException(409, 'Recipe catalog changed. Start a new session from Discover.')

    def create(self, owner, key=None, source=None):
        origin = source.model_dump_json() if source else ""
        with self.lock(owner), closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute("SELECT id, initial_head, source FROM api_sessions WHERE owner=? AND creation_key=?",
                             (owner, key)).fetchone()
            if row:
                sid, head, prior_source = row
                if origin != prior_source:
                    raise HTTPException(409, "Creation key already used.")
                self.current_catalog(self.snapshot(sid, head).values)
                return self.observe(project(self.snapshot(sid, head).values, 1, self.catalog), "create_session")
            saved = None
            if source:
                self.owned(db, source.session_id, owner)
                if source.revision == 1:
                    row = db.execute("SELECT initial_head FROM api_sessions WHERE id=?", (source.session_id,)).fetchone()
                else:
                    row = db.execute("SELECT head FROM api_events WHERE session_id=? AND revision=?",
                                     (source.session_id, source.revision)).fetchone()
                if not row:
                    raise HTTPException(404, "Saved revision not found.")
                saved = self.snapshot(source.session_id, row[0]).values
                self.current_catalog(saved)
                if not saved["recipe_history"]:
                    raise HTTPException(409, "No recipe in this revision.")
            sid = uuid4().hex
            from hashlib import sha256
            cfg = initialise_session(self.graph, sid, recommendation_seed=sha256(owner.encode()).hexdigest())
            snap = self.graph.get_state(cfg)
            if saved:
                history = restore_history(saved["recipe_history"])
                review = initialise_agent_state()
                begin_recipe_review(review, history.draft_recipe, recipe_id=history.recipe_id)
                changes = {**review_update(review), "phase": "recipe_review", "preferences": saved["preferences"],
                           "response": {"type": "recipe_preview", "message": "Your saved recipe.",
                                        "data": get_recipe_summary(history.draft_recipe)}}
                changes["response"] = render_response({**snap.values, **changes}, self.catalog)
                snap = self.graph.get_state(self.graph.update_state(cfg, changes, as_node="handle_event"))
            view = project(snap.values, 1, self.catalog)
            db.execute("INSERT INTO api_sessions VALUES (?,?,?,?,?,?,?)",
                       (sid, owner, key, 1, snap.config["configurable"]["checkpoint_id"],
                        snap.config["configurable"]["checkpoint_id"], origin))
            return self.observe(view, "create_session")

    def owned(self, db, sid, owner):
        row = db.execute("SELECT revision, head FROM api_sessions WHERE id=? AND owner=?",
                         (sid, owner)).fetchone()
        if not row:
            raise HTTPException(404, "Session not found.")
        return row

    def get(self, sid, owner, saved_revision=None):
        with closing(sqlite3.connect(self.path)) as db:
            revision, head = self.owned(db, sid, owner)
            if saved_revision is not None:
                row = (db.execute("SELECT initial_head FROM api_sessions WHERE id=?", (sid,)).fetchone()
                       if saved_revision == 1 else db.execute(
                           "SELECT head FROM api_events WHERE session_id=? AND revision=?", (sid, saved_revision)).fetchone())
                if not row:
                    raise HTTPException(404, "Saved revision not found.")
                revision, head = saved_revision, row[0]
        state = self.snapshot(sid, head).values
        self.current_catalog(state)
        return self.observe(project(state, revision, self.catalog), "read_session")

    def library(self, owner):
        """Read only owned committed checkpoints; browser history is never authoritative."""
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT id, revision, head FROM api_sessions WHERE owner=?", (owner,)).fetchall()
        history, sessions = [], []
        for sid, revision, head in rows:
            snap = self.snapshot(sid, head)
            state = snap.values
            try:
                self.current_catalog(state)
            except HTTPException:
                continue
            recipe = state.get("recipe_history")
            sessions.append({"session_id": sid, "revision": revision,
                             "recipe_id": recipe["recipe_id"] if recipe else None})
            cooking = state.get("cooking_session")
            if cooking and cooking["status"] == "completed" and recipe:
                title = restore_history(recipe).draft_recipe.recipe.name
                history.append({"session": sid, "slug": json.dumps(recipe["recipe_id"], separators=(",", ":")),
                                "title": title or "Recipe", "date": snap.created_at,
                                "rating": (state.get("feedback") or {}).get("rating", 0)})
        recipes = list(self.catalog.discovery_cards().values())
        return {"recipes": recipes, "history": sorted(history, key=lambda h: h["date"], reverse=True),
                "sessions": sessions}

    def event(self, sid, owner, expected, key, event):
        if context.get() is not None:
            context.get().update(session_id=sid, event=event.event)
        request = json.dumps([expected, event.model_dump()], sort_keys=True)
        with self.lock(sid), closing(sqlite3.connect(self.path)) as db, db:
            revision, head = self.owned(db, sid, owner)
            self.current_catalog(self.snapshot(sid, head).values)
            receipt = db.execute("SELECT request, revision, head FROM api_events WHERE session_id=? AND key=?",
                                 (sid, key)).fetchone()
            if receipt:
                if receipt[0] != request:
                    raise HTTPException(409, "This idempotency key belongs to a different request.")
                log(duplicate=True)
                return project(self.snapshot(sid, receipt[2]).values, receipt[1], self.catalog)
            if expected != revision:
                raise HTTPException(409, "Session updated. Refresh before trying again.")
            snap = self.snapshot(sid, head)
            if context.get() is not None:
                context.get().update(previous_phase=snap.values["phase"])
            try:
                validate_event(snap.values, event.model_dump())
            except EventError as exc:
                log(error="event_validation_failure")
                raise HTTPException(409, str(exc)) from exc
            # Fork from the published head. A crash before the SQL commit leaves
            # an unreachable branch, never a partially published action.
            invoke_event(self.graph, snap.config, event.event, **event.payload)
            result = self.snapshot(sid)
            head = result.config["configurable"]["checkpoint_id"]
            view = project(result.values, revision + 1, self.catalog)
            if context.get() is not None:
                context.get().update(resulting_phase=view.phase, response_type=view.response.type,
                                     recipe_id=view.recipe_id, version=view.version,
                                     error="workflow_error" if view.response.type == "error" else None)
            db.execute("UPDATE api_sessions SET revision=?, head=? WHERE id=?", (view.revision, head, sid))
            db.execute("INSERT INTO api_events VALUES (?,?,?,?,?)", (sid, key, request, view.revision, head))
            return view
