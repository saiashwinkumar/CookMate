"""Repeatable guided-cooking conversations. Fixtures never enter the recipe store."""

import json
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

from cookmate_schema import RecipeInstruction, StructuredRecipe
from evaluations.experiments import run_record
from evaluations.planner import holdout_recipe
from src.config import settings
from src.llm.base import Generation, ProviderError
from src.llm.client import PROVIDERS
from src.schemas.cooking import CookingAnswer, CookingIntent, RecoveryAssessment
from src.schemas.events import GraphResponse
from src.schemas.modifications import AdaptationDecision, ConsistencyReview
from src.schemas.review import _ReviewReply
from src.tools.consistency import validate_consistency
from src.workflows import initialise_session, invoke_event, open_session_graph
from src.workflows.customization import draft
from tests.catalog import catalog_snapshot

DATASET = Path(__file__).with_name("journeys.json")
SCHEMAS = {
    c.__name__: c
    for c in (
        CookingAnswer,
        CookingIntent,
        RecoveryAssessment,
        AdaptationDecision,
        ConsistencyReview,
        _ReviewReply,
    )
}


def waiting_recipe() -> StructuredRecipe:
    """A synthetic chilled salad with non-consecutive IDs and independent work."""
    recipe = holdout_recipe("pear")
    recipe.ingredients[3].name = "kohlrabi"
    recipe.ingredients[4].quantity = "2"
    recipe.ingredients[4].unit = "tsp"
    recipe.recipe.name = "Chilled pear and kohlrabi salad"
    recipe.instructions = [
        RecipeInstruction(
            step_id=sid, action=text, duration=duration, ingredient_ids=refs, dependencies=deps
        )
        for sid, text, duration, refs, deps in [
            (10, "Chill the pears in a bowl.", "10 minutes", [1], []),
            (25, "Peel and slice the kohlrabi.", "3 minutes", [4], []),
            (
                37,
                "Slice the pears and endive and combine with the kohlrabi.",
                "2 minutes",
                [1, 2, 4],
                [10, 25],
            ),
            (42, "Dress with olive oil.", "1 minute", [5], [37]),
            (55, "Scatter chives on top.", "1 minute", [3], [42]),
            (80, "Serve.", "1 minute", [], [55]),
        ]
    ]
    return StructuredRecipe.model_validate(recipe.model_dump())


def _payload(step, before):
    payload = dict(step.get("payload", {}))
    if step["event"] in {"confirm_checklist", "start_cooking", "confirm_serving_baseline"}:
        h = before["recipe_history"]
        payload.update(recipe_id=h["recipe_id"], version=h["current"])
    if step["event"] in {"accept_proposal", "reject_proposal"}:
        payload["proposal_id"] = (before["pending_proposal"] or {}).get("proposal_id", "missing")
    return payload


def _check(step, reply, before, after, calls):
    expected = step["expect"]
    data = reply["data"]
    session = after["cooking_session"] or {}
    proposal = after["pending_proposal"] or {}
    tools = [item["tool"] for item in after["tool_results"]]
    intent = next((c["intent"] for c in calls if c.get("intent")), None)
    new_proposal = reply["type"] in {"modification_proposal", "recovery_proposal"}
    old = before["recipe_history"]
    current = after["recipe_history"]
    checks = {"response": reply["type"] in expected["types"]}
    if old and step["event"] not in {"set_servings", "accept_proposal", "start_cooking"}:
        checks["unchanged"] = current == old
    if "intent" in expected:
        checks["intent"] = intent in expected["intent"]
    if "tools" in expected:
        checks["tools"] = tools == expected["tools"]
    if "contains" in expected:
        checks["context"] = any(
            x.casefold() in reply["message"].casefold() for x in expected["contains"]
        )
    if expected.get("retain_pending"):
        checks["context"] = (
            checks.get("context", True)
            and bool(proposal)
            and proposal == before["pending_proposal"]
        )
    if "parallel" in expected:
        checks["parallel"] = (data.get("schedule", {}).get("parallel") or {}).get(
            "step_id"
        ) == expected["parallel"]
    for key in ("current_step", "completed_steps", "status"):
        if key in expected:
            checks[key] = session.get(key) == expected[key]
    if "remaining" in expected:
        checks["remaining"] = [t["remaining"] for t in data.get("timers", [])] == expected[
            "remaining"
        ]
    if "expired" in expected:
        checks["expired"] = len(data.get("expired", [])) == expected["expired"]
    if "field" in expected:
        checks["field"] = data.get("field") == expected["field"]
    if "version" in expected:
        checks["version"] = current["current"] == expected["version"]
    if "removed" in expected or "added" in expected:
        ingredients = {i.name.casefold() for i in draft(after).ingredients}
        checks["ingredients"] = (
            set(expected.get("removed", [])).isdisjoint(ingredients)
            and set(expected.get("added", [])) <= ingredients
        )
    if "recovered" in expected:
        checks["recovery"] = (
            any(m["action"] == "recovery" for m in session.get("modification_history", []))
            == expected["recovered"]
        )
    if reply["type"] == "modification_proposal" or (
        old and current and old["current"] != current["current"]
    ):
        if new_proposal:
            checks["consistent"] = (
                data.get("consistency", data.get("adaptation", {}).get("consistency", {})).get(
                    "status"
                )
                == "passed"
            )
        else:
            try:
                validate_consistency(draft(before), draft(after))
                checks["consistent"] = True
            except ValueError:
                checks["consistent"] = False
    if expected.get("adaptation"):
        checks["adaptation"] = (
            new_proposal == (expected["adaptation"] == "offer") and checks["response"]
        )
    if step["event"] == "user_message" and not any(
        t.endswith("_proposal") for t in expected["types"]
    ):
        checks["unnecessary_approval"] = new_proposal
    return {
        "passed": all(v for k, v in checks.items() if k != "unnecessary_approval")
        and not checks.get("unnecessary_approval"),
        "actual_intent": intent,
        "actual_tools": tools,
        **checks,
    }


def _instrument(provider, step, calls, live):
    generate = PROVIDERS[provider]

    def measure(model, messages, schema, options, timeout):
        name = schema["title"]
        if live:
            result = generate(model, messages, schema, options, timeout)
        else:
            if provider == "openai" and step.get("fallback"):
                raise ProviderError("missing_credentials")
            result = Generation(json.dumps(step["fixtures"][name]), model)
        record = {
            "provider": provider,
            "model": result.model,
            "schema": name,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
        }
        rates = settings.LLM_PRICING.get(model)
        if rates and result.input_tokens is not None and result.output_tokens is not None:
            record["cost_usd"] = (
                rates["input"] * result.input_tokens + rates["output"] * result.output_tokens
            ) / 1e6
        try:
            parsed = SCHEMAS[name].model_validate_json(result.text)
            record["valid"] = True
            record["intent"] = getattr(getattr(parsed, "decision", parsed), "intent", None)
        except ValueError:
            record["valid"] = False
        calls.append(record)
        return result

    return measure


def evaluate_journeys(*, provider="openai", model=None, live=False, scenarios=None) -> pd.DataFrame:
    """Execute isolated sessions sequentially. Only explicit live runs use real adapters."""
    if provider not in PROVIDERS:
        raise ValueError("Select openai or ollama.")
    model = model or ("gpt-5.4-mini" if provider == "openai" else settings.LOCAL_LLM_MODEL)
    cases = json.loads(DATASET.read_text())
    rows = []
    with TemporaryDirectory() as tmp, catalog_snapshot() as catalog, ExitStack() as stack:
        # Hold retrieval constant. The independent retrieval notebook tests vector search.
        stack.enter_context(patch("src.workflows.events.search", return_value=[]))
        stack.enter_context(patch("src.retrieval.qdrant.search", return_value=[]))
        for key, value in dict(
            PRIMARY_LLM_PROVIDER=provider,
            PRIMARY_LLM_MODEL=model,
            ENABLE_LLM_FALLBACK=not live,
            FALLBACK_LLM_PROVIDER="ollama",
            ENABLE_RECIPE_ENRICHMENT=False,
            ENABLE_INSTRUCTION_TIPS=False,
            RECIPE_ENRICHMENT_CACHE=Path(tmp) / "cache",
        ).items():
            stack.enter_context(patch.object(settings, key, value))
        catalog.recipes["salad"] = waiting_recipe()
        catalog.vectors["salad"] = np.ones_like(next(iter(catalog.vectors.values())))
        catalog.verified["salad"] = {"total_minutes": 20}
        path = Path(tmp) / "run.sqlite"
        for name, turns in cases.items():
            if scenarios is not None and name not in scenarios:
                continue
            graph = stack.enter_context(open_session_graph(catalog, path))
            thread = initialise_session(graph, name)
            clock = datetime(2026, 1, 1, tzinfo=timezone.utc)
            for i, step in enumerate(turns, 1):
                before = graph.get_state(thread).values
                if step.get("reopen"):
                    graph = stack.enter_context(open_session_graph(catalog, path))
                    thread = initialise_session(graph, name)
                clock += timedelta(seconds=step.get("elapsed", 0))
                calls = []
                start = perf_counter()
                adapters = {key: _instrument(key, step, calls, live) for key in PROVIDERS}
                with patch.dict(PROVIDERS, adapters):
                    reply = invoke_event(
                        graph, thread, step["event"], now=clock, **_payload(step, before)
                    )
                elapsed = perf_counter() - start
                GraphResponse.model_validate(reply)
                snapshot = graph.get_state(thread)
                checks = _check(step, reply, before, snapshot.values, calls)
                if step.get("fallback") and not live and provider == "openai":
                    checks["fallback"] = bool(calls and calls[0]["provider"] == "ollama")
                    checks["passed"] &= checks["fallback"]
                rows.append(
                    dict(
                        scenario=name,
                        turn=i,
                        live=live,
                        provider=provider,
                        model=model,
                        event=step["event"],
                        input=step.get("payload", {}),
                        expected=step["expect"],
                        kind=reply["type"],
                        message=reply["message"],
                        calls=calls,
                        latency_seconds=elapsed,
                        ended=not snapshot.next,
                        completed=snapshot.values["phase"] == "completed",
                        **checks,
                    )
                )
    if not rows:
        raise ValueError("Choose at least one existing scenario.")
    result = pd.DataFrame(rows)
    result.attrs.update(
        run_record(
            {
                "Mode": "live" if live else "scripted",
                "Provider": provider,
                "Model": model,
                "Retrieval": "fixed empty vector evidence",
                "Fallback": "disabled" if live else "scripted",
                "Generation options": dict(settings.PLANNER_OPTIONS),
            },
            DATASET,
            Path(__file__),
            Path(__file__).with_name("cases.py"),
            settings.STRUCTURED_RECIPES_PATH,
        )
    )
    return result


def session_metrics(turns: pd.DataFrame) -> pd.DataFrame:
    """One row per session. Unobserved measurements stay missing, including unpriced usage."""
    rows = []
    for keys, group in turns.groupby(["provider", "model", "live", "scenario"], sort=False):
        calls = [call for batch in group.calls for call in batch]
        metrics = dict(zip(["provider", "model", "live", "scenario"], keys))
        for key in (
            "intent",
            "tools",
            "consistent",
            "adaptation",
            "unnecessary_approval",
            "context",
        ):
            metrics[key] = group[key].dropna().mean() if key in group else None
        for key in ("input_tokens", "output_tokens", "cost_usd"):
            metrics[key] = (
                sum(c[key] for c in calls)
                if calls and all(c.get(key) is not None for c in calls)
                else None
            )
        metrics.update(
            structured_validity=sum(c["valid"] for c in calls) / len(calls) if calls else None,
            calls=len(calls),
            latency_seconds=group.latency_seconds.sum(),
            passed=group.passed.all() and group.ended.all(),
            completion=group.completed.any()
            if any("completion" in e["types"] for e in group.expected)
            else None,
        )
        rows.append(metrics)
    return pd.DataFrame(rows)


def human_scores(turns: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Aggregate independent reviewer marks only. Never impute unreviewed responses."""
    keys = ["provider", "model", "live", "scenario", "turn"]
    fields = ["actionability", "naturalness", "unsupported_claim"]
    scored = ratings.dropna(subset=fields)
    if (
        not scored[fields[:2]].isin([0, 1, 2]).all().all()
        or not scored.unsupported_claim.isin([0, 1]).all()
    ):
        raise ValueError(
            "Use 0–2 for actionability and naturalness and 0 or 1 for unsupported claims."
        )
    reviewed = turns[keys].merge(scored[keys + fields], how="left", on=keys, validate="one_to_one")
    return reviewed.groupby(keys[:-1], as_index=False).agg(
        rated=("actionability", "count"),
        actionability=("actionability", "mean"),
        naturalness=("naturalness", "mean"),
        unsupported_claim_rate=("unsupported_claim", "mean"),
    )
