"""Select providers around a single generation, before application validation or tools."""

import json
import logging
import time

from pydantic import BaseModel

from src.config import settings
from src.llm import openai_provider, ollama_provider
from src.llm.base import GenerationError, Provider, ProviderError
from src.utils.request_log import context, record_generation

logger = logging.getLogger("cookmate.llm")
PROVIDERS: dict[str, Provider] = {
    "openai": openai_provider.generate,
    "ollama": ollama_provider.generate,
}


def chat(
    *,
    task,
    messages,
    model=None,
    format=None,
    ingestion=False,
    options=None,
    think=False,
    stream=False,
    provider_options=None,
):
    """Generate from ordered chat messages. Return compatible content plus call diagnostics."""
    if stream:
        raise ValueError("CookMate generation requires a complete response.")
    requested = settings.INGESTION_LLM_PROVIDER if ingestion else settings.PRIMARY_LLM_PROVIDER
    requested_model = model or (
        settings.INGESTION_LLM_MODEL if ingestion else settings.PRIMARY_LLM_MODEL
    )
    targets = [(requested, requested_model)]
    if (
        not ingestion
        and settings.ENABLE_LLM_FALLBACK
        and requested != settings.FALLBACK_LLM_PROVIDER
    ):
        targets.append((settings.FALLBACK_LLM_PROVIDER, settings.FALLBACK_LLM_MODEL))
    start = time.perf_counter()
    reason = None
    for provider, actual_model in targets:
        if provider not in PROVIDERS:
            raise ValueError("Unknown LLM provider.")
        params = {"think": think, "options": options or {}} if provider == "ollama" else {}
        params.update((provider_options or {}).get(provider, {}))
        for attempt in range(settings.LLM_MAX_RETRIES + 1):
            diag = dict(
                task=task,
                requested_provider=requested,
                requested_model=requested_model,
                actual_provider=provider,
                actual_model=actual_model,
                fallback=provider != requested,
                fallback_reason=reason,
                attempt=attempt + 1,
                input_tokens=None,
                output_tokens=None,
                estimated_cost_usd=None,
            )
            diag.update({key: value for key, value in (context.get() or {}).items()
                         if key in {"request_id", "session_id", "event"}})
            record_generation(diag)
            try:
                result = PROVIDERS[provider](
                    actual_model, messages, format, params, settings.LLM_TIMEOUT
                )
            except ProviderError as exc:
                diag.update(error=exc.reason, latency_seconds=time.perf_counter() - start)
                logger.warning(json.dumps(diag))
                if exc.transient and attempt < settings.LLM_MAX_RETRIES:
                    time.sleep(min(2**attempt, 4))
                    continue
                if reason is None:
                    reason = exc.reason
                if provider == targets[-1][0]:
                    raise ProviderError(f"{provider} unavailable ({exc.reason})") from None
                break
            except GenerationError:
                diag.update(
                    error="generation_rejected", latency_seconds=time.perf_counter() - start
                )
                logger.warning(json.dumps(diag))
                raise
            rates = settings.LLM_PRICING.get(actual_model)
            if rates and result.input_tokens is not None and result.output_tokens is not None:
                diag["estimated_cost_usd"] = (
                    result.input_tokens * rates["input"] + result.output_tokens * rates["output"]
                ) / 1e6
            diag.update(
                actual_model=result.model,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                latency_seconds=time.perf_counter() - start,
            )
            record_generation(diag)
            logger.info(json.dumps(diag))
            return {"message": {"content": result.text}, "model": result.model, "diagnostics": diag}


def structured(schema: type[BaseModel], **kwargs):
    """Generate against a Pydantic schema and apply all local model validators."""
    response = chat(format=schema.model_json_schema(), **kwargs)
    return schema.model_validate_json(response["message"]["content"])
