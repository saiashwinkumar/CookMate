"""OpenAI Responses API adapter."""

import os

import openai

from src.llm.base import Generation, GenerationError, ProviderError


def strict_schema(node):
    """Translate tagged Pydantic unions and defaults into the strict JSON Schema subset."""
    if isinstance(node, list):
        return [strict_schema(value) for value in node]
    if not isinstance(node, dict):
        return node
    result = {
        ("anyOf" if key == "oneOf" else key): strict_schema(value)
        for key, value in node.items()
        if key not in {"default", "discriminator"}
    }
    if "properties" in result:
        result.update(required=list(result["properties"]), additionalProperties=False)
    if "const" in result:
        value = result.pop("const")
        if value == []:
            result.update(type="array", items={"type": "integer"}, maxItems=0)
        else:
            result["enum"] = [value]
            result.setdefault("type", {str: "string", bool: "boolean", int: "integer"}[type(value)])
    return result


def generate(model, messages, schema, options, timeout):
    if not os.environ.get("OPENAI_API_KEY"):
        raise ProviderError("missing_credentials")
    params = dict(options)
    allowed = {"temperature", "top_p", "max_output_tokens", "reasoning", "service_tier"}
    if params.keys() - allowed:
        raise GenerationError("Unsupported OpenAI generation parameter.")
    if schema:
        params["text"] = {
            "format": {
                "type": "json_schema",
                "name": "cookmate_response",
                "strict": True,
                "schema": strict_schema(schema),
            }
        }
    try:
        with openai.OpenAI(timeout=timeout, max_retries=0) as client:
            response = client.responses.create(model=model, input=messages, store=False, **params)
    except openai.APITimeoutError:
        raise ProviderError("timeout", transient=True) from None
    except openai.APIConnectionError:
        raise ProviderError("network", transient=True) from None
    except openai.APIStatusError as exc:
        if exc.code in {"content_filter", "safety_violation", "content_policy_violation"}:
            raise GenerationError("The model declined this request.") from None
        if exc.status_code == 401:
            raise ProviderError("authentication") from None
        if exc.code in {"insufficient_quota", "billing_hard_limit_reached"}:
            raise ProviderError("quota") from None
        if exc.status_code in {408, 429} or exc.status_code >= 500:
            reason = {408: "timeout", 429: "rate_limit"}.get(exc.status_code, "temporary_error")
            raise ProviderError(reason, transient=True) from None
        raise GenerationError("OpenAI rejected the generation request.") from None
    except openai.OpenAIError:
        raise GenerationError("Invalid OpenAI response.") from None
    if not isinstance(response, openai.types.responses.Response):
        raise GenerationError("Invalid OpenAI response.")
    if any(
        getattr(part, "type", None) == "refusal"
        for item in response.output or []
        for part in getattr(item, "content", []) or []
    ):
        raise GenerationError("The model declined this request.")
    if response.status == "failed" and getattr(response.error, "code", None) in {
        "server_error",
        "rate_limit_exceeded",
    }:
        raise ProviderError("temporary_error", transient=True)
    if response.status != "completed" or not response.output_text.strip():
        raise GenerationError("Incomplete OpenAI generation.")
    usage = response.usage
    return Generation(
        response.output_text,
        response.model,
        usage.input_tokens if usage else None,
        usage.output_tokens if usage else None,
    )
