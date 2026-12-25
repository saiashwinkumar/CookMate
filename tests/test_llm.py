"""Exercise SDK request serialization and failover without network or paid inference."""

import json
from unittest.mock import Mock

import httpx
import openai
import pytest
from pydantic import ValidationError

from cookmate_schema import RecipeContent
from src.config import settings
from src.llm import client, openai_provider
from src.llm.base import Generation, GenerationError, ProviderError
from src.schemas.modifications import AdaptationDecision, ModificationPlan
from src.schemas.review import _ReviewReply
from src.schemas.search import RecipeSearchCriteria

HISTORY = [
    {"role": "system", "content": "Give cooking advice."},
    {"role": "user", "content": "Rice?"},
    {"role": "assistant", "content": "Which dish?"},
    {"role": "user", "content": "Pilaf"},
]


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-credential")
    for k, v in {
        "PRIMARY_LLM_PROVIDER": "openai",
        "PRIMARY_LLM_MODEL": "gpt-5.4-mini",
        "ENABLE_LLM_FALLBACK": True,
        "FALLBACK_LLM_PROVIDER": "ollama",
        "LLM_MAX_RETRIES": 1,
    }.items():
        monkeypatch.setattr(settings, k, v)
    monkeypatch.setattr(client.time, "sleep", lambda delay: None)
    fallback = Mock(return_value=Generation("fallback text", "local"))
    monkeypatch.setitem(client.PROVIDERS, "ollama", fallback)
    original = openai.OpenAI
    calls = []

    def install(handler):
        def transport(req):
            calls.append(json.loads(req.content))
            return handler(req)

        monkeypatch.setattr(
            openai_provider.openai,
            "OpenAI",
            lambda **kw: original(
                **kw, http_client=httpx.Client(transport=httpx.MockTransport(transport))
            ),
        )

    return install, calls, fallback


def reply(text, refusal=False):
    part = (
        {"type": "refusal", "refusal": "declined"}
        if refusal
        else {"type": "output_text", "text": text, "annotations": []}
    )
    return httpx.Response(
        200,
        json={
            "id": "resp_test",
            "object": "response",
            "status": "completed",
            "model": "gpt-5.4-mini",
            "output": [{"type": "message", "role": "assistant", "content": [part]}],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        },
    )


def test_generation(service, monkeypatch):
    install, calls, fallback = service
    install(lambda req: reply("answer"))
    monkeypatch.setattr(settings, "LLM_PRICING", {"gpt-5.4-mini": {"input": 1, "output": 2}})
    result = client.chat(
        task="test", messages=HISTORY, provider_options={"openai": {"max_output_tokens": 256}}
    )
    assert result["message"]["content"] == "answer"
    assert calls[0]["input"] == HISTORY and calls[0]["max_output_tokens"] == 256
    assert result["diagnostics"]["estimated_cost_usd"] == 20 / 1e6
    assert result["diagnostics"]["latency_seconds"] >= 0
    fallback.assert_not_called()


@pytest.mark.parametrize(
    "schema",
    [RecipeContent, ModificationPlan, _ReviewReply, AdaptationDecision, RecipeSearchCriteria],
)
def test_schema_serialization(service, schema):
    install, calls, _ = service
    install(lambda req: reply('{"semantic_query":"pilaf"}'))
    client.chat(task="schema", messages=HISTORY, format=schema.model_json_schema())
    fmt = calls[0]["text"]["format"]

    def inspect(node):
        if isinstance(node, dict):
            assert not {"default", "oneOf", "discriminator"}.intersection(node)
            if "properties" in node:
                assert node["additionalProperties"] is False and set(node["required"]) == set(
                    node["properties"]
                )
            for v in node.values():
                inspect(v)
        if isinstance(node, list):
            for v in node:
                inspect(v)

    assert fmt["strict"] and fmt["type"] == "json_schema"
    inspect(fmt["schema"])
    assert (
        client.structured(RecipeSearchCriteria, task="parse", messages=HISTORY).semantic_query
        == "pilaf"
    )


@pytest.mark.parametrize(
    "status,code,n,reason",
    [
        (401, "invalid_api_key", 1, "authentication"),
        (429, "insufficient_quota", 1, "quota"),
        (429, "rate_limit_exceeded", 2, "rate_limit"),
        (503, "server_error", 2, "temporary_error"),
        (408, "timeout", 2, "timeout"),
    ],
)
def test_http_failover(service, status, code, n, reason, caplog):
    install, calls, fallback = service
    install(
        lambda req: httpx.Response(
            status, json={"error": {"message": "test-credential", "code": code}}
        )
    )
    diag = client.chat(task="test", messages=HISTORY)["diagnostics"]
    assert (
        len(calls) == n
        and diag["fallback_reason"] == reason
        and diag["actual_provider"] == "ollama"
    )
    fallback.assert_called_once()
    assert "test-credential" not in caplog.text


@pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.ConnectError])
def test_transport_failure(service, error):
    install, calls, _ = service

    def fail(req):
        raise error("private details", request=req)

    install(fail)
    assert client.chat(task="test", messages=HISTORY)["diagnostics"]["fallback"]
    assert len(calls) == 2


def test_missing_key_and_both_unavailable(service, monkeypatch):
    _, calls, fallback = service
    monkeypatch.delenv("OPENAI_API_KEY")
    fallback.side_effect = ProviderError("network", transient=True)
    with pytest.raises(ProviderError, match="ollama unavailable"):
        client.chat(task="test", messages=HISTORY)
    assert not calls and fallback.call_count == 2


@pytest.mark.parametrize("kind", ["refusal", "validation", "invalid_json", "bad_request", "empty"])
def test_no_failover_on_rejected_or_malformed(service, kind):
    install, calls, fallback = service
    install(
        lambda req: (
            httpx.Response(400, json={"error": {"message": "bad request"}})
            if kind == "bad_request"
            else reply(
                {"empty": "", "invalid_json": "oops"}.get(kind, "{}"), refusal=kind == "refusal"
            )
        )
    )
    with pytest.raises((GenerationError, ValidationError)):
        client.structured(RecipeSearchCriteria, task="parse", messages=HISTORY)
    assert len(calls) == 1
    fallback.assert_not_called()


def test_ingestion_uses_its_own_model_and_ollama_options(service, monkeypatch):
    from src.llm import ollama_provider
    from unittest.mock import patch

    _, calls, _ = service
    monkeypatch.setitem(client.PROVIDERS, "ollama", ollama_provider.generate)
    monkeypatch.setattr(settings, "INGESTION_LLM_MODEL", "local-extractor")
    with patch.object(ollama_provider.ollama, "Client") as factory:
        local = factory.return_value
        local.chat.return_value = {
            "message": {"content": '{"semantic_query":"salad"}'},
            "prompt_eval_count": 12,
            "eval_count": 6,
        }
        result = client.chat(
            task="extract",
            ingestion=True,
            messages=HISTORY,
            options={"num_ctx": 8192},
            think=False,
            format=RecipeSearchCriteria.model_json_schema(),
        )
    factory.assert_called_once_with(timeout=settings.LLM_TIMEOUT)
    assert local.chat.call_args.kwargs["model"] == "local-extractor"
    assert local.chat.call_args.kwargs["options"] == {"num_ctx": 8192}
    assert result["diagnostics"]["input_tokens"] == 12 and not calls
    local.close.assert_called_once()


def test_retry_recovers_on_primary(service):
    install, calls, fallback = service
    responses = iter(
        [httpx.Response(503, json={"error": {"message": "unavailable"}}), reply("ready")]
    )
    install(lambda req: next(responses))
    result = client.chat(task="retry", messages=HISTORY)
    assert len(calls) == 2 and not result["diagnostics"]["fallback"]
    fallback.assert_not_called()
