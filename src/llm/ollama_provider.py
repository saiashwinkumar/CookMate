"""Local Ollama generation adapter."""

import httpx
import ollama
from src.llm.base import Generation, GenerationError, ProviderError


def generate(model, messages, schema, options, timeout):
    client = ollama.Client(timeout=timeout)
    try:
        reply = client.chat(
            model=model,
            messages=messages,
            stream=False,
            **options,
            **({"format": schema} if schema else {}),
        )
    except httpx.TimeoutException:
        raise ProviderError("timeout", transient=True) from None
    except (ConnectionError, httpx.TransportError):
        raise ProviderError("network", transient=True) from None
    except ollama.ResponseError as exc:
        if exc.status_code >= 500 or exc.status_code == 429:
            raise ProviderError("temporary_error", transient=True) from None
        raise GenerationError("Ollama rejected the generation request.") from None
    finally:
        client.close()
    text = (reply.get("message") or {}).get("content")
    if not isinstance(text, str) or not text.strip():
        raise GenerationError("Empty Ollama generation.")
    return Generation(
        text, reply.get("model") or model, reply.get("prompt_eval_count"), reply.get("eval_count")
    )
