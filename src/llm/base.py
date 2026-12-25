"""Provider contract and safe failure categories."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Generation:
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class ProviderError(ConnectionError):
    """Only availability failures can trigger fallback."""

    def __init__(self, reason: str, *, transient: bool = False):
        self.reason = reason
        self.transient = transient
        super().__init__(reason)


class GenerationError(ValueError):
    """Refusal, invalid request or unusable output. Never retry across providers."""


class Provider(Protocol):
    def __call__(
        self, model: str, messages: list[dict], schema: dict | None, options: dict, timeout: float
    ) -> Generation: ...
