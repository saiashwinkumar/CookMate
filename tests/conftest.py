"""Keep offline tests on the local adapter, including with a developer API key present."""

import pytest

from src.config import settings


@pytest.fixture(autouse=True)
def offline_generation(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "ENABLE_INSTRUCTION_TIPS", False)
    monkeypatch.setenv("ENABLE_INSTRUCTION_TIPS", "false")
    monkeypatch.setenv("ENABLE_RECIPE_ENRICHMENT", "false")
    monkeypatch.setattr(settings, "ENABLE_RECIPE_ENRICHMENT", False)
    monkeypatch.setattr(settings, "RECIPE_ENRICHMENT_CACHE", tmp_path / "enrichment")
    monkeypatch.setattr(settings, "PRIMARY_LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "PRIMARY_LLM_MODEL", "qwen3.5:4b")
    monkeypatch.setattr(settings, "INGESTION_LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "ENABLE_LLM_FALLBACK", False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
