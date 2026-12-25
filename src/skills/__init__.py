"""CookMate skills."""

from src.config import settings


def cooking_skill(name: str) -> str:
    """Load a cooking prompt only when an agent is invoked."""
    return (settings.SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")


def conversational_response() -> str:
    """Read the shared style instructions when composing a live reply."""
    return (settings.SKILLS_DIR / "conversational_response" / "SKILL.md").read_text(
        encoding="utf-8"
    )
