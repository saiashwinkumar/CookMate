"""UTC timestamps shared by cooking sessions and timers."""

from datetime import datetime, timezone


def _now(now: datetime | None = None) -> datetime:
    instant = datetime.now(timezone.utc) if now is None else now
    if not isinstance(instant, datetime) or instant.utcoffset() is None:
        raise ValueError("Use a timezone-aware timestamp.")
    return instant.astimezone(timezone.utc)
