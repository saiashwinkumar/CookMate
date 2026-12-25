"""Exact parsing and rendering of servings, fractions, ranges and units."""

import re
from fractions import Fraction

from text_to_num import alpha2digit

from src.utils.text import _numeric_text

SERVING_UNIT = r"(?:servings?|people|persons?|portions?|diners?)"

_NUMBER = r"(?:\d+ \d+/\d+|\d+/\d+|\d+(?:\.\d+)?|\.\d+)"
_AMOUNT = re.compile(
    rf"(?P<low>{_NUMBER})(?:(?P<sep> *[-–—] *| to )(?P<high>{_NUMBER}))?(?P<suffix>.*)",
    re.IGNORECASE,
)


def _servings(value: str | int | None) -> int:
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        text = re.sub(r"^serves?\s+", "", str(value).strip(), flags=re.I)
        count = re.fullmatch(
            rf"(\d+)(?:\s+{SERVING_UNIT})?",
            _numeric_text(text),
            flags=re.I,
        )
        if count and int(count[1]) > 0:
            return int(count[1])
    raise ValueError(f"Expected a single positive whole serving count, got {value!r}.")


def _parse_amount(value: str | None) -> tuple[list[Fraction], str, str] | None:
    """Return exact bounds, separator and original suffix, or None for non-scalable text."""
    if value is None:
        return None
    text = _numeric_text(value)
    match = _AMOUNT.fullmatch(text)
    if not match:
        if re.match(r"^[−+-]\s*[\d.]|^[+./\d\s-]+$", text):
            raise ValueError(f"Invalid amount {value!r}.")
        return None

    try:
        bounds = [
            sum(Fraction(piece) for piece in part.split())
            for part in (match["low"], match["high"])
            if part
        ]
    except ZeroDivisionError as exc:
        raise ValueError(f"Zero denominator in {value!r}.") from exc
    if min(bounds) <= 0 or bounds[0] > bounds[-1]:
        raise ValueError(f"Expected a positive amount or ascending range, got {value!r}.")

    suffix = match["suffix"]
    # A second measurement or an expression needs review. Do not multiply a partial match.
    if suffix:
        label = suffix.lstrip()
        if not label[:1].isalpha() or re.search(r"[+×=–—]|(?<!\w)\d", label):
            return None
        if re.search(r"\b(?:and|or|to|plus|minus|by|per)\b", label, re.I):
            return None
        if alpha2digit(label, "en", threshold=0) != label:
            return None
    return bounds, match["sep"] or "", suffix


def _format_amount(parsed: tuple[list[Fraction], str, str], factor: Fraction | int = 1) -> str:
    def render(amount):
        whole, rest = divmod(amount, 1)
        if not rest:
            return str(whole)
        return f"{whole} {rest}" if whole else str(rest)

    bounds, separator, suffix = parsed
    return separator.join(render(n * factor) for n in bounds) + suffix
