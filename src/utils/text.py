"""Normalisation for ingredient matching and exact numeric text."""

import re
import unicodedata
from collections.abc import Iterator

from text_to_num import alpha2digit


def _key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _numeric_text(text: str) -> str:
    # Separate adjacent whole numbers and Unicode fractions before normalising.
    parts = []
    for char in text.strip():
        if unicodedata.decomposition(char).startswith("<fraction>"):
            if parts and parts[-1].isdecimal():
                parts.append(" ")
            parts.append(unicodedata.normalize("NFKC", char))
        else:
            parts.append(char)
    text = "".join(parts).replace("⁄", "/").strip()
    text = re.sub(r"(?<=\d)\s*/\s*(?=\d)", "/", text)
    if text and text[0].isalpha():
        text = alpha2digit(text, "en", threshold=0)
    return text


def _words(text: str) -> tuple[str, ...]:
    # Retain combining marks in names written in non-Latin scripts.
    return tuple(
        "".join(
            c if c.isalnum() or unicodedata.category(c).startswith("M") else " " for c in _key(text)
        ).split()
    )


def _forms(phrase: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
    """Possible singular forms of a token sequence. Exact spellings take priority."""
    if not phrase:
        return
    yield phrase
    word = phrase[-1]
    for ending, replacement in (("ies", "y"), ("es", ""), ("s", "")):
        if word.endswith(ending) and len(word) > len(ending) + 1 and not word.endswith("ss"):
            yield (*phrase[:-1], word[: -len(ending)] + replacement)
