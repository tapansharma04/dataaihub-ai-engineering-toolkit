"""Recognize values that are obviously not model ids.

Used only for values that are absent from the catalog, so a real catalog id can
never be dropped as a placeholder.
"""

from __future__ import annotations

import re

_WORDS = frozenset(
    {
        "",
        "-",
        "...",
        "n/a",
        "na",
        "nil",
        "none",
        "null",
        "undefined",
        "unknown",
        "model",
        "model-id",
        "model-name",
        "my-model",
        "placeholder",
        "string",
        "tbd",
        "todo",
        "xxx",
        "test",
        "test-model",
        "fake-model",
        "dummy-model",
        "mock-model",
        "example-model",
        "some-model",
    }
)
_YOUR = re.compile(r"^<?your[-_ ]")


def is_placeholder(value: str) -> bool:
    """True for empty, templated, or stand-in values such as ``n/a``."""
    text = value.strip().casefold()
    if text.replace("_", "-") in _WORDS or _YOUR.match(text):
        return True
    return (
        (text.startswith("<") and text.endswith(">"))
        or (text.startswith("{") and text.endswith("}"))
        or (text.startswith("%") and text.endswith("%"))
        or "${" in text
        or "{{" in text
    )
