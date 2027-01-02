"""Classify a project-relative path as application, test, example, or documentation.

A naming heuristic over the path only. File contents are never consulted.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from samyak.app.models import PathContext

_TEST_DIRS = frozenset(
    {
        "test",
        "tests",
        "__tests__",
        "__mocks__",
        "spec",
        "e2e",
        "fixtures",
        "testdata",
        "benchmark",
        "benchmarks",
        "evals",
    }
)
_EXAMPLE_DIRS = frozenset(
    {
        "example",
        "examples",
        "sample",
        "samples",
        "demo",
        "demos",
        "cookbook",
        "cookbooks",
        "tutorial",
        "tutorials",
    }
)
# `_data` holds data files for Jekyll documentation sites.
_DOC_DIRS = frozenset({"doc", "docs", "documentation", "_data"})
_OTHER_HOST = re.compile(r"azure|bedrock|vertex|openrouter|sagemaker")
_TEST_FILE = re.compile(
    r"^(?:test_[^/]*\.py|[^/]*_test\.(?:py|go)|conftest\.py|tests\.py"
    r"|[^/]*\.(?:test|spec)\.[cm]?[jt]sx?)$"
)
_EXAMPLE_FILE = re.compile(r"(?:^|[._-])(?:example|sample|template)(?:[._-]|$)")


def classify_path(relative_path: str) -> PathContext:
    """Return the context of a POSIX project-relative path. Tests win over docs."""
    path = PurePosixPath(relative_path.lower())
    directories = set(path.parts[:-1])
    if directories & _TEST_DIRS or _TEST_FILE.match(path.name):
        return PathContext.TEST
    if directories & _EXAMPLE_DIRS:
        return PathContext.EXAMPLE
    if directories & _DOC_DIRS:
        return PathContext.DOCUMENTATION
    if path.name == "example.py":
        return PathContext.EXAMPLE
    # Only config-like files: `template.py` is normally application code.
    config = path.suffix in {".yaml", ".yml", ".json", ".toml"} or ".env" in path.name
    if config and _EXAMPLE_FILE.search(path.name):
        return PathContext.EXAMPLE
    return PathContext.APPLICATION


def classify_package_path(relative_path: str) -> PathContext:
    """Like ``classify_path``, for a file inside an installed package.

    An ``evals`` or ``spec`` folder there is normally the product, not its tests.
    """
    parts = PurePosixPath(relative_path).parts
    kept = [part for part in parts[:-1] if part.lower() not in {"evals", "spec"}]
    return classify_path("/".join([*kept, *parts[-1:]]))


def names_other_host(relative_path: str) -> bool:
    """Whether the path names a cloud host that sets its own model retirement dates."""
    return _OTHER_HOST.search(relative_path.lower()) is not None
