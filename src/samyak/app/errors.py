"""Errors for Application Readiness.

Not part of the public Samyak API.
"""

from __future__ import annotations

FINDINGS_EXIT_CODE = 1
USAGE_EXIT_CODE = 2
ENGINE_EXIT_CODE = 3


class AppPathError(ValueError):
    """Raised when the application project path is invalid."""


class AppCatalogError(ValueError):
    """Raised when a command cannot work without a saved model catalog."""
