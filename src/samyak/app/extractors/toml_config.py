"""TOML extractor (stdlib ``tomllib`` only).

Line numbers are omitted: ``tomllib`` does not provide a location map.
"""

from __future__ import annotations

import tomllib
from typing import Any

from samyak.app.extractors.text_scan import (
    PROVIDER_AZURE,
    KnownModelId,
    is_azure_setting,
    known_ids_in,
    names_a_model,
)
from samyak.app.models import EvidenceType, SourceLocation
from samyak.app.observations import Observation, ObservationKind, sort_observations

MODEL_SLOT_KEYS = frozenset({"model", "model_id", "model_name"})


def extract_toml_observations(
    relative_path: str, source: bytes, known: KnownModelId | None = None
) -> tuple[Observation, ...]:
    """Parse TOML bytes and return model-slot observations without invented lines."""
    payload = tomllib.loads(source.decode("utf-8-sig"))
    found: list[Observation] = []
    _walk(relative_path, payload, "", found, known)
    return sort_observations(found)


def _walk(
    path: str,
    value: object,
    prefix: str,
    found: list[Observation],
    known: KnownModelId | None,
    *,
    model_key: bool = False,
) -> None:
    """Record model slots, plus exact catalog ids under any key that names a model."""
    if isinstance(value, str):
        if model_key and known is not None:
            found.extend(
                _reference(path, model_id, prefix) for model_id in known_ids_in(value, known)
            )
        return
    if isinstance(value, dict):
        mapping: dict[Any, Any] = value
        for key, child in mapping.items():
            if not isinstance(key, str):
                continue
            child_path = key if not prefix else f"{prefix}.{key}"
            if key in MODEL_SLOT_KEYS and isinstance(child, str):
                found.append(_reference(path, child, child_path))
                continue
            named = names_a_model(key, inherited=model_key) or is_azure_setting(key)
            _walk(path, child, child_path, found, known, model_key=named)
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            child_path = f"{prefix}[{index}]" if prefix else f"[{index}]"
            _walk(path, child, child_path, found, known, model_key=model_key)


def _reference(path: str, model_id: str, key: str) -> Observation:
    return Observation(
        kind=ObservationKind.MODEL_REFERENCE,
        location=SourceLocation(
            path=path,
            evidence_type=EvidenceType.TOML_VALUE,
            detected_value=model_id,
            config_key=key,
        ),
        provider_id=PROVIDER_AZURE if is_azure_setting(key) else None,
    )
