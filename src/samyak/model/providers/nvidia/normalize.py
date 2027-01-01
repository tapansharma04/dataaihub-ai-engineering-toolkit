"""Normalize NVIDIA observations into canonical ModelRecord values."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import date, datetime
from typing import Any

from samyak.model.errors import CatalogValidationError
from samyak.model.facts import (
    Confidence,
    ContextWindow,
    ContextWindowKind,
    Fact,
    FactClaim,
    FactStatus,
    LifecycleState,
    Modality,
    Provenance,
    validate_timestamp,
)
from samyak.model.identity import IdentityKind, ModelIdentity
from samyak.model.providers.nvidia.errors import NvidiaAdapterError
from samyak.model.providers.nvidia.observations import NvidiaLifecycle, NvidiaModelObservation
from samyak.model.providers.nvidia.sources import PROVIDER_ID, NvidiaSourceType
from samyak.model.records import ModelRecord

_SOURCE_RANK = {
    NvidiaSourceType.MODEL_PAGE: 2,
    NvidiaSourceType.LISTING: 1,
    NvidiaSourceType.INDEX: 0,
    NvidiaSourceType.MODEL_CARD: 0,
}
_MODALITY = {
    "text": Modality.TEXT,
    "image": Modality.IMAGE,
    "audio": Modality.AUDIO,
    "video": Modality.VIDEO,
}
_LIFECYCLE = {
    NvidiaLifecycle.DEPRECATED: LifecycleState.DEPRECATED,
    NvidiaLifecycle.RETIRED: LifecycleState.RETIRED,
}


def normalize_nvidia_observations(
    observations: Sequence[NvidiaModelObservation],
    *,
    verified_at: str,
    unchecked_model_ids: frozenset[str] = frozenset(),
) -> tuple[ModelRecord, ...]:
    """Map NVIDIA observations to canonical records. Does not invent facts.

    ``unchecked_model_ids`` are listed models with no readable endpoint
    specification. They are not reported as active: the listing keeps some
    models past their end-of-support date.
    """
    if not observations:
        raise NvidiaAdapterError("NVIDIA observations are missing")
    try:
        validate_timestamp("verified_at", verified_at)
    except CatalogValidationError as exc:
        raise NvidiaAdapterError("verified_at must be a timezone-aware ISO-8601 timestamp") from exc
    grouped: dict[str, list[NvidiaModelObservation]] = defaultdict(list)
    for observation in observations:
        grouped[observation.provider_model_id].append(observation)
    try:
        return tuple(
            _record_for(model_id, group, verified_at, model_id in unchecked_model_ids)
            for model_id, group in grouped.items()
        )
    except CatalogValidationError as exc:
        raise NvidiaAdapterError("NVIDIA observations could not be normalized") from exc


def _record_for(
    model_id: str,
    group: Sequence[NvidiaModelObservation],
    verified_at: str,
    unchecked: bool,
) -> ModelRecord:
    identity = ModelIdentity(provider_id=PROVIDER_ID, provider_model_id=model_id)
    fallback = max(group, key=lambda item: _SOURCE_RANK[item.source.source_type])

    def merged(extract: Callable[[NvidiaModelObservation], Any]) -> Fact[Any]:
        return _merge(group, extract, verified_at)

    def dated(extract: Callable[[NvidiaModelObservation], Any]) -> Fact[Any]:
        fact = merged(extract)
        # A read notice that omits the field is "unknown", not "not checked".
        if fact.status is FactStatus.NOT_VERIFIED and any(item.lifecycle for item in group):
            return Fact(status=FactStatus.UNKNOWN, provenance=_provenance(fallback, verified_at))
        return fact

    lifecycle = _lifecycle_fact(group, verified_at, fallback, unchecked=unchecked)
    api_access = merged(lambda item: item.api_access)
    if (
        lifecycle.status is FactStatus.KNOWN
        and lifecycle.value is LifecycleState.RETIRED
        and lifecycle.provenance is not None
    ):
        api_access = Fact(status=FactStatus.KNOWN, value=False, provenance=lifecycle.provenance)
    not_verified: Fact[Any] = Fact(status=FactStatus.NOT_VERIFIED)
    return ModelRecord(
        identity=identity,
        identity_kind=IdentityKind.CANONICAL,
        display_name=merged(lambda item: item.display_name),
        aliases=not_verified,
        resolves_to=not_verified,
        family=not_verified,
        lifecycle=lifecycle,
        deprecated_at=dated(lambda item: item.deprecated_at),
        retirement_at=dated(lambda item: item.retirement_at),
        replacement=dated(lambda item: _replacement_identities(item.replacements, identity)),
        context_window=merged(lambda item: _context_window(item.context_window_tokens)),
        max_input_tokens=not_verified,
        max_output_tokens=not_verified,
        input_modalities=merged(lambda item: _modalities(item.input_modalities)),
        output_modalities=merged(lambda item: _modalities(item.output_modalities)),
        tool_calling=merged(lambda item: item.tool_calling),
        structured_output=merged(lambda item: item.structured_output),
        api_access=api_access,
        availability_scope=not_verified,
        regions=not_verified,
    )


def _observations_for_lifecycle_fields(
    group: Sequence[NvidiaModelObservation],
) -> tuple[NvidiaModelObservation, ...]:
    """Every observation is eligible. NVIDIA publishes one notice per endpoint."""
    return tuple(group)


def _lifecycle_fact(
    group: Sequence[NvidiaModelObservation],
    verified_at: str,
    fallback: NvidiaModelObservation,
    *,
    unchecked: bool = False,
) -> Fact[LifecycleState]:
    stated = _merge(group, lambda item: _lifecycle_value(item, verified_at), verified_at)
    if stated.status is not FactStatus.NOT_VERIFIED:
        return stated
    listed = next((item for item in group if item.listed), None)
    if listed is not None and not unchecked:
        return Fact(
            status=FactStatus.KNOWN,
            value=LifecycleState.ACTIVE,
            provenance=_provenance(listed, verified_at, confidence=Confidence.MEDIUM),
        )
    return Fact(status=FactStatus.UNKNOWN, provenance=_provenance(fallback, verified_at))


def _lifecycle_value(item: NvidiaModelObservation, verified_at: str) -> LifecycleState | None:
    if item.lifecycle is None:
        return None
    if item.retirement_at is not None and (
        date.fromisoformat(item.retirement_at) <= datetime.fromisoformat(verified_at).date()
    ):
        return LifecycleState.RETIRED
    return _LIFECYCLE[item.lifecycle]


def _merge(
    group: Sequence[NvidiaModelObservation],
    extract: Callable[[NvidiaModelObservation], Any],
    verified_at: str,
) -> Fact[Any]:
    """Select the highest-ranked stated value. Equal-rank disagreement conflicts."""
    stated = [(item, value) for item in group if (value := extract(item)) is not None]
    if not stated:
        return Fact(status=FactStatus.NOT_VERIFIED)
    top_rank = max(_SOURCE_RANK[item.source.source_type] for item, _value in stated)
    distinct: list[tuple[NvidiaModelObservation, Any]] = []
    for item, value in stated:
        if _SOURCE_RANK[item.source.source_type] == top_rank and all(
            value != other for _item, other in distinct
        ):
            distinct.append((item, value))
    if len(distinct) == 1:
        item, value = distinct[0]
        return Fact(status=FactStatus.KNOWN, value=value, provenance=_provenance(item, verified_at))
    return Fact(
        status=FactStatus.CONFLICT,
        claims=tuple(
            FactClaim(value=value, provenance=_provenance(item, verified_at))
            for item, value in distinct
        ),
    )


def _provenance(
    item: NvidiaModelObservation,
    verified_at: str,
    *,
    confidence: Confidence = Confidence.HIGH,
) -> Provenance:
    return Provenance(
        provider=item.source.provider,
        source_id=item.source.source_id,
        source_kind=item.source.source_kind,
        source_url=item.source.source_url,
        content_hash=item.source.content_hash,
        retrieved_at=item.source.retrieved_at,
        observed_at=None,
        verified_at=verified_at,
        confidence=confidence,
    )


def _context_window(tokens: int | None) -> ContextWindow | None:
    if tokens is None:
        return None
    return ContextWindow(tokens=tokens, kind=ContextWindowKind.UNKNOWN)


def _modalities(values: tuple[str, ...] | None) -> tuple[Modality, ...] | None:
    if values is None or any(item not in _MODALITY for item in values):
        return None
    return tuple(dict.fromkeys(_MODALITY[item] for item in values)) or None


def _replacement_identities(
    replacements: tuple[str, ...] | None, current: ModelIdentity
) -> tuple[ModelIdentity, ...] | None:
    return (
        tuple(
            ModelIdentity(provider_id=PROVIDER_ID, provider_model_id=item)
            for item in replacements or ()
            if item != current.provider_model_id
        )
        or None
    )
