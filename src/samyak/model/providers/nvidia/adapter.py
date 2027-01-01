"""Assemble a catalog from captured NVIDIA documentation. No network access."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from samyak.model.catalog import (
    CatalogFreshness,
    CatalogNotice,
    CatalogOverlay,
    FreshnessStatus,
    ModelCatalog,
    SourceRetrieval,
    build_catalog,
)
from samyak.model.facts import FactStatus
from samyak.model.providers.nvidia.normalize import normalize_nvidia_observations
from samyak.model.providers.nvidia.observations import NvidiaModelObservation
from samyak.model.providers.nvidia.parse import parse_nvidia_sources
from samyak.model.providers.nvidia.sources import CapturedSource
from samyak.model.records import RECORD_FACT_NAMES, ModelRecord


def catalog_from_nvidia_sources(
    sources: Sequence[CapturedSource],
    *,
    generated_at: str,
    verified_at: str,
    overlay: CatalogOverlay,
    notices: Sequence[CatalogNotice] = (),
    unchecked_model_ids: frozenset[str] = frozenset(),
) -> ModelCatalog:
    """Parse, normalize, and validate captured NVIDIA documents."""
    observations = _with_known_replacements(parse_nvidia_sources(sources))
    records = normalize_nvidia_observations(
        observations, verified_at=verified_at, unchecked_model_ids=unchecked_model_ids
    )
    retrieved: list[SourceRetrieval] = []
    seen: set[str] = set()
    for source in sources:
        if source.source_id in seen:
            continue
        seen.add(source.source_id)
        retrieved.append(
            SourceRetrieval(source_id=source.source_id, retrieved_at=source.retrieved_at)
        )
    return build_catalog(
        models=records,
        generated_at=generated_at,
        freshness=CatalogFreshness(
            status=FreshnessStatus.AS_OF,
            generated_at=generated_at,
            overlay=overlay,
            oldest_verified_at=_oldest_verified_at(records),
            source_retrieved_at=tuple(retrieved),
        ),
        notices=tuple(notices),
    )


def _with_known_replacements(
    observations: Sequence[NvidiaModelObservation],
) -> tuple[NvidiaModelObservation, ...]:
    """Drop replacement links that do not match a captured API model id.

    Notices link to an endpoint slug, which is not always the API id.
    """
    known = {item.provider_model_id for item in observations}
    return tuple(
        replace(
            item,
            replacements=tuple(name for name in item.replacements if name in known) or None,
        )
        if item.replacements
        else item
        for item in observations
    )


def _oldest_verified_at(records: Sequence[ModelRecord]) -> str | None:
    times: list[str] = []
    for record in records:
        for name in RECORD_FACT_NAMES:
            fact = getattr(record, name)
            if fact.status is FactStatus.KNOWN and fact.provenance is not None:
                stamp = fact.provenance.verified_at
                if stamp is not None:
                    times.append(stamp)
            elif fact.status is FactStatus.CONFLICT:
                for claim in fact.claims:
                    stamp = claim.provenance.verified_at
                    if stamp is not None:
                        times.append(stamp)
    return min(times) if times else None
