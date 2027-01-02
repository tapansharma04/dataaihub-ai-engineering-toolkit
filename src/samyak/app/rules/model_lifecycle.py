"""First-slice model lifecycle rules over CatalogView resolutions.

Deprecated/retired/rerouted findings fire for a source-established provider plus exact
catalog identity, and, at lower confidence, when the model id alone matches one
catalog record. Overlay uniqueness never establishes provider.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, date, datetime

from samyak.app.catalog_view import CatalogView, Resolution
from samyak.app.models import (
    ACTIVE_USAGES,
    CATEGORY_MODEL,
    FINDING_MODEL_PROVIDER_AMBIGUOUS,
    FINDING_MODEL_REFERENCE_DEPRECATED,
    FINDING_MODEL_REFERENCE_REROUTED,
    FINDING_MODEL_REFERENCE_RETIRED,
    FINDING_MODEL_REFERENCE_UNKNOWN,
    NOTICE_MODEL_CATALOG_CANDIDATE,
    NOTICE_MODEL_LIFECYCLE_CONFLICT,
    NOTICE_MODEL_ON_OTHER_HOST,
    NOTICE_MODEL_PLACEHOLDER_IGNORED,
    NOTICE_MODEL_REFERENCE_UNCHECKED,
    NOTICE_PROVIDER_NOT_IN_CATALOG,
    AppFinding,
    AppNotice,
    CatalogEvidence,
    Confidence,
    MatchKind,
    ProviderBasis,
    Severity,
    Usage,
    describe_days,
    sort_findings,
)
from samyak.app.observations import Observation, ObservationKind
from samyak.app.path_context import classify_path, names_other_host
from samyak.app.placeholders import is_placeholder
from samyak.model.facts import Fact, FactStatus, LifecycleState, Provenance, Reroute
from samyak.model.identity import IdentityKind, ModelIdentity
from samyak.model.records import ModelRecord

_MAX_PLACES = 5


def apply_model_lifecycle(
    observations: tuple[Observation, ...],
    view: CatalogView | None,
    *,
    max_notices_per_code: int = 50,
    today: date | None = None,
) -> tuple[tuple[AppFinding, ...], tuple[AppNotice, ...]]:
    """Emit lifecycle findings and honesty notices. No-op when catalog is missing."""
    if view is None:
        return (), ()

    as_of = today or datetime.now(UTC).date()
    freshness = view.freshness_dict()
    findings: list[AppFinding] = []
    missing_providers: set[str] = set()
    unchecked_ids: set[str] = set()
    unique_candidates: dict[str, str] = {}
    conflict_by_id: dict[str, tuple[str, ...]] = {}
    placeholders: Counter[str] = Counter()
    other_host: dict[tuple[str, str], list[str]] = {}

    for observation in observations:
        if observation.kind is not ObservationKind.MODEL_REFERENCE:
            continue
        resolution = view.resolve(observation)
        if resolution is None:
            continue
        kind = resolution.match_kind
        if kind is MatchKind.PROVIDER_NOT_IN_CATALOG:
            if resolution.source_provider_id is not None:
                missing_providers.add(resolution.source_provider_id)
                if view.has_ending_record(resolution.provider_model_id):
                    other_host.setdefault(
                        (resolution.source_provider_id, resolution.provider_model_id), []
                    ).append(_pointer(observation))
            continue
        if kind is MatchKind.NOT_IN_CATALOG:
            if is_placeholder(resolution.provider_model_id):
                placeholders[resolution.provider_model_id] += 1
                continue
            if resolution.source_provider_id is None:
                unchecked_ids.add(resolution.provider_model_id)
                continue
            findings.append(_unknown_finding(observation, resolution, freshness))
            continue
        if kind is MatchKind.MODEL_ID_UNIQUE:
            candidate = resolution.candidates[0]
            source_provider = resolution.source_provider_id
            if source_provider is not None and source_provider not in view.providers:
                missing_providers.add(source_provider)
            _record_lifecycle_conflict(candidate, conflict_by_id)
            finding = _lifecycle_finding(observation, resolution, candidate, view, freshness, as_of)
            if finding is not None:
                findings.append(finding)
                continue
            unique_candidates.setdefault(resolution.provider_model_id, candidate.samyak_id)
            continue
        if kind is MatchKind.MODEL_ID_AMBIGUOUS:
            findings.append(_ambiguous_finding(observation, resolution, freshness))
            continue
        if kind is MatchKind.EXACT_IDENTITY and resolution.record is not None:
            record = resolution.record
            _record_lifecycle_conflict(record, conflict_by_id)
            finding = _lifecycle_finding(observation, resolution, record, view, freshness, as_of)
            if finding is not None:
                findings.append(finding)

    notices = _honesty_notices(
        missing_providers=missing_providers,
        unchecked_ids=unchecked_ids,
        unique_candidates=unique_candidates,
        conflict_by_id=conflict_by_id,
        placeholders=placeholders,
        other_host=other_host,
        max_notices_per_code=max_notices_per_code,
    )
    return sort_findings(findings), notices


def _pointer(observation: Observation) -> str:
    location = observation.location
    return (
        location.path if location.line_start is None else f"{location.path}:{location.line_start}"
    )


def _lifecycle_record(record: ModelRecord, view: CatalogView) -> ModelRecord:
    """The record whose lifecycle applies: an unstated alias follows its target."""
    if record.lifecycle.status in {FactStatus.KNOWN, FactStatus.CONFLICT}:
        return record
    if record.rerouting.status is FactStatus.KNOWN:
        return record
    target_id = _resolves_to_samyak_id(record)
    target = None if target_id is None else view.record(target_id)
    return record if target is None else target


def _lifecycle_finding(
    observation: Observation,
    resolution: Resolution,
    record: ModelRecord,
    view: CatalogView,
    freshness: dict[str, str],
    today: date,
) -> AppFinding | None:
    source = _lifecycle_record(record, view)
    fact = source.lifecycle
    reroute = _reroute(source)
    started = reroute is not None and _has_started(reroute, today)
    if reroute is not None:
        code = FINDING_MODEL_REFERENCE_REROUTED
    elif fact.status is not FactStatus.KNOWN:
        return None
    elif fact.value is LifecycleState.DEPRECATED:
        code = FINDING_MODEL_REFERENCE_DEPRECATED
    elif fact.value is LifecycleState.RETIRED:
        code = FINDING_MODEL_REFERENCE_RETIRED
    else:
        return None
    state = None if fact.value is None else fact.value.value
    recorded = str(state)
    if reroute is not None:
        recorded = "rerouted" if started else "due to be rerouted"

    retirement_date = _known_date(source.retirement_at)
    days = None if retirement_date is None else (retirement_date - today).days
    if reroute is not None:
        severity = Severity.MEDIUM
        title = "Rerouted model reference" if started else "Model due to be rerouted"
        why = "The app gets answers from a different model than the one it names."
    elif code == FINDING_MODEL_REFERENCE_RETIRED:
        severity = Severity.HIGH
        title = "Retired model reference"
        why = "Retired models are no longer a supported production target."
    elif days is not None and days <= 0:
        severity = Severity.HIGH
        title = "Deprecated model past its retirement date"
        why = "The documented retirement date has arrived, so requests may already fail."
    else:
        severity = Severity.MEDIUM
        title = "Deprecated model reference"
        why = "Deprecated models may lose support or change behavior."
        if days is not None:
            why = "Requests to this model are expected to fail after its retirement date."

    established = resolution.match_kind is MatchKind.EXACT_IDENTITY
    detected = observation.location.detected_value
    resolves_to = _resolves_to_samyak_id(record)
    notes = ""
    if record.identity_kind is IdentityKind.ALIAS:
        notes += f" Catalog identity is alias {record.samyak_id}."
        if resolves_to is not None:
            notes += f" Catalog alias resolves_to {resolves_to}."
    if established:
        confidence = Confidence.HIGH
        message = (
            f"Source references model {detected!r} (provider {resolution.source_provider_id!r}) "
            f"which the local catalog records as {recorded}.{notes}"
        )
    else:
        confidence = Confidence.MEDIUM
        message = (
            f"Source references model {detected!r}. The provider ({record.provider_id}) was "
            "inferred from the model ID and is not established from source. "
            f"The local catalog records {record.samyak_id} as {recorded}.{notes}"
        )
        if resolution.source_provider_id is not None:
            confidence = Confidence.LOW
            message += (
                " That provider differs from the one this file imports or calls "
                f"({resolution.source_provider_id}), so another service may be serving the "
                "model with different retirement dates."
            )
        elif _is_shared_name(record, resolution):
            confidence = Confidence.LOW
            message += (
                " Other hosts and self-hosted copies can use the same name, so this "
                f"applies only if the app calls {record.provider_id}."
            )
        elif observation.possible_host is not None:
            confidence = Confidence.LOW
            message += (
                f" The same file creates an {observation.possible_host.capitalize()} client, "
                "which can serve this model with different retirement dates."
            )
        elif names_other_host(observation.location.path):
            confidence = Confidence.LOW
            message += (
                " The file path names another model host, which can set different retirement dates."
            )
    if observation.usage is Usage.TOKENIZER:
        message += " The ID selects a tokenizer, which runs locally and keeps working."
    elif observation.usage not in ACTIVE_USAGES and _is_bare_string(observation):
        message += (
            " The ID appears as a plain string, such as a list entry, "
            "so check whether requests use it."
        )
    if reroute is not None:
        message += _reroute_sentence(reroute, started=started, today=today)
    if reroute is None or retirement_date is not None:
        message += _retirement_sentence(source, retirement_date, days)

    provenance = fact.provenance if reroute is None else source.rerouting.provenance
    return AppFinding(
        code=code,
        category=CATEGORY_MODEL,
        severity=severity,
        confidence=confidence,
        title=title,
        message=message,
        why_it_matters=why,
        recommendation=_replacement_recommendation(source, view),
        evidence=observation.location,
        catalog_evidence=CatalogEvidence(
            match_kind=resolution.match_kind,
            provider_model_id=detected,
            samyak_id=record.samyak_id if established else None,
            provider_id=resolution.source_provider_id if established else None,
            identity_kind=record.identity_kind.value,
            lifecycle_status=fact.status.value,
            lifecycle_value=state,
            catalog_freshness=dict(freshness),
            candidate_samyak_ids=() if established else (record.samyak_id,),
            replacement_samyak_ids=_known_replacement_ids(source),
            fact_confidence=_fact_confidence(provenance),
            source_id=None if provenance is None else provenance.source_id,
            source_url=None if provenance is None else provenance.source_url,
            resolves_to_samyak_id=resolves_to,
            provider_basis=resolution.provider_basis,
            inferred_provider_id=None if established else record.provider_id,
            retirement_date=None if retirement_date is None else retirement_date.isoformat(),
            days_until_retirement=days,
            rerouted_to_samyak_id=None if reroute is None else reroute.target.samyak_id,
            rerouted_from=None if reroute is None else reroute.effective_from,
            rerouting_in_effect=started,
        ),
        resolution_source=observation.resolution_source,
        reference_expression=(
            observation.expression if observation.resolution_source is not None else None
        ),
        path_context=classify_path(observation.location.path),
        usage=observation.usage,
    )


def _reroute(record: ModelRecord) -> Reroute | None:
    """The documented reroute, unless the provider records the model as retired."""
    if record.rerouting.status is not FactStatus.KNOWN:
        return None
    if record.lifecycle.value is LifecycleState.RETIRED:
        return None
    return record.rerouting.value


def _has_started(reroute: Reroute, today: date) -> bool:
    """A reroute without a stated date is described as already happening."""
    start = reroute.effective_from
    return start is None or date.fromisoformat(start) <= today


def _reroute_sentence(reroute: Reroute, *, started: bool, today: date) -> str:
    target = reroute.target.provider_model_id
    start = reroute.effective_from
    if started:
        since = "" if start is None else f" Rerouting started on {start}."
        return (
            f" Requests are now answered by {target}. Calls still work, but output, "
            f"price and limits may change.{since}"
        )
    days = (date.fromisoformat(str(start)) - today).days
    return (
        f" From {start} ({describe_days(days)}), requests will be answered by {target}. "
        "Calls will still work, but output, price and limits may change."
    )


def _is_shared_name(record: ModelRecord, resolution: Resolution) -> bool:
    """Whether the bare id also names open weights that other hosts can serve."""
    if resolution.provider_basis is ProviderBasis.MODEL_ID_PREFIX:
        return False
    return names_open_weights(record.provider_model_id)


def names_open_weights(model_id: str) -> bool:
    """Whether an id looks like published weights, such as ``org/model``."""
    if "/" in model_id:
        return not model_id.startswith("accounts/")
    return model_id.startswith(("gemma", "gpt-oss"))


def _is_bare_string(observation: Observation) -> bool:
    location = observation.location
    return (
        location.config_key is None
        and location.symbol is None
        and observation.resolution_source is None
    )


def _known_date(fact: Fact[str]) -> date | None:
    if fact.status is not FactStatus.KNOWN or fact.value is None:
        return None
    return date.fromisoformat(fact.value)


def _retirement_sentence(record: ModelRecord, when: date | None, days: int | None) -> str:
    if when is not None and days is not None:
        return f" Retirement date: {when.isoformat()} ({describe_days(days)})."
    if record.retirement_at.status is FactStatus.CONFLICT:
        listed = ", ".join(sorted({str(item.value) for item in record.retirement_at.claims}))
        return f" Documented retirement dates conflict ({listed}); none was selected."
    return " The local catalog has no retirement date."


def _unknown_finding(
    observation: Observation,
    resolution: Resolution,
    freshness: dict[str, str],
) -> AppFinding:
    detected = observation.location.detected_value
    provider = resolution.source_provider_id or ""
    return AppFinding(
        code=FINDING_MODEL_REFERENCE_UNKNOWN,
        category=CATEGORY_MODEL,
        severity=Severity.INFO,
        confidence=Confidence.HIGH,
        title="Unknown model reference",
        message=(
            f"Provider {provider!r} is established from source, but {detected!r} "
            "is not in that provider's local catalog. Unknown is not invalid, "
            "unsafe, deprecated, or retired."
        ),
        why_it_matters="Absence from the local overlay is not a lifecycle classification.",
        recommendation=(
            "Confirm the model id, or run `samyak model update` separately. "
            "This inspection does not refresh the catalog."
        ),
        evidence=observation.location,
        catalog_evidence=CatalogEvidence(
            match_kind=MatchKind.NOT_IN_CATALOG,
            provider_model_id=detected,
            provider_id=resolution.source_provider_id,
            catalog_freshness=dict(freshness),
        ),
        resolution_source=observation.resolution_source,
        reference_expression=(
            observation.expression if observation.resolution_source is not None else None
        ),
        path_context=classify_path(observation.location.path),
        usage=observation.usage,
    )


def _ambiguous_finding(
    observation: Observation,
    resolution: Resolution,
    freshness: dict[str, str],
) -> AppFinding:
    detected = observation.location.detected_value
    candidate_ids = tuple(item.samyak_id for item in resolution.candidates)
    listed = ", ".join(candidate_ids)
    return AppFinding(
        code=FINDING_MODEL_PROVIDER_AMBIGUOUS,
        category=CATEGORY_MODEL,
        severity=Severity.INFO,
        confidence=Confidence.HIGH,
        title="Ambiguous model provider",
        message=(
            f"Model id {detected!r} matches multiple catalog records ({listed}); "
            "provider is not established from source."
        ),
        why_it_matters="Overlay overlap is not source-established provider identity.",
        recommendation=(
            "Establish the provider in source, for example with a provider SDK "
            "import in the same file."
        ),
        evidence=observation.location,
        catalog_evidence=CatalogEvidence(
            match_kind=MatchKind.MODEL_ID_AMBIGUOUS,
            provider_model_id=detected,
            catalog_freshness=dict(freshness),
            candidate_samyak_ids=candidate_ids,
        ),
        resolution_source=observation.resolution_source,
        reference_expression=(
            observation.expression if observation.resolution_source is not None else None
        ),
        path_context=classify_path(observation.location.path),
        usage=observation.usage,
    )


def _honesty_notices(
    *,
    missing_providers: set[str],
    unchecked_ids: set[str],
    unique_candidates: dict[str, str],
    conflict_by_id: dict[str, tuple[str, ...]],
    placeholders: Counter[str],
    other_host: dict[tuple[str, str], list[str]],
    max_notices_per_code: int,
) -> tuple[AppNotice, ...]:
    notices: list[AppNotice] = []
    for (provider_id, model_id), places in sorted(other_host.items()):
        shown = ", ".join(places[:_MAX_PLACES])
        more = len(places) - _MAX_PLACES
        notices.append(
            AppNotice(
                code=NOTICE_MODEL_ON_OTHER_HOST,
                message=(
                    f"Model id {model_id!r} is used through {provider_id}, which sets its own "
                    "retirement dates, so it is not a finding. The model's own provider has "
                    f"deprecated, retired, or rerouted it. Check {provider_id}'s dates for: "
                    f"{shown}{f', and {more} more' if more > 0 else ''}."
                ),
            )
        )
    for provider_id in sorted(missing_providers):
        notices.append(
            AppNotice(
                code=NOTICE_PROVIDER_NOT_IN_CATALOG,
                message=(
                    f"Provider {provider_id!r} is established from source but has "
                    "no records in the local catalog."
                ),
            )
        )
    if unchecked_ids:
        listed = ", ".join(sorted(unchecked_ids))
        notices.append(
            AppNotice(
                code=NOTICE_MODEL_REFERENCE_UNCHECKED,
                message=(
                    "Model ids without a source-established provider were not "
                    f"found in the local catalog: {listed}."
                ),
            )
        )
    for model_id, samyak_id in sorted(unique_candidates.items()):
        notices.append(
            AppNotice(
                code=NOTICE_MODEL_CATALOG_CANDIDATE,
                message=(
                    f"Model id {model_id!r} has a unique catalog candidate "
                    f"{samyak_id}, which is not recorded as deprecated or "
                    "retired; provider is not established from source."
                ),
            )
        )
    if placeholders:
        notices.append(
            AppNotice(
                code=NOTICE_MODEL_PLACEHOLDER_IGNORED,
                message=(
                    f"Ignored {placeholders.total()} placeholder values in model settings: "
                    f"{', '.join(repr(item) for item in sorted(placeholders))}."
                ),
            )
        )
    for samyak_id, values in sorted(conflict_by_id.items()):
        listed = ", ".join(values)
        notices.append(
            AppNotice(
                code=NOTICE_MODEL_LIFECYCLE_CONFLICT,
                message=(
                    f"Catalog lifecycle for {samyak_id} is in conflict ({listed}); "
                    "no deprecated or retired finding was emitted."
                ),
            )
        )
    return tuple(_cap_notices(notices, max_notices_per_code))


def _cap_notices(notices: list[AppNotice], max_per_code: int) -> list[AppNotice]:
    counts: dict[str, int] = {}
    kept: list[AppNotice] = []
    for notice in notices:
        used = counts.get(notice.code, 0)
        if used >= max_per_code:
            continue
        counts[notice.code] = used + 1
        kept.append(notice)
    return kept


def _record_lifecycle_conflict(
    record: ModelRecord, conflict_by_id: dict[str, tuple[str, ...]]
) -> None:
    fact = record.lifecycle
    if fact.status is not FactStatus.CONFLICT:
        return
    values = tuple(
        sorted(
            {
                claim.value.value if isinstance(claim.value, LifecycleState) else str(claim.value)
                for claim in fact.claims
            }
        )
    )
    conflict_by_id.setdefault(record.samyak_id, values)


def _replacement_recommendation(record: ModelRecord, view: CatalogView) -> str:
    replacements = _known_replacement_ids(record)
    if replacements:
        listed = ", ".join(replacements)
        if len(replacements) == 1:
            advice = f"Replace this reference with {listed}."
        else:
            advice = f"Replace this reference with one of: {listed}."
        for samyak_id in replacements:
            advice += _replacement_warning(samyak_id, view)
        return advice
    if record.replacement.status is FactStatus.CONFLICT:
        return (
            "Catalog replacement is in conflict; no successor was selected. "
            "Do not assume a documented successor."
        )
    return (
        "The local catalog does not establish a successor. "
        "Confirm a currently supported model from provider documentation."
    )


def _replacement_warning(samyak_id: str, view: CatalogView) -> str:
    """Warn when the documented successor is itself going away."""
    successor = view.record(samyak_id)
    reroute = None if successor is None else _reroute(successor)
    if reroute is not None:
        return (
            f" Note: requests to {samyak_id} are themselves rerouted to {reroute.target.samyak_id}."
        )
    if successor is None or successor.lifecycle.status is not FactStatus.KNOWN:
        return ""
    state = successor.lifecycle.value
    if state not in {LifecycleState.DEPRECATED, LifecycleState.RETIRED}:
        return ""
    when = _known_date(successor.retirement_at)
    suffix = "" if when is None else f" (retirement date {when.isoformat()})"
    return f" Note: {samyak_id} is itself {state.value}{suffix}."


def _known_replacement_ids(record: ModelRecord) -> tuple[str, ...]:
    fact = record.replacement
    if fact.status is not FactStatus.KNOWN or fact.value is None:
        return ()
    identities = fact.value
    return tuple(item.samyak_id for item in identities if isinstance(item, ModelIdentity))


def _resolves_to_samyak_id(record: ModelRecord) -> str | None:
    fact = record.resolves_to
    if fact.status is not FactStatus.KNOWN or fact.value is None:
        return None
    target = fact.value
    if isinstance(target, ModelIdentity):
        return target.samyak_id
    return None


def _fact_confidence(provenance: Provenance | None) -> str | None:
    if provenance is None or provenance.confidence is None:
        return None
    return provenance.confidence.value
