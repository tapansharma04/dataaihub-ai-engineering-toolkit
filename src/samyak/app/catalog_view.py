"""Read-only index over the local Model Intelligence overlay.

Does not refresh, write, or fetch. Overlay uniqueness is catalog evidence, not
source-established provider identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from samyak.app.extractors.text_scan import PROVIDER_AZURE
from samyak.app.models import (
    NOTICE_CATALOG_ABSENT,
    NOTICE_CATALOG_OUTDATED,
    NOTICE_CATALOG_SCHEMA,
    NOTICE_CATALOG_STALE,
    NOTICE_CATALOG_UNREADABLE,
    AppNotice,
    CatalogContext,
    MatchKind,
    ProviderBasis,
    ProviderDataAge,
)
from samyak.app.observations import Observation, ObservationKind
from samyak.model.catalog import FreshnessStatus, ModelCatalog
from samyak.model.errors import CatalogNotFoundError, CatalogSchemaError, CatalogStoreError
from samyak.model.facts import Fact, FactStatus, LifecycleState
from samyak.model.records import RECORD_FACT_NAMES, ModelRecord
from samyak.model.store import FileCatalogStore

DEFAULT_MAX_AGE_DAYS = 14

# Providers that `samyak model update` can refresh.
CATALOG_PROVIDERS = ("anthropic", "fireworks", "google", "nvidia", "openai", "together")

# Routing prefixes used by common client libraries, e.g. `openai/gpt-x` or
# `openai:gpt-x`. Azure, Bedrock, Vertex AI, and OpenRouter are absent on purpose:
# they set their own model retirement dates.
_ROUTING_PREFIXES = {
    "openai": "openai",
    "anthropic": "anthropic",
    "gemini": "google",
    "google": "google",
    "google_genai": "google",
    "google-gla": "google",
    "models": "google",
    "together": "together",
    "together_ai": "together",
    "fireworks": "fireworks",
    "fireworks_ai": "fireworks",
    "nvidia": "nvidia",
    "nvidia_nim": "nvidia",
}


@dataclass(frozen=True, slots=True)
class Resolution:
    """Result of resolving one model_reference against a CatalogView."""

    match_kind: MatchKind
    provider_model_id: str
    source_provider_id: str | None = None
    record: ModelRecord | None = None
    candidates: tuple[ModelRecord, ...] = ()
    provider_basis: ProviderBasis | None = None

    @property
    def names_other_provider(self) -> bool:
        """Whether the id belongs to another provider than the one the file uses."""
        return self.match_kind is MatchKind.MODEL_ID_UNIQUE and self.source_provider_id is not None


@dataclass(frozen=True, slots=True)
class CatalogView:
    """In-memory lookup over ``catalog.models``. Built once per analysis."""

    catalog: ModelCatalog
    _by_samyak_id: dict[str, ModelRecord]
    _by_provider_model: dict[tuple[str, str], ModelRecord]
    _by_model_id: dict[str, tuple[ModelRecord, ...]]
    providers: frozenset[str]

    @classmethod
    def from_catalog(cls, catalog: ModelCatalog) -> CatalogView:
        by_samyak_id: dict[str, ModelRecord] = {}
        by_provider_model: dict[tuple[str, str], ModelRecord] = {}
        grouped: dict[str, list[ModelRecord]] = {}
        providers: set[str] = set()
        for record in catalog.models:
            by_samyak_id[record.samyak_id] = record
            by_provider_model[(record.provider_id, record.provider_model_id)] = record
            grouped.setdefault(record.provider_model_id, []).append(record)
            providers.add(record.provider_id)
        by_model_id = {
            model_id: tuple(sorted(rows, key=lambda item: item.samyak_id))
            for model_id, rows in grouped.items()
        }
        return cls(
            catalog=catalog,
            _by_samyak_id=by_samyak_id,
            _by_provider_model=by_provider_model,
            _by_model_id=by_model_id,
            providers=frozenset(providers),
        )

    def freshness_dict(self) -> dict[str, str]:
        freshness = self.catalog.freshness
        return {
            "status": freshness.status.value,
            "generated_at": freshness.generated_at,
            "overlay": freshness.overlay.value,
        }

    def provider_ages(self, now: datetime, max_age_days: int) -> tuple[ProviderDataAge, ...]:
        """Age of each provider's newest verified fact.

        The catalog's own ``generated_at`` moves whenever any one provider is
        refreshed, so it cannot show that another provider's records are old.
        """
        newest: dict[str, datetime] = {}
        for record in self.catalog.models:
            for name in RECORD_FACT_NAMES:
                fact: Fact[object] = getattr(record, name)
                sources = [fact.provenance, *(claim.provenance for claim in fact.claims)]
                for source in sources:
                    stamp = None if source is None else source.verified_at or source.retrieved_at
                    if stamp is None:
                        continue
                    seen = datetime.fromisoformat(stamp)
                    if record.provider_id not in newest or seen > newest[record.provider_id]:
                        newest[record.provider_id] = seen
        fallback = datetime.fromisoformat(self.catalog.generated_at)
        ages: list[ProviderDataAge] = []
        for provider_id in sorted(self.providers):
            verified = newest.get(provider_id, fallback)
            days = max(0, (now - verified).days)
            ages.append(
                ProviderDataAge(
                    provider_id=provider_id,
                    last_verified_at=verified.isoformat(),
                    age_days=days,
                    outdated=days > max_age_days,
                )
            )
        return tuple(ages)

    def record(self, samyak_id: str) -> ModelRecord | None:
        return self._by_samyak_id.get(samyak_id)

    def is_known_model_id(self, value: str) -> bool:
        """Whether ``value`` is exactly a catalog id, optionally with a routing prefix."""
        return value in self._by_model_id or self._prefixed_record(value) is not None

    def has_ending_record(self, model_id: str) -> bool:
        """Whether any provider has deprecated, retired, or rerouted this id."""
        prefixed = self._prefixed_record(model_id)
        records = self._by_model_id.get(model_id, () if prefixed is None else (prefixed,))
        return any(
            item.rerouting.status is FactStatus.KNOWN
            or item.lifecycle.value in {LifecycleState.DEPRECATED, LifecycleState.RETIRED}
            for item in records
        )

    def _prefixed_record(self, value: str) -> ModelRecord | None:
        for separator in ("/", ":"):
            prefix, found, rest = value.partition(separator)
            provider_id = _ROUTING_PREFIXES.get(prefix)
            if found and provider_id is not None:
                record = self._by_provider_model.get((provider_id, rest))
                if record is not None:
                    return record
        return None

    def _prefixed_resolution(self, model_id: str) -> Resolution | None:
        record = self._prefixed_record(model_id)
        if record is None:
            return None
        return Resolution(
            match_kind=MatchKind.MODEL_ID_UNIQUE,
            provider_model_id=model_id,
            candidates=(record,),
            provider_basis=ProviderBasis.MODEL_ID_PREFIX,
        )

    def _other_provider(self, observation: Observation) -> Resolution | None:
        """The one other provider that lists an id the file's own provider does not.

        The id suggests the provider but does not establish it, and the file's SDK
        contradicts it, so ``source_provider_id`` is kept to show the mismatch.
        """
        model_id = observation.location.detected_value
        matches = self._by_model_id.get(model_id, ())
        if len(matches) != 1:
            return None
        return Resolution(
            match_kind=MatchKind.MODEL_ID_UNIQUE,
            provider_model_id=model_id,
            source_provider_id=observation.provider_id,
            candidates=matches,
            provider_basis=ProviderBasis.MODEL_ID,
        )

    def resolve(self, observation: Observation) -> Resolution | None:
        """Resolve a model_reference. Other observation kinds return None."""
        if observation.kind is not ObservationKind.MODEL_REFERENCE:
            return None
        model_id = observation.location.detected_value
        if not model_id:
            return None
        provider_id = observation.provider_id
        if provider_id is not None:
            if provider_id not in self.providers:
                # Azure serves other providers' ids on its own dates; see has_ending_record.
                other = None if provider_id == PROVIDER_AZURE else self._other_provider(observation)
                if other is not None:
                    return other
                return Resolution(
                    match_kind=MatchKind.PROVIDER_NOT_IN_CATALOG,
                    provider_model_id=model_id,
                    source_provider_id=provider_id,
                )
            record = self._by_provider_model.get((provider_id, model_id))
            if record is None:
                prefixed = self._prefixed_resolution(model_id)
                if prefixed is not None:
                    return prefixed
                other = self._other_provider(observation)
                if other is not None:
                    return other
                return Resolution(
                    match_kind=MatchKind.NOT_IN_CATALOG,
                    provider_model_id=model_id,
                    source_provider_id=provider_id,
                )
            return Resolution(
                match_kind=MatchKind.EXACT_IDENTITY,
                provider_model_id=model_id,
                source_provider_id=provider_id,
                record=record,
                provider_basis=ProviderBasis.SOURCE,
            )
        matches = self._by_model_id.get(model_id, ())
        if not matches:
            prefixed = self._prefixed_resolution(model_id)
            if prefixed is not None:
                return prefixed
            return Resolution(
                match_kind=MatchKind.NOT_IN_CATALOG,
                provider_model_id=model_id,
            )
        if len(matches) == 1:
            return Resolution(
                match_kind=MatchKind.MODEL_ID_UNIQUE,
                provider_model_id=model_id,
                candidates=matches,
                provider_basis=ProviderBasis.MODEL_ID,
            )
        return Resolution(
            match_kind=MatchKind.MODEL_ID_AMBIGUOUS,
            provider_model_id=model_id,
            candidates=matches,
        )


def load_catalog_view(
    store: FileCatalogStore | None = None,
    *,
    now: datetime | None = None,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
) -> tuple[CatalogView | None, CatalogContext, tuple[AppNotice, ...]]:
    """Load the overlay read-only. Missing or unreadable catalogs are notices."""
    catalog_store = store if store is not None else FileCatalogStore()
    try:
        catalog = catalog_store.load()
    except CatalogNotFoundError:
        return (
            None,
            CatalogContext(present=False),
            (
                AppNotice(
                    code=NOTICE_CATALOG_ABSENT,
                    message=(
                        "No local Model Intelligence catalog overlay was found. "
                        "Lifecycle rules were not applied. Run `samyak model update` "
                        "to create one; this inspection does not refresh the catalog."
                    ),
                ),
            ),
        )
    except CatalogSchemaError:
        return (
            None,
            CatalogContext(present=False),
            (
                AppNotice(
                    code=NOTICE_CATALOG_SCHEMA,
                    message=(
                        "The local Model Intelligence catalog overlay uses an "
                        "unsupported schema. Lifecycle rules were not applied."
                    ),
                ),
            ),
        )
    except CatalogStoreError:
        return (
            None,
            CatalogContext(present=False),
            (
                AppNotice(
                    code=NOTICE_CATALOG_UNREADABLE,
                    message=(
                        "The local Model Intelligence catalog overlay could not "
                        "be read. Lifecycle rules were not applied."
                    ),
                ),
            ),
        )
    view = CatalogView.from_catalog(catalog)
    notices: list[AppNotice] = []
    if catalog.freshness.status is FreshnessStatus.STALE:
        notices.append(
            AppNotice(
                code=NOTICE_CATALOG_STALE,
                message=(
                    "The local Model Intelligence catalog overlay is labeled "
                    "stale. Lifecycle facts were used as stored."
                ),
            )
        )
    ages = view.provider_ages(now or datetime.now(UTC), max_age_days)
    outdated = [item for item in ages if item.outdated]
    if outdated:
        listed = ", ".join(f"{item.provider_id} ({item.age_days} days old)" for item in outdated)
        commands = " && ".join(f"samyak model update {item.provider_id}" for item in outdated)
        notices.append(
            AppNotice(
                code=NOTICE_CATALOG_OUTDATED,
                message=(
                    f"Saved model data is out of date: {listed}. Shutdowns announced since "
                    f"then are missing from this report. To refresh it, run: {commands}"
                ),
            )
        )
    context = CatalogContext(
        present=True,
        freshness_status=catalog.freshness.status.value,
        generated_at=catalog.freshness.generated_at,
        overlay=catalog.freshness.overlay.value,
        providers=tuple(item.id for item in catalog.providers),
        provider_ages=ages,
    )
    return view, context, tuple(notices)
