"""NVIDIA-native observations. These are not canonical ModelRecord values."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from samyak.model.facts import SourceKind
from samyak.model.identity import IdentityKind
from samyak.model.providers.nvidia.errors import NvidiaParseError
from samyak.model.providers.nvidia.sources import PROVIDER_ID, NvidiaSourceType


class NvidiaLifecycle(StrEnum):
    """Lifecycle as stated by a retirement notice. Unstated is ``None``."""

    DEPRECATED = "deprecated"
    RETIRED = "retired"


@dataclass(frozen=True, slots=True)
class NvidiaSourceRef:
    """Provenance fields copied from a captured source."""

    source_id: str
    source_kind: SourceKind
    source_url: str
    content_hash: str
    retrieved_at: str
    source_type: NvidiaSourceType

    @property
    def provider(self) -> str:
        return PROVIDER_ID


@dataclass(frozen=True, slots=True)
class NvidiaModelObservation:
    """Facts extracted from one NVIDIA document for one API model id.

    ``None`` means the source did not state the field. ``False`` is an
    explicit documented negative.
    """

    provider_model_id: str
    source: NvidiaSourceRef
    identity_kind: IdentityKind = IdentityKind.CANONICAL
    display_name: str | None = None
    listed: bool = False
    aliases: tuple[str, ...] | None = None
    resolves_to: str | None = None
    family: str | None = None
    lifecycle: NvidiaLifecycle | None = None
    deprecated_at: str | None = None
    retirement_at: str | None = None
    replacements: tuple[str, ...] | None = None
    context_window_tokens: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    input_modalities: tuple[str, ...] | None = None
    output_modalities: tuple[str, ...] | None = None
    tool_calling: bool | None = None
    structured_output: bool | None = None
    api_access: bool | None = None
    availability_scope: str | None = None
    regions: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not self.provider_model_id or self.provider_model_id != self.provider_model_id.strip():
            raise NvidiaParseError("NVIDIA observation is missing a model identifier")
        if (
            self.deprecated_at is not None
            and self.retirement_at is not None
            and self.retirement_at < self.deprecated_at
        ):
            raise NvidiaParseError(
                f"NVIDIA documentation for {self.provider_model_id} has "
                "retirement_at earlier than deprecated_at"
            )
