"""Captured NVIDIA documents. No network access.

Four public, unauthenticated document classes describe the hosted catalog:

- the ``/v1/models`` listing: exact API ids that are currently served
- docs.api.nvidia.com index pages: documented model names, including retired ones
- one endpoint specification per model: API id, retirement notice, capabilities
- one endpoint description per model: publisher and display name

NVIDIA removes a retired model from the listing and from its catalog search.
The endpoint specification stays published, so the index pages are what make
retired models discoverable.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import urlparse

from samyak.model.errors import CatalogValidationError
from samyak.model.facts import SourceKind, validate_timestamp
from samyak.model.providers.nvidia.errors import NvidiaParseError

PROVIDER_ID = "nvidia"

LISTING_HOST = "integrate.api.nvidia.com"
DOCS_HOST = "docs.api.nvidia.com"
ENDPOINT_HOST = "api.ngc.nvidia.com"

LISTING_PATH = "/v1/models"
DOCS_PATH_PREFIX = "/nim/reference"
# NVIDIA's public API-catalog organization. Every build.nvidia.com endpoint
# is published under it, whatever the model's own publisher is.
ENDPOINT_PATH_PREFIX = "/v2/endpoints/qc69jvmznzxy"

SOURCE_ID_LISTING = "nvidia-docs-models"
SOURCE_ID_INDEX_PREFIX = "nvidia-docs-index"
SOURCE_ID_MODEL_PAGE_PREFIX = "nvidia-docs-model-page"
SOURCE_ID_MODEL_CARD_PREFIX = "nvidia-docs-model-card"

LISTING_URL = f"https://{LISTING_HOST}{LISTING_PATH}"
REQUIRED_INDEX_PAGE = "llm-apis"
OPTIONAL_INDEX_PAGES = ("visual-models-apis", "multimodal-apis", "retrieval-apis")
_INDEX_PAGES = frozenset({REQUIRED_INDEX_PAGE, *OPTIONAL_INDEX_PAGES})
_SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class NvidiaSourceType(StrEnum):
    """Which class of NVIDIA document a captured body is."""

    LISTING = "listing"
    INDEX = "index"
    MODEL_PAGE = "model_page"
    MODEL_CARD = "model_card"


_SOURCE_KINDS = {
    NvidiaSourceType.LISTING: SourceKind.PROVIDER_API,
    NvidiaSourceType.INDEX: SourceKind.PROVIDER_DOCS,
    NvidiaSourceType.MODEL_PAGE: SourceKind.PROVIDER_DOCS,
    NvidiaSourceType.MODEL_CARD: SourceKind.PROVIDER_DOCS,
}
_MEDIA_TYPES = {
    NvidiaSourceType.LISTING: "application/json",
    NvidiaSourceType.INDEX: "text/markdown",
    NvidiaSourceType.MODEL_PAGE: "application/json",
    NvidiaSourceType.MODEL_CARD: "application/json",
}


def source_type_for_id(source_id: str) -> NvidiaSourceType:
    if source_id == SOURCE_ID_LISTING:
        return NvidiaSourceType.LISTING
    prefix, _, name = source_id.partition(":")
    if prefix == SOURCE_ID_INDEX_PREFIX and name in _INDEX_PAGES:
        return NvidiaSourceType.INDEX
    if prefix == SOURCE_ID_MODEL_PAGE_PREFIX and _SLUG.fullmatch(name):
        return NvidiaSourceType.MODEL_PAGE
    if prefix == SOURCE_ID_MODEL_CARD_PREFIX and _SLUG.fullmatch(name):
        return NvidiaSourceType.MODEL_CARD
    raise NvidiaParseError(f"NVIDIA source_id {source_id!r} is not a known documentation source")


def source_url_for_id(source_id: str) -> str:
    """Return the one URL a source_id may be captured from."""
    source_type = source_type_for_id(source_id)
    if source_type is NvidiaSourceType.LISTING:
        return LISTING_URL
    name = source_id.partition(":")[2]
    if source_type is NvidiaSourceType.INDEX:
        return f"https://{DOCS_HOST}{DOCS_PATH_PREFIX}/{name}.md"
    url = f"https://{ENDPOINT_HOST}{ENDPOINT_PATH_PREFIX}/{name}"
    return url if source_type is NvidiaSourceType.MODEL_CARD else f"{url}/spec"


@dataclass(frozen=True, slots=True)
class NvidiaSourceDescriptor:
    """One NVIDIA document to retrieve."""

    source_id: str

    @property
    def source_type(self) -> NvidiaSourceType:
        return source_type_for_id(self.source_id)

    @property
    def url(self) -> str:
        return source_url_for_id(self.source_id)

    @property
    def path(self) -> str:
        return urlparse(self.url).path


def listing_descriptor() -> NvidiaSourceDescriptor:
    return NvidiaSourceDescriptor(SOURCE_ID_LISTING)


def index_descriptor(page: str) -> NvidiaSourceDescriptor:
    return NvidiaSourceDescriptor(f"{SOURCE_ID_INDEX_PREFIX}:{page}")


def required_source_descriptors() -> tuple[NvidiaSourceDescriptor, ...]:
    return (listing_descriptor(), index_descriptor(REQUIRED_INDEX_PAGE))


def optional_source_descriptors() -> tuple[NvidiaSourceDescriptor, ...]:
    return tuple(index_descriptor(page) for page in OPTIONAL_INDEX_PAGES)


def model_page_descriptors(model_name: str) -> tuple[NvidiaSourceDescriptor, ...]:
    """Candidate endpoint specifications for one documented model name.

    Endpoint slugs spell a version dot as ``.``, ``_``, or ``-`` with no
    documented rule. The specification states the API id, so a candidate only
    has to exist; it never establishes identity by itself.
    """
    name = model_name.lower()
    slugs = dict.fromkeys((name, name.replace(".", "_"), name.replace(".", "-")))
    return tuple(
        NvidiaSourceDescriptor(f"{SOURCE_ID_MODEL_PAGE_PREFIX}:{slug}")
        for slug in slugs
        if _SLUG.fullmatch(slug)
    )


def model_card_descriptor(slug: str) -> NvidiaSourceDescriptor:
    """The endpoint description published beside one endpoint specification."""
    return NvidiaSourceDescriptor(f"{SOURCE_ID_MODEL_CARD_PREFIX}:{slug}")


@dataclass(frozen=True, slots=True)
class CapturedSource:
    """An NVIDIA document already captured. Bytes are not fetched here."""

    source_id: str
    source_url: str
    body: str
    retrieved_at: str
    media_type: str

    def __post_init__(self) -> None:
        if self.source_url != source_url_for_id(self.source_id):
            raise NvidiaParseError("NVIDIA source_id does not match the document URL")
        if not isinstance(self.body, str):
            raise NvidiaParseError("NVIDIA documentation body must be text")
        try:
            validate_timestamp("retrieved_at", self.retrieved_at)
        except CatalogValidationError as exc:
            raise NvidiaParseError(
                "NVIDIA source retrieved_at must be a timezone-aware timestamp"
            ) from exc

    @property
    def source_type(self) -> NvidiaSourceType:
        return source_type_for_id(self.source_id)

    @property
    def slug(self) -> str:
        """Endpoint slug of a specification or description. Empty for the listing."""
        return self.source_id.partition(":")[2]

    @property
    def source_kind(self) -> SourceKind:
        return _SOURCE_KINDS[self.source_type]

    @property
    def body_bytes(self) -> bytes:
        return self.body.encode("utf-8")

    @property
    def content_hash(self) -> str:
        return "sha256:" + hashlib.sha256(self.body_bytes).hexdigest()


def captured_document(
    *, source_id: str, source_url: str, body: str, retrieved_at: str
) -> CapturedSource:
    """Build a captured source. The media type follows from the source_id."""
    return CapturedSource(
        source_id=source_id,
        source_url=source_url,
        body=body,
        retrieved_at=retrieved_at,
        media_type=_MEDIA_TYPES[source_type_for_id(source_id)],
    )
