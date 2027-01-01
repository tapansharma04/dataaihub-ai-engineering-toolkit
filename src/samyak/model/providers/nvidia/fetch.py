"""Capture public NVIDIA documents over an injected HTTP transport.

The parser does not import this module. No request carries an API key and no
inference endpoint is called.
"""

from __future__ import annotations

from dataclasses import dataclass

from samyak.__version__ import __version__
from samyak.model.catalog import CatalogNotice, CatalogOverlay, ModelCatalog
from samyak.model.http import (
    Clock,
    HttpsTransport,
    HttpTransport,
    TransportError,
    TransportPolicy,
    TransportSecurityError,
    reraise_fetch,
    user_agent,
    with_redirect_rejection,
)
from samyak.model.providers.nvidia.adapter import catalog_from_nvidia_sources
from samyak.model.providers.nvidia.errors import (
    NvidiaAdapterError,
    NvidiaFetchError,
    NvidiaParseError,
)
from samyak.model.providers.nvidia.parse import documented_model_names, parse_nvidia_sources
from samyak.model.providers.nvidia.sources import (
    DOCS_HOST,
    DOCS_PATH_PREFIX,
    ENDPOINT_HOST,
    ENDPOINT_PATH_PREFIX,
    LISTING_HOST,
    LISTING_PATH,
    PROVIDER_ID,
    CapturedSource,
    NvidiaSourceDescriptor,
    NvidiaSourceType,
    captured_document,
    model_card_descriptor,
    model_page_descriptors,
    optional_source_descriptors,
    required_source_descriptors,
)
from samyak.model.source_archive import (
    SourceArchive,
    note_captured,
    note_failure,
    note_parse_failure,
)

_NOTICE_PARTIAL = "PARTIAL_MODEL_PAGES:nvidia"
_NOTICE_SUBSET = "DOCUMENTED_SUBSET:nvidia"
# An endpoint that was withdrawn or never made public answers 403, not 404.
_UNPUBLISHED_STATUSES = frozenset({403, 404})
_MAY_BE_UNPUBLISHED = frozenset({NvidiaSourceType.MODEL_PAGE, NvidiaSourceType.MODEL_CARD})
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


class _DocumentUnpublished(NvidiaFetchError):
    """The server answered that this document is not publicly available."""


@dataclass(frozen=True, slots=True)
class NvidiaRefreshResult:
    """In-memory refresh outcome. Does not write a catalog overlay."""

    ok: bool
    catalog: ModelCatalog | None
    error: str | None
    notices: tuple[CatalogNotice, ...]
    partial: bool


def nvidia_docs_policy() -> TransportPolicy:
    """HTTPS policy for the public NVIDIA hosts this adapter reads."""
    return TransportPolicy(
        allowed_hosts=frozenset({DOCS_HOST, ENDPOINT_HOST, LISTING_HOST}),
        allowed_path_prefixes=frozenset({DOCS_PATH_PREFIX, ENDPOINT_PATH_PREFIX, LISTING_PATH}),
        allowed_content_types=frozenset({"application/json", "text/markdown"}),
        # Specifications with inline example images are about 3 MB.
        max_bytes=8 * 1024 * 1024,
        accept="application/json, text/markdown;q=0.9",
    )


def nvidia_https_transport(*, clock: Clock) -> HttpsTransport:
    """Production transport for public NVIDIA documents. No credentials."""
    return HttpsTransport(
        policy=nvidia_docs_policy(),
        clock=clock,
        user_agent_value=user_agent(__version__),
    )


def capture_nvidia_source(
    transport: HttpTransport, descriptor: NvidiaSourceDescriptor
) -> CapturedSource:
    """GET one document, retrying once on a transient failure."""
    try:
        response = transport.get(descriptor.url)
        retry = response.status in _RETRY_STATUSES
    except TransportSecurityError as exc:
        reraise_fetch(NvidiaFetchError, exc)
    except TransportError:
        retry = True
    if retry:
        try:
            response = transport.get(descriptor.url)
        except TransportError as exc:
            reraise_fetch(NvidiaFetchError, exc)
    if response.status < 200 or response.status >= 300:
        unpublished = response.status in _UNPUBLISHED_STATUSES
        error = _DocumentUnpublished if unpublished else NvidiaFetchError
        raise error(f"NVIDIA documentation {descriptor.source_id} returned HTTP {response.status}")
    if response.final_url != descriptor.url:
        raise with_redirect_rejection(
            NvidiaFetchError("NVIDIA documentation redirected to a different document"), response
        )
    try:
        body = response.body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise NvidiaFetchError("NVIDIA documentation is not UTF-8") from exc
    return captured_document(
        source_id=descriptor.source_id,
        source_url=response.final_url,
        body=body,
        retrieved_at=response.retrieved_at,
    )


def refresh_nvidia_catalog(
    transport: HttpTransport,
    *,
    generated_at: str,
    verified_at: str,
    overlay: CatalogOverlay = CatalogOverlay.USER_CACHE,
    diagnostics: SourceArchive | None = None,
) -> NvidiaRefreshResult:
    """Fetch public NVIDIA documents and build a catalog in memory.

    The model listing and the LLM index are required. Other index pages and
    the per-model specifications and descriptions are best-effort, except that a
    refresh which reads no specification at all fails: it would hold no
    retirement evidence and would replace a catalog that does.
    """
    captured: list[CapturedSource] = []
    try:
        for descriptor in required_source_descriptors():
            try:
                source = capture_nvidia_source(transport, descriptor)
            except NvidiaFetchError as exc:
                note_failure(diagnostics, PROVIDER_ID, descriptor.source_id, descriptor.url, exc)
                raise
            note_captured(diagnostics, PROVIDER_ID, source)
            captured.append(source)
        listed = {item.provider_model_id for item in parse_nvidia_sources(captured)}
    except NvidiaFetchError as exc:
        return _failed(exc)
    except NvidiaAdapterError as exc:
        note_parse_failure(diagnostics, PROVIDER_ID, captured, exc)
        return _failed(exc)

    failures: list[CatalogNotice] = []
    for descriptor in optional_source_descriptors():
        source = _capture_optional(transport, descriptor, diagnostics, failures)
        if source is not None:
            captured.append(source)

    # Listed ids first. The index pages add names the listing no longer has.
    names: dict[str, None] = dict.fromkeys(
        model_id.split("/", 1)[1].lower() for model_id in sorted(listed)
    )
    listed_names = frozenset(names)
    for source in captured:
        if source.source_type is NvidiaSourceType.INDEX:
            names.update(dict.fromkeys(name.lower() for name in documented_model_names(source)))

    pages: list[CapturedSource] = []
    cards: list[CapturedSource] = []
    without_evidence: set[str] = set()
    undocumented = 0
    for name in names:
        page, page_failures = _capture_model_page(transport, name, diagnostics)
        failures.extend(page_failures)
        if page is not None:
            pages.append(page)
            documented = bool(parse_nvidia_sources((page,)))
            if documented or name in listed_names:
                # A display name is worth a request only for a model with an API id.
                card = _capture_optional(
                    transport, model_card_descriptor(page.slug), diagnostics, failures
                )
                if card is not None:
                    cards.append(card)
            if documented:
                continue
        without_evidence.add(name)
        undocumented += not page_failures
    if not pages:
        return _failed(NvidiaFetchError("NVIDIA endpoint specifications could not be retrieved"))
    captured.extend(pages)
    captured.extend(cards)

    notices: list[CatalogNotice] = []
    if undocumented:
        notices.append(
            CatalogNotice(
                code=_NOTICE_SUBSET,
                message=(
                    f"{undocumented} documented NVIDIA model names have no public endpoint "
                    "specification with an API model id; no retirement date is recorded for them"
                ),
            )
        )
    if failures:
        notices.append(
            CatalogNotice(
                code=_NOTICE_PARTIAL,
                message=(
                    "One or more NVIDIA documents could not be read; "
                    "facts from those documents are omitted"
                ),
            )
        )
        notices.extend(failures)
    try:
        catalog = catalog_from_nvidia_sources(
            captured,
            generated_at=generated_at,
            verified_at=verified_at,
            overlay=overlay,
            notices=tuple(notices),
            unchecked_model_ids=frozenset(
                model_id
                for model_id in listed
                if model_id.split("/", 1)[1].lower() in without_evidence
            ),
        )
    except NvidiaAdapterError as exc:
        note_parse_failure(diagnostics, PROVIDER_ID, captured, exc)
        return _failed(exc)
    return NvidiaRefreshResult(
        ok=True, catalog=catalog, error=None, notices=tuple(notices), partial=bool(failures)
    )


def _capture_model_page(
    transport: HttpTransport, name: str, diagnostics: SourceArchive | None
) -> tuple[CapturedSource | None, list[CatalogNotice]]:
    """Try each slug spelling. Failures matter only when no spelling works."""
    failures: list[CatalogNotice] = []
    for descriptor in model_page_descriptors(name):
        page = _capture_optional(transport, descriptor, diagnostics, failures)
        if page is not None:
            return page, []
    return None, failures


def _capture_optional(
    transport: HttpTransport,
    descriptor: NvidiaSourceDescriptor,
    diagnostics: SourceArchive | None,
    failures: list[CatalogNotice],
) -> CapturedSource | None:
    """Capture and parse one best-effort document. A missing page is not a failure."""
    stage = "FETCH"
    try:
        source = capture_nvidia_source(transport, descriptor)
        note_captured(diagnostics, PROVIDER_ID, source)
        stage = "PARSE"
        parse_nvidia_sources((source,))
    except _DocumentUnpublished as exc:
        if descriptor.source_type in _MAY_BE_UNPUBLISHED:
            return None
        note_failure(diagnostics, PROVIDER_ID, descriptor.source_id, descriptor.url, exc)
    except (NvidiaFetchError, NvidiaParseError) as exc:
        note_failure(diagnostics, PROVIDER_ID, descriptor.source_id, descriptor.url, exc)
    else:
        return source
    outcome = "retrieved" if stage == "FETCH" else "parsed"
    failures.append(
        CatalogNotice(
            code=f"SOURCE_{stage}_FAILED:{descriptor.source_id}",
            message=f"NVIDIA documentation {descriptor.source_id} could not be {outcome}",
        )
    )
    return None


def _failed(exc: Exception) -> NvidiaRefreshResult:
    return NvidiaRefreshResult(ok=False, catalog=None, error=str(exc), notices=(), partial=False)
