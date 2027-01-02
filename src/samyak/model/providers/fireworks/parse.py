"""Parse captured Fireworks Markdown into provider observations.

Fireworks AI serving source only. Origin/creator identities are not created.
Display names are never used as API model IDs. Customer deployment paths,
library URLs, and Hugging Face origin IDs are ignored except where embeddings
docs publish an HF-style serving ID. The List Models API is not a source.

Inference guides contribute documented example serving IDs. They are not a
complete Serverless or Model Library inventory. Pricing fields such as
``$x.xx/M Input`` are not token limits and are not parsed.

Lifecycle:
- "no longer enabled" / "Retired" with an ID → retired
- "deprecated from serverless" without shutdown → deprecated from that
  documented serving surface, not retired from Fireworks
- announced decommission/effective dates may be retirement_at
- "at least 2 weeks notice" is not a retirement date
- "legacy" BERT/sentence-transformers is a category, not LEGACY
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date
from urllib.parse import urlparse

from samyak.model.identity import IdentityKind
from samyak.model.markdown import (
    code_spans,
    has_unread_table,
    normalize_heading,
    pipe_tables,
    split_sections,
    unwrap_blockquote_pipe_row,
)
from samyak.model.providers.fireworks.errors import FireworksParseError
from samyak.model.providers.fireworks.observations import (
    FireworksLifecycle,
    FireworksLifecycleScope,
    FireworksModelObservation,
    FireworksSourceRef,
)
from samyak.model.providers.fireworks.sources import CapturedSource, FireworksSourceType

_RESOURCE_ID = re.compile(r"^accounts/fireworks/(?:models|routers)/[a-z0-9][a-z0-9._-]*$")
_SHORT_FIREWORKS_ID = re.compile(r"^fireworks/[a-z0-9][a-z0-9._-]*$")
_HF_STYLE_ID = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_PLACEHOLDER = re.compile(r"[<>]|ACCOUNT_ID|DEPLOYMENT_ID|YOUR_")
_MODEL_KWARG = re.compile(
    r"""(?:\bmodel\s*=\s*|["']model["']\s*:\s*)["']([^"']+)["']""",
)
_MINTLIFY_TAB = re.compile(r"^>[ \t]*\[tab\](?:\s|$)")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_CHANGELOG_CANONICAL_ID = re.compile(
    r"(?<![A-Za-z0-9._/-])"
    r"(accounts/fireworks/(?:models|routers)/[a-z0-9][a-z0-9._-]*|"
    r"fireworks/[a-z0-9][a-z0-9._-]*)"
    r"(?![A-Za-z0-9._/-])"
)
_CHANGELOG_BULLET = re.compile(r"(?m)^\s*[-*+]\s+")
_ENGLISH_DATE = re.compile(
    r"(?P<month>January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+(?P<day>\d{1,2}),?\s+(?P<year>\d{4})",
    re.IGNORECASE,
)
_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}
_TOKEN = re.compile(r"(?P<num>[\d.]+)\s*(?P<unit>[kKmM])?\b")
_ALIAS_FOR = re.compile(
    r"`([^`]+)`\s+is an alias for\s+`([^`]+)`",
    re.IGNORECASE,
)


def parse_fireworks_sources(
    sources: Sequence[CapturedSource],
) -> tuple[FireworksModelObservation, ...]:
    """Parse captured official Fireworks Markdown. Does not fetch the network."""
    if not sources:
        raise FireworksParseError("Fireworks documentation sources are missing")
    observations: list[FireworksModelObservation] = []
    for source in sources:
        try:
            observations.extend(_parse_source(source))
        except FireworksParseError:
            raise
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            raise FireworksParseError(
                f"Fireworks documentation {source.source_id} could not be parsed"
            ) from exc
    if not observations:
        raise FireworksParseError("Fireworks documentation did not list any serving model ids")
    return tuple(observations)


def parse_fireworks_source(
    source: CapturedSource,
) -> tuple[FireworksModelObservation, ...]:
    """Parse one captured document without requiring it to name a model.

    A changelog can be structurally valid while having no lifecycle event the
    supported identity rules can associate with a serving model. Production
    validates the aggregate source set; archive diagnostics preserve
    source-level attribution and therefore use this entry point.
    """
    try:
        return _parse_source(source)
    except FireworksParseError:
        raise
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        raise FireworksParseError(
            f"Fireworks documentation {source.source_id} could not be parsed"
        ) from exc


def _parse_source(source: CapturedSource) -> tuple[FireworksModelObservation, ...]:
    if source.media_type != "text/markdown":
        raise FireworksParseError(
            f"Fireworks documentation {source.source_id} must be Markdown, not {source.media_type}"
        )
    if source.source_type is FireworksSourceType.EMBEDDINGS:
        return _parse_embeddings(source)
    if source.source_type is FireworksSourceType.SERVING_PATHS:
        return _parse_serving_paths(source)
    if source.source_type is FireworksSourceType.CHANGELOG:
        return _parse_changelog(source)
    if source.source_type is FireworksSourceType.TEXT_MODELS:
        return _parse_inference_guide(source, input_modalities=("text",), api_access=True)
    if source.source_type is FireworksSourceType.VISION_MODELS:
        return _parse_inference_guide(source, input_modalities=("text", "image"), api_access=True)
    if source.source_type is FireworksSourceType.TOOL_CALLING:
        return _parse_inference_guide(source, tool_calling=True, api_access=True)
    return _parse_model_page(source)


def _source_ref(source: CapturedSource) -> FireworksSourceRef:
    return FireworksSourceRef(
        source_id=source.source_id,
        source_kind=source.source_kind,
        source_url=source.source_url,
        content_hash=source.content_hash,
        retrieved_at=source.retrieved_at,
        source_type=source.source_type,
    )


def _parse_embeddings(source: CapturedSource) -> tuple[FireworksModelObservation, ...]:
    if "embedding" not in source.body.lower() and "rerank" not in source.body.lower():
        raise FireworksParseError("Fireworks embeddings page is missing embeddings documentation")
    ref = _source_ref(source)
    observations: list[FireworksModelObservation] = []
    # Mintlify ``[tab]`` blocks quote every line, including pipe tables. The
    # 30 October embeddings page left a legacy model table inside an accordion
    # blockquote; that table stays quoted so it is not newly ingested.
    tabulated = _promote_mintlify_tab_pipe_tables(source.body)
    for section in split_sections(tabulated):
        hint = _embeddings_serverless_hint(f"{section.title}\n{section.body}")
        for table in pipe_tables(section.body):
            observations.extend(
                _embeddings_table_observations(table, source=ref, serverless_hint=hint)
            )
    observations.extend(_retired_embedder_observations(source.body, source=ref))
    for model_id in _embedding_example_ids(source.body):
        observations.append(
            FireworksModelObservation(
                provider_model_id=model_id,
                source=ref,
                documented_serverless=True,
                input_modalities=("text",),
                api_access=True,
            )
        )
    if not observations:
        raise FireworksParseError("Fireworks embeddings page did not list any serving model ids")
    return tuple(observations)


def _embeddings_table_observations(
    table: tuple[dict[str, str], ...],
    *,
    source: FireworksSourceRef,
    serverless_hint: bool | None = None,
) -> tuple[FireworksModelObservation, ...]:
    if not table:
        return ()
    columns = {_header_key(key): key for key in table[0]}
    id_key = columns.get("model id") or columns.get("model")
    if id_key is None:
        return ()
    name_key = columns.get("model") if columns.get("model") != id_key else None
    availability_key = columns.get("availability")
    context_key = columns.get("context")
    allow_hf = "model id" in columns
    observations: list[FireworksModelObservation] = []
    for row in table:
        model_ids = _model_ids_from_cell(row.get(id_key, ""), allow_hf=allow_hf)
        if not model_ids:
            continue
        display = _visible_text(row.get(name_key, "")) if name_key else ""
        serverless = False
        if availability_key is not None:
            availability = _visible_text(row.get(availability_key, "")).lower()
            serverless = "serverless" in availability
        elif serverless_hint is True:
            serverless = True
        context = _parse_tokens(row.get(context_key, "")) if context_key else None
        for model_id in model_ids:
            observations.append(
                FireworksModelObservation(
                    provider_model_id=model_id,
                    source=source,
                    display_name=display or None,
                    documented_serverless=serverless,
                    context_window_tokens=context,
                    input_modalities=("text",),
                    api_access=True if serverless else None,
                )
            )
    return tuple(observations)


def _promote_mintlify_tab_pipe_tables(text: str) -> str:
    """Unwrap pipe rows that sit inside a Mintlify ``[tab]`` blockquote.

    A tab is the contiguous run of ``>`` lines that begins with ``[tab]``.
    Only a line whose content is a pipe row is rewritten. Accordion
    blockquotes and quoted prose are left as they appear in the source.
    """
    lines = text.split("\n")
    promoted: list[str] = []
    index = 0
    while index < len(lines):
        if _MINTLIFY_TAB.match(lines[index]) is None:
            promoted.append(lines[index])
            index += 1
            continue
        while index < len(lines) and lines[index].startswith(">"):
            promoted.append(unwrap_blockquote_pipe_row(lines[index]))
            index += 1
    return "\n".join(promoted)


def _embeddings_serverless_hint(text: str) -> bool | None:
    lowered = text.lower()
    if "not available on serverless" in lowered:
        return False
    if (
        "serverless only" in lowered
        or "still work on serverless" in lowered
        or "still serve on serverless" in lowered
    ):
        return True
    return None


def _retired_embedder_observations(
    body: str, *, source: FireworksSourceRef
) -> tuple[FireworksModelObservation, ...]:
    observations: list[FireworksModelObservation] = []
    for match in re.finditer(r"(?is)retired\.(.{0,800})", body):
        chunk = match.group(0)
        if "no longer enabled" not in chunk.lower():
            continue
        ids = _model_ids_from_cell(chunk, allow_hf=True)
        replacement_chunk = ""
        use_split = re.split(r"(?i)\buse\s+", chunk, maxsplit=1)
        prefix = use_split[0]
        if len(use_split) == 2:
            replacement_chunk = use_split[1]
        replacements = tuple(_model_ids_from_cell(replacement_chunk, allow_hf=True))
        retired_ids = tuple(
            item for item in _model_ids_from_cell(prefix, allow_hf=True) if item not in replacements
        )
        if not retired_ids:
            retired_ids = tuple(item for item in ids if item not in replacements)
        for model_id in retired_ids:
            observations.append(
                FireworksModelObservation(
                    provider_model_id=model_id,
                    source=source,
                    lifecycle=FireworksLifecycle.RETIRED,
                    replacements=replacements or None,
                    api_access=False,
                )
            )
    return tuple(observations)


def _parse_serving_paths(source: CapturedSource) -> tuple[FireworksModelObservation, ...]:
    lowered = source.body.lower()
    if "serving path" not in lowered and "fast" not in lowered:
        raise FireworksParseError(
            "Fireworks serving paths page is missing serving-path documentation"
        )
    ref = _source_ref(source)
    observations: list[FireworksModelObservation] = []
    for table in pipe_tables(source.body):
        if not table:
            continue
        columns = {_header_key(key): key for key in table[0]}
        id_key = columns.get("model id")
        name_key = columns.get("model")
        if id_key is None:
            continue
        for row in table:
            model_ids = _model_ids_from_cell(row.get(id_key, ""), allow_hf=False)
            display = _visible_text(row.get(name_key, "")) if name_key else ""
            for model_id in model_ids:
                observations.append(
                    FireworksModelObservation(
                        provider_model_id=model_id,
                        source=ref,
                        display_name=display or None,
                        documented_serverless=True,
                        api_access=True,
                    )
                )
    for model_id in _inference_example_ids(source.body):
        observations.append(
            FireworksModelObservation(
                provider_model_id=model_id,
                source=ref,
                documented_serverless=True,
                api_access=True,
            )
        )
    unique = _dedupe_keep_first(observations)
    if not unique:
        raise FireworksParseError("Fireworks serving paths page did not list any serving model ids")
    return unique


def _parse_changelog(source: CapturedSource) -> tuple[FireworksModelObservation, ...]:
    if "changelog" not in source.body.lower() and "deprecat" not in source.body.lower():
        raise FireworksParseError("Fireworks changelog is missing deprecation documentation")
    ref = _source_ref(source)
    observations: list[FireworksModelObservation] = []
    for event, listing in _changelog_event_blocks(source.body):
        observations.extend(_changelog_event_observations(event, source=ref, listing=listing))
    _require_readable_changelog_tables(
        source.body, {item.provider_model_id for item in observations}
    )
    return _dedupe_changelog_events(observations)


def _require_readable_changelog_tables(markdown: str, known: set[str]) -> None:
    """Fail when a deprecation notice has a table and no model was read from the notice."""
    parents: list[tuple[int, bool, str]] = []
    for section in split_sections(markdown):
        while parents and parents[-1][0] >= section.level:
            parents.pop()
        announces = (
            "deprecat" in normalize_heading(section.title)
            or _changelog_lifecycle(section.body)[0] is not None
        )
        inherited = bool(parents) and parents[-1][1] and _changelog_child_is_relevant(section.title)
        title = parents[-1][2] if inherited and parents else section.title
        parents.append((section.level, announces or inherited, title))
        if not (announces or inherited):
            continue
        if not pipe_tables(section.body) and not has_unread_table(section.body):
            continue
        if not known.intersection(_changelog_model_ids(section.body)):
            raise FireworksParseError(
                f'Fireworks changelog section "{title}" has a table '
                "but no model could be read from it"
            )


def _changelog_event_blocks(markdown: str) -> tuple[tuple[str, str], ...]:
    """Group a lifecycle heading with its lower-level Markdown sections."""
    sections = split_sections(markdown)
    events: list[tuple[str, str]] = []
    listing = "schedule"
    for index, section in enumerate(sections):
        heading = normalize_heading(section.title)
        if heading.startswith("current"):
            listing = "current"
        elif heading.startswith("upcoming"):
            listing = "upcoming"
        elif heading.startswith("past"):
            listing = "past"
        blocks = tuple(part for part in re.split(r"\n\s*\n", section.body) if part)
        children = []
        for child in sections[index + 1 :]:
            if child.level <= section.level:
                break
            if _changelog_child_is_relevant(child.title):
                children.append(f"{'#' * child.level} {child.title}\n{child.body}".strip())
        for block_index, block in enumerate(blocks):
            if _changelog_lifecycle(block)[0] is None:
                continue
            # A heading can contain several independent notices.  Keep their
            # lifecycle language scoped to its own paragraph, then attach only
            # the nested sections that explicitly belong to this event.
            parts = [f"{'#' * section.level} {section.title}\n{block}".strip()]
            if block_index + 1 < len(blocks) and _changelog_adjacent_replacements(
                blocks[block_index + 1], lifecycle_text=block
            ):
                parts.append(blocks[block_index + 1])
            parts.extend(children)
            events.append(("\n\n".join(part for part in parts if part), listing))
    return tuple(events)


def _changelog_child_is_relevant(title: str) -> bool:
    heading = _changelog_heading(title)
    return heading.startswith(
        (
            "affected",
            "recommended migration",
            "action required",
            "required action",
            "deprecation",
            "removal",
            "decommission",
        )
    )


def _changelog_heading(title: str) -> str:
    """Normalize a changelog heading without treating Markdown markup as text."""
    text = title.strip()
    while True:
        for marker in ("**", "__", "*", "_"):
            if text.startswith(marker) and text.endswith(marker) and len(text) > 2 * len(marker):
                text = text[len(marker) : -len(marker)].strip()
                break
        else:
            return normalize_heading(text)


def _changelog_event_observations(
    body: str, *, source: FireworksSourceRef, listing: str
) -> tuple[FireworksModelObservation, ...]:
    lifecycle, retirement = _changelog_lifecycle(body)
    if lifecycle is None:
        return ()
    lifecycle_scope = _changelog_lifecycle_scope(body)
    target_replacements = _changelog_target_replacements(body)
    observations = [
        FireworksModelObservation(
            provider_model_id=model_id,
            source=source,
            lifecycle=lifecycle,
            lifecycle_scope=lifecycle_scope,
            deprecation_listing=listing,
            retirement_at=retirement,
            replacements=replacements or None,
        )
        for model_id, replacements in target_replacements
    ]
    return tuple(observations)


def _changelog_lifecycle_scope(body: str) -> FireworksLifecycleScope:
    """Classify only the event heading and lifecycle paragraph's applicability."""
    context = body.split("\n\n", 1)[0].lower()
    if re.search(
        r"\b(serverless|dedicated(?:\s+(?:deployment|shape))?|endpoint(?:s)?|router(?:s)?)\b",
        context,
    ):
        return FireworksLifecycleScope.DEPLOYMENT_SCOPED
    if re.search(
        r"\b(?:fireworks platform|all deployments|every deployment|globally)\b",
        context,
    ):
        return FireworksLifecycleScope.GLOBAL
    return FireworksLifecycleScope.AMBIGUOUS


def _changelog_lifecycle(body: str) -> tuple[FireworksLifecycle | None, str | None]:
    lowered = body.lower()
    if (
        "no longer enabled" in lowered
        or re.search(r"\b(?:is|are) no longer available\b", lowered)
        or re.search(r"\b(?:is|are) (?:removed|retired)\b", lowered)
    ):
        return FireworksLifecycle.RETIRED, _first_english_date(body)
    if (
        "no longer be available" in lowered
        or "scheduled for removal" in lowered
        or re.search(r"\bwill be (?:removed|retired)\b", lowered)
        or "decommissioned" in lowered
        or "deprecated from serverless" in lowered
        or re.search(r"\bis deprecated\b", lowered)
    ):
        return FireworksLifecycle.DEPRECATED, _first_english_date(body)
    return None, None


def _changelog_target_replacements(body: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return lifecycle targets with bullet-local replacement identities.

    A changelog's prose heading is context, never an identity source.  Targets
    must instead come from a canonical serving ID or a supported Model Library
    URL in the lifecycle paragraph, an affected-model bullet, or a migration
    bullet whose direction is explicit.
    """
    targets: dict[str, list[str]] = {}
    for heading, bullet in _changelog_bullets(body):
        parsed = _changelog_bullet_targets(bullet, heading=heading)
        for model_id, replacements in parsed:
            bucket = targets.setdefault(model_id, [])
            bucket.extend(item for item in replacements if item != model_id)

    pending_targets: tuple[str, ...] = ()
    pending_lifecycle_text: str | None = None
    for unit in re.split(r"\n\s*\n", body):
        if _CHANGELOG_BULLET.match(unit):
            pending_targets = ()
            pending_lifecycle_text = None
            continue
        if _changelog_lifecycle(unit)[0] is not None:
            parsed = _changelog_bullet_targets(unit, heading=None)
            pending_targets = tuple(model_id for model_id, _replacements in parsed)
            pending_lifecycle_text = unit
            for model_id, replacements in parsed:
                bucket = targets.setdefault(model_id, [])
                bucket.extend(item for item in replacements if item != model_id)
            continue
        if len(pending_targets) == 1:
            replacements = _changelog_adjacent_replacements(
                unit, lifecycle_text=pending_lifecycle_text
            )
            if replacements:
                bucket = targets.setdefault(pending_targets[0], [])
                bucket.extend(item for item in replacements if item != pending_targets[0])
        # Guidance is adjacent only: any paragraph that was not the immediate
        # lifecycle statement or its guidance ends the association.
        pending_targets = ()
        pending_lifecycle_text = None

    return tuple(
        (model_id, tuple(dict.fromkeys(replacements))) for model_id, replacements in targets.items()
    )


def _changelog_adjacent_replacements(
    text: str, *, lifecycle_text: str | None = None
) -> tuple[str, ...]:
    """Read explicit replacement IDs from one adjacent migration paragraph."""
    if text.lstrip().startswith("#"):
        return ()
    migration = re.search(r"(?i)\bmigrate to\b", text)
    workload_migration = _changelog_workload_migration(text, lifecycle_text=lifecycle_text)
    use = re.search(r"(?i)\buse\b", text)
    marker = migration or workload_migration or use
    if marker is None:
        return ()
    if (
        migration is None
        and workload_migration is None
        and re.search(r"(?i)\b(?:migration|replacement)\b", text) is None
    ):
        return ()
    return tuple(
        dict.fromkeys(
            model_id
            for start, model_id in _changelog_identity_mentions(text)
            if start >= marker.end()
        )
    )


def _changelog_workload_migration(text: str, *, lifecycle_text: str | None) -> re.Match[str] | None:
    """Match explicit scoped migration guidance only within the lifecycle scope."""
    if lifecycle_text is None:
        return None
    match = re.search(r"(?i)\bmigrate\s+([^\n.]{1,120}?)\s+to\b", text)
    if match is None:
        return None
    workload_scope = _changelog_scope_terms(match.group(1))
    lifecycle_scope = _changelog_scope_terms(lifecycle_text)
    if not workload_scope or not lifecycle_scope or not workload_scope & lifecycle_scope:
        return None
    return match


def _changelog_scope_terms(text: str) -> frozenset[str]:
    """Return only explicit deployment/workload terms, never model identities."""
    terms = re.findall(
        r"(?i)\b(serverless|training|inference|dedicated|managed|deployment(?:s)?|endpoint(?:s)?)\b",
        text,
    )
    normalized = {"deployments": "deployment", "endpoints": "endpoint"}
    return frozenset(normalized.get(term.lower(), term.lower()) for term in terms)


def _changelog_bullets(body: str) -> tuple[tuple[str | None, str], ...]:
    matches = list(_CHANGELOG_BULLET.finditer(body))
    bullets: list[tuple[str | None, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        prefix = body[: match.start()]
        headings = re.findall(r"(?m)^#+\s+(.+)$", prefix)
        bullets.append((headings[-1] if headings else None, body[match.end() : end].strip()))
    return tuple(bullets)


def _changelog_bullet_targets(
    text: str, *, heading: str | None
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    lowered = text.lower()
    if "not affected" in lowered or "remain available" in lowered:
        return ()
    mentions = _changelog_identity_mentions(text)
    if not mentions:
        return ()

    migration = re.search(r"(?i)\bmigrate from\b.+?\bto\b", text, flags=re.DOTALL)
    migrate_to = re.search(r"(?i)\bmigrate to\b", text)
    use = re.search(r"(?i)\buse\b", text)
    split_at: int | None = None
    if migration is not None:
        split_at = migration.end() - len("to")
    elif migrate_to is not None:
        split_at = migrate_to.start()
    elif use is not None and _changelog_lifecycle(text)[0] is not None:
        split_at = use.start()

    if split_at is not None:
        affected = tuple(model_id for start, model_id in mentions if start < split_at)
        replacements = tuple(model_id for start, model_id in mentions if start >= split_at)
        if not affected or not replacements:
            return ()
        return tuple(
            (model_id, tuple(item for item in replacements if item != model_id))
            for model_id in dict.fromkeys(affected)
            if any(item != model_id for item in replacements)
        )

    normalized_heading = _changelog_heading(heading or "")
    if normalized_heading.startswith("affected"):
        return tuple((model_id, ()) for _start, model_id in mentions)
    if _changelog_lifecycle(text)[0] is not None and len(mentions) == 1:
        return ((mentions[0][1], ()),)
    return ()


def _changelog_model_ids(body: str) -> tuple[str, ...]:
    """Return explicit IDs and strict Fireworks Model Library link targets.

    Only the documented ``/models/fireworks/<slug>`` namespace maps directly
    to the existing canonical ``accounts/fireworks/models/<slug>`` identity.
    Display names and all other links remain non-identities.
    """
    return tuple(dict.fromkeys(model_id for _start, model_id in _changelog_identity_mentions(body)))


def _changelog_identity_mentions(body: str) -> tuple[tuple[int, str], ...]:
    """Return ordered changelog identity mentions with strict provenance."""
    found: list[tuple[int, str]] = []
    for match in _CHANGELOG_CANONICAL_ID.finditer(body):
        candidate = match.group(1)
        if _require_model_id(candidate, allow_hf=False) is not None:
            found.append((match.start(1), candidate))
    for match in _LINK.finditer(body):
        destination = match.group(2)
        parsed = urlparse(destination.strip())
        if (
            parsed.scheme != "https"
            or parsed.netloc.lower() != "app.fireworks.ai"
            or parsed.query
            or parsed.fragment
        ):
            continue
        parts = parsed.path.split("/")
        if len(parts) != 4 or parts[:3] != ["", "models", "fireworks"]:
            continue
        candidate = f"accounts/fireworks/models/{parts[3]}"
        if _RESOURCE_ID.fullmatch(candidate):
            found.append((match.start(2), candidate))
    return tuple(sorted(dict.fromkeys(found), key=lambda item: item[0]))


def _parse_inference_guide(
    source: CapturedSource,
    *,
    input_modalities: tuple[str, ...] | None = None,
    tool_calling: bool | None = None,
    api_access: bool | None = None,
) -> tuple[FireworksModelObservation, ...]:
    """Record documented example serving IDs. Not an inventory table."""
    ref = _source_ref(source)
    return tuple(
        FireworksModelObservation(
            provider_model_id=model_id,
            source=ref,
            documented_serverless=True,
            input_modalities=input_modalities,
            tool_calling=tool_calling,
            api_access=api_access,
        )
        for model_id in _inference_example_ids(source.body)
    )


def _parse_model_page(source: CapturedSource) -> tuple[FireworksModelObservation, ...]:
    ref = _source_ref(source)
    ids = _inference_example_ids(source.body)
    if not ids:
        raise FireworksParseError("Fireworks model page is missing a serving model id")
    extras: list[FireworksModelObservation] = []
    for model_id in ids:
        alias_target, alias_ids = _alias_targets(source.body, model_id)
        kind = IdentityKind.ALIAS if alias_target is not None else IdentityKind.CANONICAL
        extras.append(
            FireworksModelObservation(
                provider_model_id=model_id,
                source=ref,
                identity_kind=kind,
                documented_serverless=True,
                api_access=True,
                aliases=alias_ids or None,
                resolves_to=alias_target,
            )
        )
        for alias_id in alias_ids:
            extras.append(
                FireworksModelObservation(
                    provider_model_id=alias_id,
                    source=ref,
                    identity_kind=IdentityKind.ALIAS,
                    resolves_to=model_id,
                )
            )
    return tuple(extras)


def _inference_example_ids(body: str) -> tuple[str, ...]:
    ids: list[str] = []
    for match in _MODEL_KWARG.finditer(body):
        model_id = _require_model_id(match.group(1), allow_hf=False)
        if model_id is not None:
            ids.append(model_id)
    for token in code_spans(body):
        model_id = _require_model_id(token, allow_hf=False)
        if model_id is not None:
            ids.append(model_id)
    return tuple(dict.fromkeys(ids))


def _embedding_example_ids(body: str) -> tuple[str, ...]:
    """API ``model`` values from embeddings examples, including Hugging Face ids."""
    ids: list[str] = []
    for match in _MODEL_KWARG.finditer(body):
        model_id = _require_model_id(match.group(1), allow_hf=True)
        if model_id is not None:
            ids.append(model_id)
    return tuple(dict.fromkeys(ids))


def _alias_targets(text: str, page_model_id: str) -> tuple[str | None, tuple[str, ...]]:
    aliases: list[str] = []
    resolves_to: str | None = None
    for match in _ALIAS_FOR.finditer(text):
        alias_id = _require_model_id(match.group(1), allow_hf=False)
        target_id = _require_model_id(match.group(2), allow_hf=False)
        if alias_id is None or target_id is None:
            continue
        if alias_id == page_model_id:
            resolves_to = target_id
        elif target_id == page_model_id:
            aliases.append(alias_id)
    return resolves_to, tuple(dict.fromkeys(aliases))


def _model_ids_from_cell(raw: str, *, allow_hf: bool) -> tuple[str, ...]:
    ids: list[str] = []
    for token in code_spans(raw):
        model_id = _require_model_id(token, allow_hf=allow_hf)
        if model_id is not None:
            ids.append(model_id)
    if not ids:
        for token in re.split(r"[\s,]+", _visible_text(raw)):
            model_id = _require_model_id(token.strip("`"), allow_hf=allow_hf)
            if model_id is not None:
                ids.append(model_id)
    return tuple(dict.fromkeys(ids))


def _require_model_id(value: str, *, allow_hf: bool) -> str | None:
    token = value.strip().strip("*").strip()
    if not token or _PLACEHOLDER.search(token):
        return None
    if token.startswith("accounts/") and "/deployments/" in token:
        return None
    if not token.startswith("accounts/fireworks/") and token.startswith("accounts/"):
        return None
    if _RESOURCE_ID.fullmatch(token) or _SHORT_FIREWORKS_ID.fullmatch(token):
        return token
    if allow_hf and _HF_STYLE_ID.fullmatch(token) and not token.startswith("http"):
        if token.startswith("fireworks/"):
            return token
        return token
    return None


def _parse_tokens(raw: str) -> int | None:
    """Parse a documented token count. Never used for pricing fields."""
    text = _visible_text(raw)
    if not text:
        return None
    match = _TOKEN.search(text)
    if match is None:
        return None
    try:
        value = float(match.group("num"))
    except ValueError:
        return None
    unit = (match.group("unit") or "").lower()
    if unit == "k":
        value *= 1_000
    elif unit == "m":
        value *= 1_000_000
    tokens = int(value)
    return tokens if tokens > 0 else None


def _first_english_date(text: str) -> str | None:
    match = _ENGLISH_DATE.search(text)
    if match is None:
        return None
    month = _MONTHS.get(match.group("month").lower())
    if month is None:
        return None
    try:
        return date(int(match.group("year")), month, int(match.group("day"))).isoformat()
    except ValueError:
        return None


def _dedupe_keep_first(
    observations: Sequence[FireworksModelObservation],
) -> tuple[FireworksModelObservation, ...]:
    seen: set[tuple[str, str]] = set()
    unique: list[FireworksModelObservation] = []
    for item in observations:
        key = (item.provider_model_id, item.source.source_id)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return tuple(unique)


def _dedupe_changelog_events(
    observations: Sequence[FireworksModelObservation],
) -> tuple[FireworksModelObservation, ...]:
    """Keep distinct changelog events for later global-evidence selection."""
    seen: set[tuple[object, ...]] = set()
    unique: list[FireworksModelObservation] = []
    for item in observations:
        key = (
            item.provider_model_id,
            item.source.source_id,
            item.deprecation_listing,
            item.lifecycle_scope,
            item.lifecycle,
            item.deprecated_at,
            item.retirement_at,
            item.replacements,
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return tuple(unique)


def _visible_text(raw: str) -> str:
    text = _LINK.sub(r"\1", raw or "")
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    return " ".join(text.split())


def _header_key(raw: str) -> str:
    return normalize_heading(_visible_text(raw))
