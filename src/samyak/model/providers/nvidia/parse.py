"""Parse captured NVIDIA documents into provider observations.

Lifecycle comes only from an endpoint specification's retirement notice:

- notice with an end-of-support date: deprecated, and retired once the
  normalizer's ``verified_at`` reaches that date
- notice saying the model is discontinued: retired
- no notice: nothing is stated. Absence from the listing is not retirement,
  because many models are offered only as downloadable containers.

Display names come only from endpoint descriptions. A description does not
state an API id, so it is joined to the specification with the same slug, or
to a listed id with the same publisher and name.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Iterator, Sequence
from datetime import datetime
from typing import Any

from samyak.model.providers.nvidia.errors import NvidiaParseError
from samyak.model.providers.nvidia.observations import (
    NvidiaLifecycle,
    NvidiaModelObservation,
    NvidiaSourceRef,
)
from samyak.model.providers.nvidia.sources import (
    CapturedSource,
    NvidiaSourceType,
    model_page_descriptors,
)

_MODEL_ID = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._+-]+$")
# "| [openai / gpt-oss-120b](https://...) | ..." in a documentation index.
_INDEX_ROW = re.compile(r"^\|\s*\[([^\]/]+?)\s*/\s*([^\]/]+?)\s*\]\(", re.MULTILINE)
_SPEC_TITLE = re.compile(r"^NVIDIA NIM API for (\S+/\S+)$")
_DATE = r"(\d{2}/\d{2}/\d{4})"
_DEPRECATED_ON = re.compile(rf"\bdeprecated (?:on|as of) {_DATE}", re.IGNORECASE)
_ENDS_ON = re.compile(
    rf"(?:no longer be (?:supported|available) (?:after|from|on)|shut ?down on) {_DATE}",
    re.IGNORECASE,
)
_DISCONTINUED = re.compile(
    r"\b(?:discontinued|is no longer (?:available|supported))\b", re.IGNORECASE
)
_REPLACEMENT_LINK = re.compile(
    r"https://build\.nvidia\.com/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)(?=['\"\s>]|$)"
)
_TAG = re.compile(r"<[^>]+>")
_FIRST_HEADING = re.compile(r"^#+[ \t]+(.+)$", re.MULTILINE)


def parse_nvidia_sources(
    sources: Sequence[CapturedSource],
) -> tuple[NvidiaModelObservation, ...]:
    """Parse captured NVIDIA documents. Index pages contribute no facts.

    A description is validated on its own, but contributes a name only when
    the document that establishes its API id is in ``sources`` too.
    """
    observations: list[NvidiaModelObservation] = []
    cards: list[tuple[CapturedSource, str, str]] = []
    ids_by_slug: dict[str, str] = {}
    listed_ids: dict[tuple[str, str], str] = {}
    for source in sources:
        try:
            if source.source_type is NvidiaSourceType.LISTING:
                listed = _parse_listing(source)
                observations.extend(listed)
                for item in listed:
                    publisher, name = item.provider_model_id.lower().split("/", 1)
                    for descriptor in model_page_descriptors(name):
                        slug = descriptor.source_id.partition(":")[2]
                        listed_ids[publisher, slug] = item.provider_model_id
            elif source.source_type is NvidiaSourceType.MODEL_PAGE:
                documented = _parse_model_page(source)
                observations.extend(documented)
                for item in documented:
                    ids_by_slug[source.slug] = item.provider_model_id
            elif source.source_type is NvidiaSourceType.MODEL_CARD:
                cards.append((source, *_parse_model_card(source)))
            else:
                documented_model_names(source)
        except NvidiaParseError:
            raise
        except (TypeError, ValueError, KeyError, AttributeError) as exc:
            raise NvidiaParseError(
                f"NVIDIA documentation {source.source_id} could not be parsed"
            ) from exc
    for source, publisher, display_name in cards:
        model_id = ids_by_slug.get(source.slug) or listed_ids.get((publisher, source.slug))
        if model_id is not None:
            observations.append(
                NvidiaModelObservation(
                    provider_model_id=model_id,
                    source=_source_ref(source),
                    display_name=display_name,
                )
            )
    return tuple(observations)


def documented_model_names(source: CapturedSource) -> tuple[str, ...]:
    """Model names an index page lists, without the publisher.

    Titles are display text ("thinking machines / inkling"), so they locate an
    endpoint specification but are never used as API ids.
    """
    names = [match.group(2).replace("\\", "").strip() for match in _INDEX_ROW.finditer(source.body)]
    if not names:
        raise NvidiaParseError(f"NVIDIA documentation {source.source_id} did not list any models")
    return tuple(dict.fromkeys(names))


def _source_ref(source: CapturedSource) -> NvidiaSourceRef:
    return NvidiaSourceRef(
        source_id=source.source_id,
        source_kind=source.source_kind,
        source_url=source.source_url,
        content_hash=source.content_hash,
        retrieved_at=source.retrieved_at,
        source_type=source.source_type,
    )


def _parse_listing(source: CapturedSource) -> tuple[NvidiaModelObservation, ...]:
    payload = json.loads(source.body)
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise NvidiaParseError(f"NVIDIA documentation {source.source_id} did not list any models")
    ref = _source_ref(source)
    found: dict[str, NvidiaModelObservation] = {}
    for row in rows:
        model_id = row.get("id")
        if not isinstance(model_id, str) or not _MODEL_ID.fullmatch(model_id):
            continue
        found.setdefault(
            model_id,
            NvidiaModelObservation(
                provider_model_id=model_id,
                source=ref,
                listed=True,
                api_access=True,
                context_window_tokens=_positive_int(row.get("context_window")),
                tool_calling=_boolean(row.get("supports_tools")),
                structured_output=_boolean(row.get("supports_structured_output")),
            ),
        )
    if not found:
        raise NvidiaParseError(f"NVIDIA documentation {source.source_id} did not list any models")
    return tuple(found.values())


def _parse_model_page(source: CapturedSource) -> tuple[NvidiaModelObservation, ...]:
    """Return one observation, or none when no API model id is documented.

    Endpoints such as protein-structure services take no ``model`` parameter,
    so application code has no id to reference.
    """
    payload = json.loads(source.body)
    if not isinstance(payload, dict):
        raise NvidiaParseError(f"NVIDIA documentation {source.source_id} could not be parsed")
    model_id = _api_model_id(_embedded_json(payload.get("openAPISpec")))
    if model_id is None:
        return ()
    attributes = _embedded_json(payload.get("attributes"))
    specifications = attributes.get("specifications") or {}
    capability = attributes.get("modelCapability") or {}
    lifecycle, deprecated_at, retirement_at, replacements = _parse_notice(
        source, attributes.get("deprecationNotice")
    )
    return (
        NvidiaModelObservation(
            provider_model_id=model_id,
            source=_source_ref(source),
            lifecycle=lifecycle,
            deprecated_at=deprecated_at,
            retirement_at=retirement_at,
            replacements=replacements,
            context_window_tokens=_positive_int(specifications.get("contextLength")),
            input_modalities=_names(specifications.get("inputModalities")),
            output_modalities=_names(specifications.get("outputModalities")),
            tool_calling=_boolean(capability.get("functionCalling")),
            structured_output=_boolean(capability.get("structuredOutput")),
        ),
    )


def _parse_model_card(source: CapturedSource) -> tuple[str, str]:
    """Return the publisher and display name an endpoint description states."""
    artifact = json.loads(source.body)["artifact"]
    publisher = str(artifact.get("publisher") or "").strip().lower()
    name = " ".join(str(artifact.get("displayName") or "").split())
    if not name:
        raise NvidiaParseError(f"NVIDIA documentation {source.source_id} has no display name")
    return publisher, _published_spelling(name, str(artifact.get("description") or ""))


def _published_spelling(name: str, description: str) -> str:
    """Prefer the description title when it is the same name, properly cased.

    Many display names are the lowercase slug ("kimi-k3") while the title
    reads "Kimi-K3". Any difference beyond case, spacing, and punctuation
    means the title names something else, such as a family or a weights file.
    """
    heading = _FIRST_HEADING.search(description)
    if heading is None or name != name.lower():
        return name
    title = " ".join(_TAG.sub(" ", heading.group(1)).replace("*", "").split())
    title = title.removesuffix(" Overview")
    return title if _letters_and_digits(title) == _letters_and_digits(name) else name


def _letters_and_digits(value: str) -> str:
    return "".join(character for character in value.lower() if character.isalnum())


def _embedded_json(value: object) -> dict[str, Any]:
    """Decode a JSON object NVIDIA embeds as a string. Missing means empty."""
    if value is None or value == "":
        return {}
    decoded = json.loads(value) if isinstance(value, str) else value
    if not isinstance(decoded, dict):
        raise ValueError("embedded document is not an object")
    return decoded


def _api_model_id(spec: dict[str, Any]) -> str | None:
    """The single ``publisher/name`` the specification gives for ``model``."""
    stated = tuple(dict.fromkeys(_stated_model_ids(spec)))
    title = _SPEC_TITLE.fullmatch(str((spec.get("info") or {}).get("title") or "").strip())
    titled = title.group(1) if title and _MODEL_ID.fullmatch(title.group(1)) else None
    if len(stated) == 1:
        return stated[0]
    if titled is not None and (not stated or titled in stated):
        return titled
    return None


def _stated_model_ids(node: object) -> Iterator[str]:
    if isinstance(node, list):
        for item in node:
            yield from _stated_model_ids(item)
    elif isinstance(node, dict):
        for key, value in node.items():
            if key == "model":
                candidates: list[object] = [value]
                if isinstance(value, dict):
                    candidates = [value.get(name) for name in ("default", "const", "example")]
                    enum = value.get("enum")
                    candidates.extend(enum if isinstance(enum, list) else ())
                for item in candidates:
                    if isinstance(item, str) and _MODEL_ID.fullmatch(item):
                        yield item
            yield from _stated_model_ids(value)


def _parse_notice(
    source: CapturedSource, notice: object
) -> tuple[NvidiaLifecycle | None, str | None, str | None, tuple[str, ...] | None]:
    if notice is None or not str(notice).strip():
        return None, None, None, None
    markup = html.unescape(str(notice))
    text = " ".join(_TAG.sub(" ", markup).split())
    deprecated = _DEPRECATED_ON.search(text)
    ends = _ENDS_ON.search(text)
    # Link paths use the endpoint slug. The adapter keeps only known ids.
    replacements = tuple(
        dict.fromkeys(item.replace("_", ".") for item in _REPLACEMENT_LINK.findall(markup))
    )
    if deprecated is None and ends is None:
        if _DISCONTINUED.search(text) is None:
            # A new wording must be noticed, not read as "no retirement".
            raise NvidiaParseError(
                f"NVIDIA documentation {source.source_id} has an unrecognized retirement notice"
            )
        return NvidiaLifecycle.RETIRED, None, None, replacements or None
    return (
        NvidiaLifecycle.DEPRECATED,
        _iso_date(deprecated.group(1)) if deprecated else None,
        _iso_date(ends.group(1)) if ends else None,
        replacements or None,
    )


def _iso_date(value: str) -> str:
    return datetime.strptime(value, "%m/%d/%Y").date().isoformat()


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _boolean(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _names(value: object) -> tuple[str, ...] | None:
    if not isinstance(value, list):
        return None
    return tuple(str(item).strip().lower() for item in value) or None
