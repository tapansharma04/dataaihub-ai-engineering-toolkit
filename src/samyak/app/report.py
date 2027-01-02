"""Text and JSON presentation for Application Readiness reports.

Renders an ``AppReport`` only. Does not re-run analysis and does not expose
the internal observation IR.
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from collections.abc import Callable

from samyak.app.catalog_view import CATALOG_PROVIDERS
from samyak.app.models import (
    FINDING_MODEL_PROVIDER_AMBIGUOUS,
    FINDING_MODEL_REFERENCE_REROUTED,
    FINDING_MODEL_REFERENCE_RETIRED,
    FINDING_MODEL_REFERENCE_UNKNOWN,
    NOTICE_CATALOG_OUTDATED,
    AppFinding,
    AppInventory,
    ApplicationIdentityState,
    AppNotice,
    AppReport,
    CatalogContext,
    CatalogEvidence,
    Confidence,
    InventoryOperation,
    MatchKind,
    ModelDependency,
    PathContext,
    SourceLocation,
    UnboundReason,
    UnresolvedOperation,
    describe_days,
    public_identity_value,
)

REPORT_FORMATS = ("text", "json")

_MAX_LOCATIONS = 5
_MAX_LISTED_MODELS = 8
_MAX_INVENTORY_MODELS = 20
_MAX_NOTICES_SHOWN = 5
_MAX_NOTICE_CHARS = 600


def render_app_report(report: AppReport, fmt: str) -> str:
    """Render ``report`` as ``text`` or ``json``."""
    if fmt == "json":
        return encodable(render_json_report(report))
    if fmt == "text":
        return encodable(render_text_report(report))
    raise ValueError(f"Unsupported report format: {fmt}")


def encodable(text: str) -> str:
    """Escape lone surrogates, which scanned source can contain but UTF-8 cannot.

    The ``\\udXXX`` form is also a valid JSON escape.
    """
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def render_json_report(report: AppReport) -> str:
    """Serialize the public AppReport envelope. Observations are not included."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=False, ensure_ascii=False) + "\n"


def render_text_report(report: AppReport) -> str:
    """Render an evidence-first terminal report. Not a readiness score."""
    summary = report.summary
    lines: list[str] = [
        "Samyak Application Analysis",
        "===========================",
        "",
        f"Product:                  {report.product}",
        f"Capability:               {report.capability}",
        f"Version:                  {report.version}",
        "",
        "Project",
        "-------",
        f"Root:                     {summary.project_root}",
        f"Analyzed files:           {summary.analyzed_files}",
        f"Skipped oversized:        {summary.skipped_oversized}",
        f"Skipped binary:           {summary.skipped_binary}",
        f"Parse failures:           {summary.parse_failures}",
        f"Truncated:                {_yes_no(summary.truncated)}",
        f"By extension:             {_extension_summary(summary.analyzed_by_extension)}",
        "",
    ]
    lines.extend(_render_catalog(report.catalog))
    for notice in report.notices:
        if notice.code == NOTICE_CATALOG_OUTDATED:
            lines.extend([f"WARNING: {notice.message}", ""])
    lines.extend(_render_findings(report.findings, catalog_present=report.catalog.present))
    lines.extend(_render_inventory(report.inventory))
    lines.extend(_render_notices(report.notices))
    counts = report.severity_counts()
    lines.extend(
        [
            "Finding counts",
            "--------------",
            f"High:      {counts['HIGH']}",
            f"Medium:    {counts['MEDIUM']}",
            f"Low:       {counts['LOW']}",
            f"Info:      {counts['INFO']}",
            "",
            "This inspection is local and offline. It uses the local model catalog",
            "if present and does not refresh it. Finding counts are inventory, not",
            "a readiness score.",
        ]
    )
    return "\n".join(printable(line) for line in lines) + "\n"


def printable(line: str) -> str:
    """Escape control and bidirectional characters that scanned files could plant."""
    if line.isprintable():
        return line
    return "".join(
        char.encode("unicode_escape").decode("ascii")
        if unicodedata.category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
        else char
        for char in line
    )


def _render_catalog(catalog: CatalogContext) -> list[str]:
    lines = [
        "Catalog",
        "-------",
        f"Present:                  {_yes_no(catalog.present)}",
    ]
    if catalog.present:
        providers = ", ".join(catalog.providers) if catalog.providers else "(none)"
        lines.extend(
            [
                f"Freshness:                {catalog.freshness_status}",
                f"Generated at:             {catalog.generated_at}",
                f"Overlay:                  {catalog.overlay}",
                f"Providers:                {providers}",
            ]
        )
        if catalog.provider_ages:
            ages = ", ".join(
                f"{item.provider_id} {item.age_days}d" for item in catalog.provider_ages
            )
            lines.append(f"Data age:                 {ages}")
        missing = [item for item in CATALOG_PROVIDERS if item not in catalog.providers]
        if missing:
            lines.append(f"Not checked:              {', '.join(missing)} (no saved data)")
    lines.append("")
    return lines


_MAX_COMMON_EXPRESSIONS = 3


def _render_inventory(inventory: AppInventory) -> list[str]:
    lines = [
        "Inventory",
        "---------",
        "",
    ]
    lines.extend(_render_inventory_summary(inventory))
    if not inventory.dependencies and not inventory.unresolved_operations:
        lines.extend(
            [
                "No bound model dependencies.",
                "No unresolved operations.",
                "",
            ]
        )
        return lines
    lines.extend(_render_models(inventory.dependencies))
    lines.extend(_render_unresolved(inventory.unresolved_operations))
    return lines


def _render_inventory_summary(inventory: AppInventory) -> list[str]:
    established = 0
    candidate = 0
    resolved = 0
    ambiguous = 0
    for dependency in inventory.dependencies:
        state = dependency.application_identity
        if state is ApplicationIdentityState.ESTABLISHED:
            established += 1
        elif state is ApplicationIdentityState.CANDIDATE:
            candidate += 1
        elif state is ApplicationIdentityState.BOUND:
            resolved += 1
        elif state is ApplicationIdentityState.AMBIGUOUS:
            ambiguous += 1
    unresolved_total = len(inventory.unresolved_operations)
    lines = [
        "Application Inventory",
        f"  Model dependencies:     {len(inventory.dependencies)}",
        f"    Established:          {established}",
        f"    Candidate:            {candidate}",
        f"    Resolved:             {resolved}",
    ]
    if ambiguous:
        lines.append(f"    Ambiguous:            {ambiguous}")
    lines.append(f"  Unresolved operations:  {unresolved_total}")
    for phrase, group in _unresolved_groups(inventory.unresolved_operations):
        lines.append(f"    {len(group)} × {phrase}")
    lines.append("")
    return lines


def _render_models(dependencies: tuple[ModelDependency, ...]) -> list[str]:
    lines = ["Models"]
    if not dependencies:
        lines.extend(["  (none)", ""])
        return lines
    for dependency in dependencies[:_MAX_INVENTORY_MODELS]:
        lines.append(f"  {dependency.identity_label}")
        lines.append(f"    Identity:     {public_identity_value(dependency.application_identity)}")
        if (
            dependency.provider_id is None
            and dependency.application_identity is not ApplicationIdentityState.ESTABLISHED
        ):
            lines.append("    Provider:     not established from source")
        citation = dependency.catalog_evidence
        if citation is not None:
            lines.extend(_format_inventory_catalog(dependency, citation))
        count = len(dependency.operations)
        label = "location" if count == 1 else "locations"
        lines.append(f"    Used:         {count} {label}")
        for operation in dependency.operations[:_MAX_LOCATIONS]:
            lines.extend(_format_inventory_operation_lines(operation))
        if count > _MAX_LOCATIONS:
            lines.append(f"      {count - _MAX_LOCATIONS} more in the JSON report")
        lines.append("")
    hidden = len(dependencies) - _MAX_INVENTORY_MODELS
    if hidden > 0:
        lines.extend([f"  {count_noun(hidden, 'more model')} in the JSON report", ""])
    return lines


def _format_inventory_catalog(dependency: ModelDependency, citation: CatalogEvidence) -> list[str]:
    lines: list[str] = []
    if citation.match_kind is MatchKind.MODEL_ID_UNIQUE and citation.candidate_samyak_ids:
        listed = ", ".join(citation.candidate_samyak_ids)
        lines.append(f"    Catalog:      unique overlay match {listed}")
    elif citation.match_kind is MatchKind.MODEL_ID_AMBIGUOUS and citation.candidate_samyak_ids:
        listed = ", ".join(citation.candidate_samyak_ids)
        lines.append(f"    Catalog:      ambiguous overlay matches {listed}")
    elif citation.samyak_id is not None:
        lines.append(f"    Catalog:      {citation.samyak_id}")
    elif citation.match_kind is MatchKind.NOT_IN_CATALOG:
        if dependency.provider_id is not None:
            lines.append("    Catalog:      not in provider catalog")
        else:
            lines.append("    Catalog:      not classified")
    elif citation.match_kind is MatchKind.PROVIDER_NOT_IN_CATALOG:
        lines.append("    Catalog:      provider has no overlay records")
    if citation.lifecycle_value is not None:
        lines.append(f"    Lifecycle:    {citation.lifecycle_value}")
    elif citation.lifecycle_status is not None:
        lines.append(f"    Lifecycle:    {citation.lifecycle_status}")
    elif dependency.application_identity is ApplicationIdentityState.CANDIDATE:
        lines.append("    Lifecycle:    see findings; provider is inferred")
    return lines


def _format_inventory_operation_lines(operation: InventoryOperation) -> list[str]:
    pointer = _location_pointer(operation.path, operation.line_start, operation.line_end)
    slot = operation.slot
    if slot is None:
        shown = repr(operation.detected_model_id)
    elif operation.expression is not None:
        shown = f"{slot}={operation.expression}"
    else:
        shown = f"{slot}={operation.detected_model_id!r}"
    lines = [f"      {pointer}  {shown}"]
    source = operation.resolution_source
    if source is None:
        return lines
    src_ptr = _location_pointer(source.path, source.line_start, source.line_end)
    name = source.symbol or operation.expression or ""
    lines.append(f"                 via {src_ptr}  {name}={source.detected_value!r}")
    return lines


def _render_unresolved(operations: tuple[UnresolvedOperation, ...]) -> list[str]:
    lines = ["Unresolved operations"]
    if not operations:
        lines.extend(["  (none)", ""])
        return lines
    for phrase, group in _unresolved_groups(operations):
        lines.append(f"  {len(group)} × {phrase}")
        common = _common_expressions(group)
        if common:
            listed = ", ".join(_format_common_expression(item, count) for item, count in common)
            lines.append(f"      common: {listed}")
    lines.append("")
    return lines


def _unresolved_groups(
    operations: tuple[UnresolvedOperation, ...],
) -> list[tuple[str, tuple[UnresolvedOperation, ...]]]:
    phrase_order: list[str] = []
    buckets: dict[str, list[UnresolvedOperation]] = {}
    for reason in UnboundReason:
        phrase = _unbound_reason_phrase(reason)
        if phrase not in buckets:
            buckets[phrase] = []
            phrase_order.append(phrase)
    for item in operations:
        buckets[_unbound_reason_phrase(item.unbound_reason)].append(item)
    return [(phrase, tuple(buckets[phrase])) for phrase in phrase_order if buckets[phrase]]


def _common_expressions(
    operations: tuple[UnresolvedOperation, ...],
) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for item in operations:
        slot = item.slot or "model"
        shown = f"{slot}={item.expression}"
        counts[shown] = counts.get(shown, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:_MAX_COMMON_EXPRESSIONS]


def _format_common_expression(shown: str, count: int) -> str:
    if count == 1:
        return shown
    return f"{shown} ({count})"


def _location_pointer(path: str, line_start: int | None, line_end: int | None) -> str:
    if line_start is None:
        return path
    if line_end is not None and line_end != line_start:
        return f"{path}:{line_start}-{line_end}"
    return f"{path}:{line_start}"


def _unbound_reason_phrase(reason: UnboundReason) -> str:
    """Human-readable text for an unbound reason. JSON still uses the enum value."""
    if reason is UnboundReason.DYNAMIC_EXPRESSION:
        return "model identity is determined at runtime"
    if reason is UnboundReason.DYNAMIC_CALL:
        return "model identity comes from a runtime call"
    if reason is UnboundReason.DYNAMIC_SUBSCRIPT:
        return "model identity comes from a runtime lookup"
    return "model identity could not be resolved from this file"


def _render_notices(notices: tuple[AppNotice, ...]) -> list[str]:
    lines = [
        "Notices",
        "-------",
    ]
    if not notices:
        lines.extend(["", "No analysis notices.", ""])
        return lines
    counts: Counter[str] = Counter()
    for notice in notices:
        counts[notice.code] += 1
        if counts[notice.code] > _MAX_NOTICES_SHOWN:
            continue
        message = notice.message
        if len(message) > _MAX_NOTICE_CHARS:
            message = message[:_MAX_NOTICE_CHARS] + "... (full list in the JSON report)"
        location = f"  ({notice.path})" if notice.path else ""
        lines.extend(["", f"{notice.code}{location}", f"      {message}"])
    for code, count in counts.items():
        if count > _MAX_NOTICES_SHOWN:
            extra = count - _MAX_NOTICES_SHOWN
            lines.extend(["", f"{code}: {extra} more in the JSON report"])
    lines.append("")
    return lines


def _render_findings(findings: tuple[AppFinding, ...], *, catalog_present: bool) -> list[str]:
    lines = [
        "Findings",
        "--------",
    ]
    if not findings:
        if catalog_present:
            empty = "No findings."
        else:
            empty = (
                "No findings were emitted. Lifecycle rules were not applied "
                "because the local catalog was not available."
            )
        lines.extend(["", empty, ""])
        return lines
    lifecycle = [item for item in findings if item.is_lifecycle]
    primary = [item for item in lifecycle if _is_primary(item)]
    if primary:
        groups = _finding_groups(primary)
        heading = "Application code, defaults and calls first, then soonest shutdown"
        lines.extend(["", heading, _shutdown_summary(groups)])
        for group in groups:
            lines.extend(_render_finding(group[0]))
            lines.extend(_render_other_locations(group[1:]))
    elif lifecycle:
        lines.extend(
            ["", "No deprecated, rerouted, or retired models confirmed in application code."]
        )
    rest = [item for item in lifecycle if not _is_primary(item)]
    for heading, wanted in _SECONDARY_SECTIONS:
        section = [item for item in rest if wanted(item)]
        if section:
            lines.extend(["", heading])
            lines.extend(_compact_line(group) for group in _finding_groups(section))
    lines.extend(_render_unclassified(findings))
    lines.append("")
    return lines


def _is_application(finding: AppFinding) -> bool:
    return finding.path_context is PathContext.APPLICATION


def _is_primary(finding: AppFinding) -> bool:
    return _is_application(finding) and finding.confidence is not Confidence.LOW


_SECONDARY_SECTIONS: tuple[tuple[str, Callable[[AppFinding], bool]], ...] = (
    (
        "Application code, low confidence (another host may be serving the model)",
        _is_application,
    ),
    ("Tests and benchmarks", lambda item: item.path_context is PathContext.TEST),
    ("Examples", lambda item: item.path_context is PathContext.EXAMPLE),
    ("Documentation", lambda item: item.path_context is PathContext.DOCUMENTATION),
)


def _finding_groups(findings: list[AppFinding]) -> list[list[AppFinding]]:
    """Group repeated references to one model, keeping the report's order."""
    groups: dict[tuple[str, str, str, bool], list[AppFinding]] = {}
    for item in findings:
        key = (item.code, item.evidence.detected_value, item.message, item.is_passive)
        groups.setdefault(key, []).append(item)
    return list(groups.values())


def _shutdown_summary(groups: list[list[AppFinding]]) -> str:
    models = {group[0].evidence.detected_value: group[0] for group in groups}
    gone = sum(1 for item in models.values() if item.is_shut_down)
    rerouted = sum(1 for item in models.values() if item.is_rerouted)
    upcoming = [item for item in models.values() if not item.is_shut_down and not item.is_rerouted]
    parts = [f"{gone} already shut down", f"{len(upcoming)} deprecated"]
    dates = [
        item.catalog_evidence.retirement_date
        for item in upcoming
        if item.catalog_evidence is not None and item.catalog_evidence.retirement_date
    ]
    if dates:
        parts[1] += f" (next shutdown {min(dates)})"
    if rerouted:
        parts.insert(1, f"{rerouted} rerouted to another model")
    return f"  {count_noun(len(models), 'model')} affected: {', '.join(parts)}"


def _render_other_locations(others: list[AppFinding]) -> list[str]:
    if not others:
        return []
    lines = ["", f"      Also at {count_noun(len(others), 'more location')}:"]
    for item in others[:_MAX_LOCATIONS]:
        location = item.evidence
        pointer = _location_pointer(location.path, location.line_start, location.line_end)
        key = "" if location.config_key is None else f"  {location.config_key}"
        usage = "" if item.usage is None else f"  ({item.usage.value})"
        lines.append(f"      - {pointer}{key}{usage}")
    if len(others) > _MAX_LOCATIONS:
        lines.append(f"      - {len(others) - _MAX_LOCATIONS} more in the JSON report")
    return lines


def _compact_line(group: list[AppFinding]) -> str:
    first = group[0]
    evidence = first.catalog_evidence
    state = "retired" if first.code == FINDING_MODEL_REFERENCE_RETIRED else "deprecated"
    when = ""
    if evidence is not None and evidence.retirement_date is not None:
        when = f", {_retirement_text(evidence)}"
    if first.code == FINDING_MODEL_REFERENCE_REROUTED and evidence is not None:
        state = _reroute_text(evidence)
    files = count_noun(len({item.evidence.path for item in group}), "file")
    return (
        f"  {first.evidence.detected_value}: {state}{when}; "
        f"{count_noun(len(group), 'reference')} in {files}, first {_finding_pointer(first)}"
    )


def _finding_pointer(finding: AppFinding) -> str:
    location = finding.evidence
    return _location_pointer(location.path, location.line_start, location.line_end)


def _retirement_text(evidence: CatalogEvidence) -> str:
    days = evidence.days_until_retirement
    suffix = "" if days is None else f" ({describe_days(days)})"
    return f"{evidence.retirement_date}{suffix}"


def _reroute_text(evidence: CatalogEvidence) -> str:
    start = evidence.rerouted_from
    if evidence.rerouting_in_effect:
        since = "" if start is None else f" since {start}"
        return f"rerouted to {evidence.rerouted_to_samyak_id}{since}"
    return f"rerouted to {evidence.rerouted_to_samyak_id} from {start}"


def count_noun(number: int, noun: str, plural: str | None = None) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {plural or noun + 's'}"


def _render_unclassified(findings: tuple[AppFinding, ...]) -> list[str]:
    """Summarize unknown and ambiguous ids. JSON keeps every occurrence."""
    lines: list[str] = []
    for code, heading, advice in (
        (
            FINDING_MODEL_REFERENCE_UNKNOWN,
            "Not in the provider's saved catalog",
            "Unknown does not mean retired. Check the spelling, or refresh the catalog "
            "with `samyak model update`.",
        ),
        (
            FINDING_MODEL_PROVIDER_AMBIGUOUS,
            "Listed by more than one provider",
            "Samyak cannot tell which provider applies, so no lifecycle is reported.",
        ),
    ):
        counts = Counter(item.evidence.detected_value for item in findings if item.code == code)
        if not counts:
            continue
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        shown = ", ".join(f"{value!r} ({count})" for value, count in ranked[:_MAX_LISTED_MODELS])
        more = len(ranked) - _MAX_LISTED_MODELS
        if more > 0:
            shown += f", and {more} more"
        lines.extend(
            [
                "",
                f"{heading}: {count_noun(counts.total(), 'reference')} to "
                f"{count_noun(len(counts), 'model ID')}",
                f"  {shown}",
                f"  {advice} Every location is in the JSON report.",
            ]
        )
    return lines


def _render_finding(finding: AppFinding) -> list[str]:
    lines = [
        "",
        f"{finding.severity.value}  {finding.title}",
        f"      Code: {finding.code}",
        f"      Confidence: {finding.confidence.value}",
    ]
    if finding.usage is not None:
        lines.append(f"      Usage: {finding.usage.value}")
    lines.append("")
    lines.extend(_format_source(finding.evidence, expression=finding.reference_expression))
    if finding.resolution_source is not None:
        lines.extend(_format_resolution(finding.resolution_source))
    if finding.catalog_evidence is not None:
        lines.extend(_format_catalog(finding.catalog_evidence))
    lines.extend(
        [
            "",
            f"      {finding.message}",
            "",
            "      Why it matters:",
            f"      {finding.why_it_matters}",
            "",
            "      Recommendation:",
            f"      {finding.recommendation}",
        ]
    )
    return lines


def _format_source(location: SourceLocation, *, expression: str | None = None) -> list[str]:
    pointer = _location_pointer(location.path, location.line_start, location.line_end)
    slot = location.config_key or location.symbol
    if expression is not None:
        detail = f"{slot}={expression}" if slot else expression
    else:
        detail = f"{slot}={location.detected_value!r}" if slot else repr(location.detected_value)
    return [
        f"      Source: {pointer}  ({location.evidence_type.value})",
        f"              {detail}",
    ]


def _format_resolution(location: SourceLocation) -> list[str]:
    pointer = _location_pointer(location.path, location.line_start, location.line_end)
    name = location.symbol or ""
    detail = f"{name}={location.detected_value!r}" if name else repr(location.detected_value)
    return [
        f"      Resolution: {pointer}  ({location.evidence_type.value})",
        f"                  {detail}",
    ]


def _format_catalog(evidence: CatalogEvidence) -> list[str]:
    if evidence.samyak_id is not None:
        identity = evidence.samyak_id
    else:
        identity = f"{', '.join(evidence.candidate_samyak_ids)} (provider inferred)"
    lines = [f"      Catalog: {identity}"]
    if evidence.retirement_date is not None:
        lines.append(f"      Retirement: {_retirement_text(evidence)}")
    if evidence.rerouted_to_samyak_id is not None:
        text = _reroute_text(evidence)
        lines.append(f"      Rerouting: {text[0].upper()}{text[1:]}")
    if evidence.replacement_samyak_ids:
        lines.append(f"      Replacement: {', '.join(evidence.replacement_samyak_ids)}")
    return lines


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _extension_summary(analyzed_by_extension: dict[str, int]) -> str:
    if not analyzed_by_extension:
        return "(none)"
    return ", ".join(
        f"{extension}={count}" for extension, count in sorted(analyzed_by_extension.items())
    )
