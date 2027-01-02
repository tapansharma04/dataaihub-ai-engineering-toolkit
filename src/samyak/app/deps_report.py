"""Text and JSON presentation for ``samyak app deps``.

The text says only that a package *has a default that uses* a model. Whether the app
reaches that code, or passes its own model, cannot be seen from here.
"""

from __future__ import annotations

import json

from samyak.app.deps import OPEN_MODEL, DepsReport, PackageHit, PackageReport
from samyak.app.models import (
    FINDING_MODEL_REFERENCE_REROUTED,
    NOTICE_CATALOG_OUTDATED,
    CatalogEvidence,
    Confidence,
    Usage,
    describe_days,
)
from samyak.app.report import count_noun, encodable, printable

_PROVIDER_NAMES = {
    "anthropic": "Anthropic",
    "fireworks": "Fireworks",
    "google": "Google",
    "nvidia": "NVIDIA",
    "openai": "OpenAI",
    "together": "Together",
}
_MAX_LOCATIONS = 3
_MAX_MODELS = 5
_MAX_LISTED_PACKAGES = 20


def render_deps_report(report: DepsReport, fmt: str) -> str:
    """Render ``report`` as ``text`` or ``json``."""
    if fmt == "json":
        text = json.dumps(report.to_dict(), indent=2, sort_keys=False, ensure_ascii=False) + "\n"
        return encodable(text)
    if fmt == "text":
        return encodable(_render_text(report))
    raise ValueError(f"Unsupported report format: {fmt}")


def _render_text(report: DepsReport) -> str:
    lines = [
        "Samyak Installed Packages",
        "=========================",
        "",
        f"App:          {report.application}",
        f"Environment:  {report.environment}",
        f"Checked:      {report.checked_packages} of "
        f"{count_noun(report.installed_packages, 'installed package')}, "
        f"{count_noun(report.analyzed_files, 'Python file')}",
        "",
    ]
    for notice in report.notices:
        prefix = "WARNING" if notice.code == NOTICE_CATALOG_OUTDATED else "NOTE"
        lines.extend([f"{prefix}: {notice.message}", ""])
    if report.packages:
        direct = sum(1 for item in report.packages if item.is_direct)
        total = len(report.packages)
        verb = "has" if total == 1 else "have"
        lines.extend(
            [
                f"{count_noun(total, 'package')} {verb} a default or a call that uses a "
                f"retiring model ({direct} direct, {total - direct} indirect).",
                "Your app may pass its own model or never use that feature, so check each one.",
                "",
            ]
        )
        for package in report.packages:
            lines.extend([*_render_package(package), ""])
    else:
        lines.extend(["No defaults or calls that use a retiring model were found.", ""])
    lines.extend(_render_coverage(report))
    return "\n".join(printable(line) for line in lines) + "\n"


def _render_package(package: PackageReport) -> list[str]:
    lines = [f"{package.name} {package.version}   {_relationship(package)}"]
    groups: dict[tuple[str, Usage, bool], list[PackageHit]] = {}
    for hit in package.hits:
        low = hit.finding.confidence is Confidence.LOW
        groups.setdefault((hit.location.detected_value, hit.usage, low), []).append(hit)
    shown = list(groups.items())[:_MAX_MODELS]
    for (model_id, usage, low), hits in shown:
        evidence = hits[0].finding.catalog_evidence
        kind = "default model" if usage is Usage.DEFAULT else "model in a call"
        places = "" if len(hits) == 1 else f"  ({len(hits)} places)"
        lines.append(f"  {_provider(evidence)} provider, {kind}  {model_id}{places}")
        if evidence is not None:
            lines.append(f"  {_status(hits[0], evidence)}{_replacement(evidence)}")
        if low:
            lines.append(
                "  Low confidence: another host, such as Azure, may serve this name on its "
                "own dates."
            )
        for hit in hits[:_MAX_LOCATIONS]:
            line = hit.location.line_start
            lines.append(f"  {hit.location.path}" + ("" if line is None else f":{line}"))
        if len(hits) > _MAX_LOCATIONS:
            lines.append(f"  and {len(hits) - _MAX_LOCATIONS} more in the JSON report")
    if len(groups) > len(shown):
        hidden = count_noun(len(groups) - len(shown), "more model use")
        lines.append(f"  {hidden} in the JSON report")
    if any(hit.usage is Usage.DEFAULT for hit in package.hits):
        lines.append(
            "  Fix: pass your own model, or upgrade if a newer version changed the default."
        )
    else:
        lines.append(
            "  Fix: check whether your app uses this feature, or upgrade if a newer version "
            "changed the model."
        )
    return lines


def _relationship(package: PackageReport) -> str:
    where = package.imported_at
    if where is not None:
        line = "" if where.line_start is None else f":{where.line_start}"
        return f"direct (imported in {where.path}{line})"
    if package.required_by is not None:
        return f"indirect (installed because of {package.required_by})"
    return "indirect (not imported by the app, and no imported package requires it)"


def _provider(evidence: CatalogEvidence | None) -> str:
    provider = None
    if evidence is not None:
        provider = evidence.provider_id or evidence.inferred_provider_id
    return _PROVIDER_NAMES.get(provider or "", provider or "Unknown")


def _status(hit: PackageHit, evidence: CatalogEvidence) -> str:
    if hit.finding.code == FINDING_MODEL_REFERENCE_REROUTED:
        target = _bare_id(evidence.rerouted_to_samyak_id or "another model")
        start = evidence.rerouted_from
        if evidence.rerouting_in_effect:
            since = "" if start is None else f" since {start}"
            return f"Rerouted{since}: calls still work, but {target} answers them"
        return f"Rerouted from {start}: calls will still work, but {target} will answer them"
    when = evidence.retirement_date
    days = evidence.days_until_retirement
    if when is None or days is None:
        return "Shut down" if hit.finding.is_shut_down else "Deprecated, no shutdown date given"
    verb = "Shut down" if hit.finding.is_shut_down else "Shuts down"
    return f"{verb} {when} ({describe_days(days)})"


def _replacement(evidence: CatalogEvidence) -> str:
    # A reroute already names the model that takes over.
    others = [
        _bare_id(item)
        for item in evidence.replacement_samyak_ids
        if item != evidence.rerouted_to_samyak_id
    ]
    return f"   Replacement: {' or '.join(others)}" if others else ""


def _bare_id(samyak_id: str) -> str:
    return samyak_id.partition(":")[2] or samyak_id


def _render_coverage(report: DepsReport) -> list[str]:
    counts = report.not_reported
    lines: list[str] = []
    if any(counts.values()):
        lines.append(
            "Not reported: retiring models that appear as "
            f"{count_noun(counts['option'], 'list entry', 'list entries')}, "
            f"{count_noun(counts['tokenizer'], 'tokenizer name')}, "
            f"{count_noun(counts['other'], 'unclear or example value')}, and "
            f"{count_noun(counts[OPEN_MODEL], 'open model name')} that any host can serve."
        )
    if report.skipped:
        names = ", ".join(f"{name} {version}" for name, version in report.skipped)
        lines.append(f"Skipped (they list or serve models): {names}")
    if report.unchecked:
        lines.append("Not checked:")
        for item in report.unchecked[:_MAX_LISTED_PACKAGES]:
            direct = ", direct" if item.is_direct else ""
            lines.append(f"  {item.name} {item.version}{direct}: {item.reason}")
        hidden = len(report.unchecked) - _MAX_LISTED_PACKAGES
        if hidden > 0:
            lines.append(f"  {hidden} more in the JSON report")
    if report.unread_files:
        files = count_noun(report.unread_files, "package file")
        lines.append(f"Could not read or parse: {files}")
    if report.app_unread_files:
        files = count_noun(report.app_unread_files, "app file")
        lines.append(f"Could not read the imports of {files}, so a direct package may be missed.")
    if report.app_truncated:
        lines.append("The app has too many files, so some of its imports were not read.")
    lines.extend(["", "Packages were read as text: nothing was imported, run, or downloaded."])
    return lines
