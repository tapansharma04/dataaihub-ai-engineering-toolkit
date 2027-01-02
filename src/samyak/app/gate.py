"""Opt-in CI failure policy over an AppReport.

Findings never change the exit code unless the caller asks for it.
"""

from __future__ import annotations

from dataclasses import dataclass

from samyak.app.deps import DepsReport
from samyak.app.models import AppFinding, AppReport, Confidence, PathContext

FAIL_ON_CHOICES = ("retired", "rerouted", "deprecated")


@dataclass(frozen=True, slots=True)
class FailPolicy:
    """Which lifecycle findings should fail the run.

    ``fail_on="retired"`` covers models already shut down, including deprecated
    ones whose date has arrived. ``"rerouted"`` adds models whose requests another
    model already answers. ``"deprecated"`` adds every other deprecated or rerouted one.
    ``fail_within`` covers models already shut down or due within that many days.
    """

    fail_on: str | None = None
    fail_within: int | None = None
    include_non_app: bool = False

    @property
    def enabled(self) -> bool:
        return self.fail_on is not None or self.fail_within is not None

    def matches(self, finding: AppFinding) -> bool:
        if not finding.is_lifecycle or finding.confidence is Confidence.LOW:
            return False
        if finding.path_context is not PathContext.APPLICATION and not self.include_non_app:
            return False
        if finding.is_shut_down or self.fail_on == "deprecated":
            return self.enabled
        if finding.is_rerouted and self.fail_on == "rerouted":
            return True
        days = finding.days_until_retirement
        return self.fail_within is not None and days is not None and days <= self.fail_within


def matching_findings(report: AppReport, policy: FailPolicy) -> tuple[AppFinding, ...]:
    return tuple(item for item in report.findings if policy.matches(item))


def blocking_gap(report: AppReport) -> str | None:
    """Why a run with no matches still cannot count as a pass, if it cannot."""
    if not report.catalog.present:
        return "no usable model catalog, so no model was checked; run `samyak model update` first"
    if report.summary.truncated:
        return "the file limit was reached, so part of the project was not checked"
    return None


def matching_package_findings(
    report: DepsReport, policy: FailPolicy, *, include_indirect: bool
) -> tuple[AppFinding, ...]:
    """Package findings that fail the run. Only direct packages count by default."""
    return tuple(
        hit.finding
        for package in report.packages
        if package.is_direct or include_indirect
        for hit in package.hits
        if policy.matches(hit.finding)
    )
