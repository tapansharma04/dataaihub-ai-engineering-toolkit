"""Find retiring models that installed packages use by default.

Reads the app's imports, package metadata, and package source as text. Nothing is
imported, run, installed, or downloaded.
"""

from __future__ import annotations

import ast
import warnings
from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from samyak.__version__ import __version__
from samyak.app.catalog_view import CatalogView, load_catalog_view
from samyak.app.discovery import discover_project
from samyak.app.environment import (
    Environment,
    InstalledPackage,
    PathGuard,
    canonical_name,
    find_environment,
    module_name,
    read_packages,
)
from samyak.app.errors import AppCatalogError
from samyak.app.extractors.python_ast import extract_python_observations, mentions_known_id
from samyak.app.extractors.text_scan import PROVIDER_AZURE, KnownModelId, is_azure_setting
from samyak.app.extractors.usage import constant_usage
from samyak.app.models import (
    ACTIVE_USAGES,
    PRODUCT_NAME,
    AppConfig,
    AppFinding,
    AppNotice,
    CatalogContext,
    EvidenceType,
    PathContext,
    ProviderBasis,
    SourceLocation,
    Usage,
)
from samyak.app.observations import Observation, ObservationKind
from samyak.app.path_context import classify_package_path, classify_path, names_other_host
from samyak.app.rules.model_lifecycle import apply_model_lifecycle, names_open_weights

DEPS_CAPABILITY_NAME = "app_deps"
DEPS_REPORT_SCHEMA_VERSION = 1

# Packages whose job is listing or serving models, so their model ids are not choices.
SKIPPED_PACKAGES = frozenset(
    {
        "litellm",
        "tokencost",
        "genai-prices",
        "openai",
        "anthropic",
        "google-genai",
        "google-generativeai",
        "together",
        "fireworks-ai",
    }
)


_KNOWN_CACHE_SIZE = 200_000

# Counted apart from the usages: open weights that any host, or none, may serve.
OPEN_MODEL = "open_model"


@dataclass(frozen=True, slots=True)
class PackageHit:
    """One place where a package's own code uses a retiring model."""

    finding: AppFinding
    setting: str | None

    @property
    def location(self) -> SourceLocation:
        return self.finding.evidence

    @property
    def usage(self) -> Usage:
        return self.finding.usage or Usage.OTHER

    def to_dict(self) -> dict[str, Any]:
        finding = self.finding
        evidence = finding.catalog_evidence
        return {
            "code": finding.code,
            "severity": finding.severity.value,
            "confidence": finding.confidence.value,
            "usage": self.usage.value,
            "model_id": self.location.detected_value,
            "path": self.location.path,
            "line_start": self.location.line_start,
            "setting": self.setting,
            "catalog_evidence": None if evidence is None else evidence.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PackageReport:
    """A package with at least one default or call that uses a retiring model."""

    name: str
    version: str
    imported_at: SourceLocation | None
    required_by: str | None
    hits: tuple[PackageHit, ...]

    @property
    def is_direct(self) -> bool:
        return self.imported_at is not None

    def to_dict(self) -> dict[str, Any]:
        where = self.imported_at
        return {
            "name": self.name,
            "version": self.version,
            "relationship": "direct" if self.is_direct else "indirect",
            "imported_at": None
            if where is None
            else {"path": where.path, "line_start": where.line_start},
            "required_by": self.required_by,
            "hits": [item.to_dict() for item in self.hits],
        }


@dataclass(frozen=True, slots=True)
class UncheckedPackage:
    name: str
    version: str
    reason: str
    is_direct: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "relationship": "direct" if self.is_direct else "indirect",
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class DepsReport:
    """Result of one environment scan."""

    application: str
    environment: str
    catalog: CatalogContext
    packages: tuple[PackageReport, ...]
    skipped: tuple[tuple[str, str], ...]
    unchecked: tuple[UncheckedPackage, ...]
    installed_packages: int
    checked_packages: int
    analyzed_files: int
    unread_files: int
    app_unread_files: int
    app_truncated: bool
    not_reported: dict[str, int]
    notices: tuple[AppNotice, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "product": PRODUCT_NAME,
            "capability": DEPS_CAPABILITY_NAME,
            "version": __version__,
            "report_schema_version": DEPS_REPORT_SCHEMA_VERSION,
            "application": self.application,
            "environment": self.environment,
            "summary": {
                "installed_packages": self.installed_packages,
                "checked_packages": self.checked_packages,
                "analyzed_files": self.analyzed_files,
                "unread_files": self.unread_files,
                "app_unread_files": self.app_unread_files,
                "app_truncated": self.app_truncated,
                "not_reported": dict(self.not_reported),
            },
            "catalog": self.catalog.to_dict(),
            "packages": [item.to_dict() for item in self.packages],
            "skipped_packages": [
                {"name": name, "version": version} for name, version in self.skipped
            ],
            "unchecked_packages": [item.to_dict() for item in self.unchecked],
            "notices": [item.to_dict() for item in self.notices],
        }


@dataclass
class _Scan:
    hits: list[PackageHit] = field(default_factory=list)
    other_uses: Counter[str] = field(default_factory=Counter)
    analyzed: int = 0
    unread: int = 0
    blocked: int = 0


def inspect_dependencies(
    project_path: str | Path = ".",
    environment_path: str | None = None,
    config: AppConfig | None = None,
    *,
    now: datetime | None = None,
) -> DepsReport:
    """Scan the packages installed for the app in ``project_path``."""
    cfg = config or AppConfig()
    clock = now or datetime.now(UTC)
    project = Path(project_path)
    environment = find_environment(project, environment_path)
    view, catalog, notices = load_catalog_view(now=clock, max_age_days=cfg.catalog_max_age_days)
    if view is None:
        raise AppCatalogError(
            "No usable model catalog, so no package was checked. Run `samyak model update` first"
        )
    # Packages repeat the same words, and each lookup tries several id prefixes.
    known = lru_cache(maxsize=_KNOWN_CACHE_SIZE)(view.is_known_model_id)
    packages = read_packages(environment)
    imports = _app_imports(project, cfg)
    direct = _direct_packages(imports, packages)
    parents = _direct_parents(packages, direct)

    reports: list[PackageReport] = []
    skipped: list[tuple[str, str]] = []
    unchecked: list[UncheckedPackage] = []
    totals = _Scan()
    guard = PathGuard(environment.root)
    claimed: set[Path] = set()
    checked = 0
    # Two packages can list one file. It is reported once, for a direct package if possible.
    for package in sorted(packages, key=lambda item: (item.key not in direct, item.key)):
        if package.key in SKIPPED_PACKAGES:
            skipped.append((package.name, package.version))
            continue
        reason = package.unchecked_reason
        if reason is None:
            scan = _scan_package(package, view, known, guard, claimed, cfg, clock)
            checked += 1
            totals.analyzed += scan.analyzed
            totals.unread += scan.unread
            totals.other_uses.update(scan.other_uses)
            if scan.blocked:
                files = "1 file" if scan.blocked == 1 else f"{scan.blocked} files"
                reason = f"{files} missing or outside the environment"
            if scan.hits:
                reports.append(
                    PackageReport(
                        name=package.name,
                        version=package.version,
                        imported_at=direct.get(package.key),
                        required_by=parents.get(package.key),
                        hits=tuple(sorted(scan.hits, key=_hit_sort_key)),
                    )
                )
        if reason is not None:
            unchecked.append(
                UncheckedPackage(package.name, package.version, reason, package.key in direct)
            )
    return DepsReport(
        application=project.resolve().name,
        environment=environment_path or _relative(environment, project),
        catalog=catalog,
        packages=tuple(sorted(reports, key=_package_sort_key)),
        skipped=tuple(sorted(skipped)),
        unchecked=tuple(sorted(unchecked, key=lambda item: canonical_name(item.name))),
        installed_packages=len(packages),
        checked_packages=checked,
        analyzed_files=totals.analyzed,
        unread_files=totals.unread,
        app_unread_files=imports.unread,
        app_truncated=imports.truncated,
        not_reported={
            name: totals.other_uses[name]
            for name in (
                Usage.OPTION.value,
                Usage.TOKENIZER.value,
                Usage.OTHER.value,
                OPEN_MODEL,
            )
        },
        notices=notices,
    )


def _relative(environment: Environment, project: Path) -> str:
    try:
        return environment.root.relative_to(project.resolve()).as_posix()
    except ValueError:
        return environment.root.name


def _scan_package(
    package: InstalledPackage,
    view: CatalogView,
    known: KnownModelId,
    guard: PathGuard,
    claimed: set[Path],
    config: AppConfig,
    now: datetime,
) -> _Scan:
    scan = _Scan()
    for listed in package.files:
        if not listed.endswith(".py"):
            continue
        # `../../../bin/tool.py` is how RECORD lists an installed script.
        if listed.startswith("../"):
            continue
        if classify_package_path(listed) is not PathContext.APPLICATION:
            continue
        path = guard.listed_file(package.site_packages, listed)
        if path is None:
            scan.blocked += 1
            continue
        if path in claimed:
            continue
        claimed.add(path)
        observations = _observe(path, listed, known, config)
        if observations is None:
            scan.unread += 1
            continue
        scan.analyzed += 1
        for hit in _hits(observations, view, now):
            if _is_unproven_open_model(hit.finding):
                scan.other_uses[OPEN_MODEL] += 1
            elif hit.usage in ACTIVE_USAGES:
                scan.hits.append(hit)
            else:
                scan.other_uses[hit.usage.value] += 1
    return scan


def _observe(
    path: Path, listed: str, known: KnownModelId, config: AppConfig
) -> tuple[Observation, ...] | None:
    """Observations from one file, or ``None`` when it cannot be read or parsed."""
    try:
        with path.open("rb") as handle:
            raw = handle.read(config.max_file_bytes + 1)
        if len(raw) > config.max_file_bytes or b"\x00" in raw[: config.nul_probe_bytes]:
            return None
        text = raw.decode("utf-8-sig")
        if not mentions_known_id(text, known):
            return ()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return extract_python_observations(listed, text, known)
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _hits(
    observations: tuple[Observation, ...], view: CatalogView, now: datetime
) -> Iterable[PackageHit]:
    """Retiring models in one file, at most one per line and id."""
    settings: dict[tuple[int | None, str], str | None] = {}
    references: dict[tuple[int | None, str], Observation] = {}
    for item in observations:
        if item.kind is not ObservationKind.MODEL_REFERENCE:
            continue
        item = _hedge_azure(_at_definition(item))
        key = (item.location.line_start, item.location.detected_value)
        known = references.get(key)
        if known is None or (known.usage not in ACTIVE_USAGES and item.usage in ACTIVE_USAGES):
            references[key] = item
            settings[key] = item.setting
    findings, _ = apply_model_lifecycle(
        tuple(references.values()), view, today=now.astimezone(UTC).date()
    )
    for finding in findings:
        if finding.is_lifecycle:
            place = finding.evidence
            # Test and example files were left out before, by the rules for packages.
            finding = replace(finding, path_context=PathContext.APPLICATION)
            yield PackageHit(finding, settings[(place.line_start, place.detected_value)])


def _at_definition(item: Observation) -> Observation:
    """Point a use of ``DEFAULT_MODEL`` at the line that sets it."""
    source = item.resolution_source
    if source is None:
        return item
    name = source.symbol or ""
    usage = item.usage
    if constant_usage(name, source.detected_value) is Usage.DEFAULT:
        usage = Usage.DEFAULT
    return replace(
        item,
        location=source,
        usage=usage,
        setting=name or item.setting,
        in_azure_scope="azure" in name.lower(),
    )


def _hedge_azure(item: Observation) -> Observation:
    """Azure deployment names only look like model ids, so they never prove a provider.

    A package file often supports OpenAI and Azure side by side, so an Azure client
    elsewhere in the file says nothing about this id.
    """
    azure = (
        item.provider_id == PROVIDER_AZURE
        or item.in_azure_scope
        or is_azure_setting(item.setting)
        or names_other_host(item.location.path)
    )
    if azure:
        return replace(item, provider_id=None, possible_host=PROVIDER_AZURE)
    return replace(item, possible_host=None)


def _is_unproven_open_model(finding: AppFinding) -> bool:
    """Whether the id names open weights and nothing says this provider serves them.

    Packages usually load such a model locally or from Hugging Face, where the
    provider's shutdown date does not apply.
    """
    evidence = finding.catalog_evidence
    if evidence is None or evidence.inferred_provider_id is None:
        return False
    return (
        evidence.provider_basis is ProviderBasis.MODEL_ID
        and names_open_weights(evidence.provider_model_id)
        and evidence.inferred_provider_id not in finding.evidence.path.lower()
    )


def _days_key(finding: AppFinding) -> tuple[bool, int]:
    days = finding.days_until_retirement
    return (days is None, 0 if days is None else days)


def _hit_sort_key(hit: PackageHit) -> tuple[object, ...]:
    return (
        *_days_key(hit.finding),
        hit.usage is not Usage.DEFAULT,
        hit.location.path,
        hit.location.line_start or 0,
        hit.location.detected_value,
    )


def _package_sort_key(report: PackageReport) -> tuple[object, ...]:
    """Direct packages first, then the soonest shutdown."""
    return (not report.is_direct, *_days_key(report.hits[0].finding), report.name.lower())


@dataclass(frozen=True, slots=True)
class _AppImports:
    """Each ``(module, imported name)`` the app uses, with its first location."""

    found: dict[tuple[str, str | None], SourceLocation]
    local_modules: frozenset[str]
    unread: int
    truncated: bool


def _app_imports(project: Path, config: AppConfig) -> _AppImports:
    discovery = discover_project(project, config)
    files = [item for item in discovery.files if item.extension == ".py"]
    # Name the import in application code when a test imports the package too.
    files.sort(key=lambda item: classify_path(item.relative_path) is not PathContext.APPLICATION)
    found: dict[tuple[str, str | None], SourceLocation] = {}
    unread = 0
    for item in files:
        try:
            text = item.absolute_path.read_bytes().decode("utf-8-sig")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(text)
        except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
            unread += 1
            continue
        for node in ast.walk(tree):
            names: list[tuple[str, str | None]] = []
            if isinstance(node, ast.Import):
                names = [(alias.name, None) for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [(node.module, alias.name) for alias in node.names]
            for name in names:
                found.setdefault(name, _import_location(item.relative_path, node, name[0]))
    return _AppImports(
        found=found,
        local_modules=frozenset(_local_modules(item.relative_path for item in files)),
        unread=unread,
        truncated=discovery.truncated,
    )


def _import_location(path: str, node: ast.AST, module: str) -> SourceLocation:
    return SourceLocation(
        path=path,
        evidence_type=EvidenceType.PYTHON_IMPORT,
        detected_value=module,
        line_start=getattr(node, "lineno", None),
    )


def _local_modules(paths: Iterable[str]) -> Iterable[str]:
    """Top-level modules the app itself provides, at its root or in ``src``."""
    for path in paths:
        name = module_name(path.removeprefix("src/"))
        if name is not None and "." not in name:
            yield name


def _direct_packages(
    imports: _AppImports, packages: tuple[InstalledPackage, ...]
) -> dict[str, SourceLocation]:
    """Packages the app imports, matched through the modules each RECORD lists."""
    owners: dict[str, set[str]] = {}
    for package in packages:
        for listed in package.files:
            name = module_name(listed)
            if name is not None:
                owners.setdefault(name, set()).add(package.key)
    direct: dict[str, SourceLocation] = {}
    for (module, name), location in imports.found.items():
        if module.partition(".")[0] in imports.local_modules:
            continue
        for key in _owners_of(module, name, owners):
            direct.setdefault(key, location)
    return direct


def _owners_of(module: str, name: str | None, owners: dict[str, set[str]]) -> set[str]:
    if name is not None and (exact := owners.get(f"{module}.{name}")):
        return exact
    if exact := owners.get(module):
        return exact
    parent = module.rpartition(".")[0]
    while parent:
        if found := owners.get(parent):
            # Several packages can share a parent package such as `google`.
            return found if len(found) == 1 else set()
        parent = parent.rpartition(".")[0]
    return set()


def _direct_parents(
    packages: tuple[InstalledPackage, ...], direct: dict[str, SourceLocation]
) -> dict[str, str]:
    """For each other package, one direct package whose requirements lead to it."""
    by_key = {package.key: package for package in packages}
    roots: dict[str, str] = {key: by_key[key].name for key in sorted(direct)}
    # Requirements that always apply come first; extras only explain what is left.
    for include_optional in (False, True):
        queue = deque(roots)
        while queue:
            key = queue.popleft()
            for requirement in by_key[key].requires:
                if requirement.optional and not include_optional:
                    continue
                if requirement.name in by_key and requirement.name not in roots:
                    roots[requirement.name] = roots[key]
                    queue.append(requirement.name)
    return {key: name for key, name in roots.items() if key not in direct}
