"""Read which Python packages an environment holds, as plain files.

Nothing in the environment is imported or run, including its own interpreter.
Package metadata is untrusted: a listed path counts only when it is a regular file
that is still inside the environment after every symlink is resolved.
"""

from __future__ import annotations

import csv
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from samyak.app.errors import AppPathError

DEFAULT_ENVIRONMENTS = (".venv", "venv")

# RECORD has one short line per installed file, so large packages pass 1 MiB.
_MAX_RECORD_BYTES = 16 * 1_048_576
_MAX_METADATA_BYTES = 1_048_576
_MODULE_SUFFIXES = (".py", ".so", ".pyd")

_REQUIREMENT_NAME = re.compile(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_EXTRA_MARKER = re.compile(r";.*\bextra\s*[=!]=")

REASON_EDITABLE = "editable install"
REASON_NO_RECORD = "no readable RECORD file list"
REASON_NO_METADATA = "no readable METADATA"
REASON_EGG_INFO = "old-style install without a RECORD file list"


@dataclass(frozen=True, slots=True)
class Requirement:
    """One ``Requires-Dist`` name. ``optional`` ones need an extra to be installed."""

    name: str
    optional: bool


@dataclass(frozen=True, slots=True)
class InstalledPackage:
    """One ``*.dist-info`` directory. ``files`` are relative to ``site_packages``."""

    name: str
    version: str
    site_packages: Path
    requires: tuple[Requirement, ...] = ()
    files: tuple[str, ...] = ()
    unchecked_reason: str | None = None

    @property
    def key(self) -> str:
        return canonical_name(self.name)


@dataclass(frozen=True, slots=True)
class Environment:
    """An environment directory with every symlink in its own path resolved."""

    root: Path
    site_packages: tuple[Path, ...]


def canonical_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def find_environment(project: Path, given: str | None = None) -> Environment:
    """The given environment, or ``.venv`` or ``venv`` in the project."""
    if given is None:
        candidates = [project / name for name in DEFAULT_ENVIRONMENTS]
        path = next((item for item in candidates if item.is_dir()), None)
        if path is None:
            raise AppPathError(
                "No Python environment found: looked for ./.venv and ./venv. Create one and "
                "install the app's packages, or run `samyak app deps --env path/to/venv`"
            )
    else:
        path = Path(given)
        if not path.is_dir():
            raise AppPathError(
                f"Environment is not a directory: {path}. Pass the folder that holds the "
                "installed packages: `samyak app deps --env path/to/venv`"
            )
    root = path.resolve()
    found: dict[Path, None] = {}
    for pattern in ("lib/*/site-packages", "lib64/*/site-packages", "Lib/site-packages"):
        for item in sorted(root.glob(pattern)):
            resolved = item.resolve()
            if resolved.is_dir() and resolved.is_relative_to(root):
                found.setdefault(resolved)
    if not found:
        raise AppPathError(
            f"No site-packages folder found in {path}, so it does not look like a Python "
            "environment. Run `samyak app deps --env path/to/venv`"
        )
    return Environment(root=root, site_packages=tuple(found))


def read_packages(environment: Environment) -> tuple[InstalledPackage, ...]:
    """Every installed package, in name order, including those that cannot be checked."""
    packages: dict[str, InstalledPackage] = {}
    for site in environment.site_packages:
        for entry in sorted(site.iterdir(), key=lambda item: item.name):
            package: InstalledPackage | None = None
            if entry.name.endswith(".dist-info"):
                package = _read_dist_info(entry, site, environment.root)
            elif entry.name.endswith((".egg-info", ".egg-link")):
                name, _, rest = entry.name.rpartition(".")[0].partition("-")
                linked = entry.name.endswith(".egg-link")
                package = InstalledPackage(
                    name=name,
                    version=rest.partition("-")[0] or "unknown",
                    site_packages=site,
                    unchecked_reason=REASON_EDITABLE if linked else REASON_EGG_INFO,
                )
            if package is not None:
                packages.setdefault(package.key, package)
    return tuple(packages[key] for key in sorted(packages))


def _read_dist_info(directory: Path, site: Path, root: Path) -> InstalledPackage:
    stem_name, _, stem_version = directory.name.removesuffix(".dist-info").partition("-")
    paths = PathGuard(root)
    metadata = _read_text(paths, directory / "METADATA", _MAX_METADATA_BYTES, whole=False)
    if metadata is None:
        return InstalledPackage(
            name=stem_name,
            version=stem_version or "unknown",
            site_packages=site,
            unchecked_reason=REASON_NO_METADATA,
        )
    fields = _header_fields(metadata)
    name = fields.get("name", [stem_name])[0]
    version = fields.get("version", [stem_version or "unknown"])[0]
    requires = tuple(
        Requirement(canonical_name(match.group(1)), _EXTRA_MARKER.search(text) is not None)
        for text in fields.get("requires-dist", [])
        if (match := _REQUIREMENT_NAME.match(text)) is not None
    )
    record = _read_text(paths, directory / "RECORD", _MAX_RECORD_BYTES)
    reason = None
    if _is_editable(_read_text(paths, directory / "direct_url.json", _MAX_METADATA_BYTES)):
        reason = REASON_EDITABLE
    elif record is None:
        reason = REASON_NO_RECORD
    return InstalledPackage(
        name=name,
        version=version,
        site_packages=site,
        requires=requires,
        files=() if record is None else _record_modules(record),
        unchecked_reason=reason,
    )


def _header_fields(metadata: str) -> dict[str, list[str]]:
    """METADATA headers by lower-case name. The description after them is ignored."""
    fields: dict[str, list[str]] = {}
    for line in metadata.splitlines():
        if not line.strip():
            break
        name, separator, value = line.partition(":")
        if separator and not line[0].isspace():
            fields.setdefault(name.strip().lower(), []).append(value.strip())
    return fields


def _is_editable(direct_url: str | None) -> bool:
    if direct_url is None:
        return False
    try:
        payload = json.loads(direct_url)
    except (ValueError, RecursionError):
        return False
    info = payload.get("dir_info") if isinstance(payload, dict) else None
    return isinstance(info, dict) and info.get("editable") is True


def _record_modules(record: str) -> tuple[str, ...]:
    """Importable files from a RECORD list. Scripts installed elsewhere are left out."""
    found: dict[str, None] = {}
    try:
        for row in csv.reader(record.splitlines()):
            if row and row[0].endswith(_MODULE_SUFFIXES):
                found.setdefault(row[0])
    except csv.Error:
        pass
    return tuple(found)


def _read_text(paths: PathGuard, path: Path, limit: int, *, whole: bool = True) -> str | None:
    """A small text file inside the environment. With ``whole``, too large means unread."""
    if not paths.allows(path):
        return None
    try:
        with path.open("rb") as handle:
            raw = handle.read(limit + 1)
    except OSError:
        return None
    if whole and len(raw) > limit:
        return None
    return raw.decode("utf-8", "replace")


class PathGuard:
    """Decide whether a path is a regular file inside one directory, after symlinks."""

    def __init__(self, root: Path) -> None:
        self._root = root
        # Most files share a folder, so each folder is resolved once.
        self._folders: dict[Path, bool] = {}

    def allows(self, path: Path) -> bool:
        try:
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                target = path.resolve(strict=True)
                return target.is_relative_to(self._root) and target.is_file()
            folder = path.parent
            if folder not in self._folders:
                self._folders[folder] = folder.resolve(strict=True).is_relative_to(self._root)
            return stat.S_ISREG(mode) and self._folders[folder]
        except (OSError, RuntimeError, ValueError):
            return False

    def listed_file(self, site_packages: Path, listed: str) -> Path | None:
        """The file a RECORD line names, or ``None`` when it must not be read."""
        pure = PurePosixPath(listed)
        if pure.is_absolute() or ".." in pure.parts or "\\" in listed or os.path.isabs(listed):
            return None
        if ":" in pure.parts[0]:
            return None
        path = site_packages / pure
        return path if self.allows(path) else None


def module_name(listed: str) -> str | None:
    """``a.b`` for ``a/b.py``, ``a/b/__init__.py``, and ``a/b.cpython-312.so``."""
    parts = list(PurePosixPath(listed).parts)
    if not parts or ".." in parts:
        return None
    parts[-1] = parts[-1].partition(".")[0]
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) if parts and all(part.isidentifier() for part in parts) else None
