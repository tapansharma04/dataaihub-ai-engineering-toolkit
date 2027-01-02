"""Exact catalog-id matching for files Samyak does not parse.

Covers YAML, dotenv files, JavaScript/TypeScript, Go, and shell. A value is
recorded only when it is exactly a catalog id (or a comma/newline list of
single-word values that contains one). Every other value is discarded here, so
secrets in these files never reach an observation, a notice, or a report.

Patterns run over untrusted text: each one always consumes what it starts on,
and line-based scanners ignore very long lines, so matching stays linear.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator

from samyak.app.models import EvidenceType, SourceLocation
from samyak.app.observations import Observation, ObservationKind, sort_observations

KnownModelId = Callable[[str], bool]

ENV_EXTENSION = ".env"
YAML_EXTENSIONS = frozenset({".yaml", ".yml"})
GO_EXTENSIONS = frozenset({".go"})
JS_EXTENSIONS = frozenset({".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts"})
SHELL_EXTENSIONS = frozenset({".sh", ".bash"})
TEXT_EXTENSIONS = (
    YAML_EXTENSIONS | GO_EXTENSIONS | JS_EXTENSIONS | SHELL_EXTENSIONS | {ENV_EXTENSION}
)

MODEL_SETTING_KEYS = frozenset({"model", "model_id", "model_name"})
PROVIDER_AZURE = "azure"

_MAX_LINE_CHARS = 4_000
_MAX_VALUE_CHARS = 20_000
_KEY_WINDOW = 120

# Unterminated comments and strings run to the end of the file or line.
_CODE_TOKEN = re.compile(
    r"//[^\n]*"
    r"|/\*.*?(?:\*/|\Z)"
    r'|(?P<dq>"(?:\\.|[^"\\\n])*"?)'
    r"|(?P<sq>'(?:\\.|[^'\\\n])*'?)",
    re.DOTALL,
)
_BACKTICK_JS = re.compile(r"`(?:\\.|[^`\\])*`?", re.DOTALL)
_BACKTICK_GO = re.compile(r"`[^`]*`?")
_CODE_START = re.compile(r"[\"'`]|//|/\*")
_KEY_BEFORE = re.compile(r"([A-Za-z_$][\w$]*)[\"']?\s*(?::=|[:=])\s*$")
# A test of a model id does not select that model.
_COMPARISON_BEFORE = re.compile(
    r"(?:[=!]=|\bcase)\s*$"
    r"|\b(?:startsWith|endsWith|includes|indexOf|HasPrefix|HasSuffix|Contains|EqualFold)"
    r"\([^()\"'`]*$"
)

_CAMEL_HUMP = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_DISTINCTIVE = re.compile(r"[\d\-/:]")
_MAX_SHORT_ID_CHARS = 2
_ENV_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_.-]*)\s*=(.*)$")
# A quoted GitHub Actions value after `||`, unless the value itself is compared.
_ACTIONS_STRING = re.compile(r"(?P<or>\|\|\s*)?'(?P<value>(?:[^']|'')*)'(?P<compared>\s*[=!]=)?")
_YAML_KEY = re.compile(r"""^("[^"]*"|'[^']*'|[^\s:#\[{"'][^:#]*):(?:\s+(.*))?$""")
_SHELL_WORD = re.compile(r"""[^\s"'=,;(){}|&<>\\`]+""")
_SHELL_QUOTED = re.compile(r""""[^"]*"|'[^']*'""")
_SHELL_JSON_MODEL = re.compile(r"""\\?"model\\?"\s*:\s*\\?"([^"\\]+)""")
# Printing or searching for an id does not select that model.
_SHELL_SKIP = re.compile(r"^\s*(?:echo|printf)\b|\b(?:grep|rg|sed|awk)\s")


def extract_text_observations(
    relative_path: str,
    extension: str,
    source: str,
    known: KnownModelId | None,
) -> tuple[Observation, ...]:
    """Return exact catalog-id matches. Without a catalog there is nothing to match."""
    if known is None:
        return ()
    if extension in YAML_EXTENSIONS:
        candidates = _yaml_values(source)
    elif extension == ENV_EXTENSION:
        candidates = _env_values(source)
    elif extension in SHELL_EXTENSIONS:
        candidates = _shell_values(source)
    else:
        candidates = _code_strings(source, known, go=extension in GO_EXTENSIONS)
    found: list[Observation] = []
    seen: set[tuple[int, str]] = set()
    for line, key, value in candidates:
        for model_id in known_ids_in(value, known, key):
            if (line, model_id) in seen:
                continue
            seen.add((line, model_id))
            found.append(
                Observation(
                    kind=ObservationKind.MODEL_REFERENCE,
                    location=SourceLocation(
                        path=relative_path,
                        evidence_type=EvidenceType.TEXT_MATCH,
                        detected_value=model_id,
                        line_start=line,
                        line_end=line,
                        config_key=key,
                    ),
                    provider_id=PROVIDER_AZURE if is_azure_setting(key) else None,
                )
            )
    return sort_observations(_without_unsupported_short_ids(found))


def is_model_setting(key: str | None) -> bool:
    """Whether a key is exactly a model setting, such as ``model`` or ``modelId``."""
    return _snake(key) in MODEL_SETTING_KEYS


def is_azure_setting(key: str | None) -> bool:
    """Whether a key names an Azure deployment, such as ``AZURE_OPENAI_DEPLOYMENT``."""
    name = _snake(key)
    return "azure" in name and "deployment" in name


def _snake(key: str | None) -> str:
    if key is None:
        return ""
    return _CAMEL_HUMP.sub("_", key.rsplit(".", 1)[-1].lstrip("-")).replace("-", "_").lower()


def is_plain_word(model_id: str) -> bool:
    """Whether an id such as ``ada`` is also an everyday word."""
    return _DISTINCTIVE.search(model_id) is None


def is_short_id(model_id: str) -> bool:
    """Whether an id is as short as ``o3``, which is also ozone."""
    return len(model_id) <= _MAX_SHORT_ID_CHARS


def _without_unsupported_short_ids(found: list[Observation]) -> list[Observation]:
    """Drop short ids that neither a model key nor a longer id in the file supports."""

    def supported(item: Observation) -> bool:
        key = item.location.config_key or ""
        return not is_short_id(item.location.detected_value) or "model" in key.lower()

    return found if any(map(supported, found)) else []


def known_ids_in(value: str, known: KnownModelId, key: str | None = None) -> tuple[str, ...]:
    """Catalog ids in one string value. Prose that merely mentions an id is ignored.

    A plain word such as ``ada`` counts only as the value of a model setting.
    """
    found = _exact_ids_in(value, known)
    if not found or is_model_setting(key):
        return found
    return tuple(item for item in found if not is_plain_word(item))


def _exact_ids_in(value: str, known: KnownModelId) -> tuple[str, ...]:
    if len(value) > _MAX_VALUE_CHARS:
        return ()
    if known(value):
        return (value,)
    if "," not in value and "\n" not in value:
        return ()
    parts = [part.strip().strip("\"'") for part in re.split(r"[,\n]", value)]
    parts = [part for part in parts if part]
    if any(any(char.isspace() for char in part) for part in parts):
        return ()
    return tuple(dict.fromkeys(part for part in parts if known(part)))


def names_a_model(key: str, *, inherited: bool) -> bool:
    """Whether values under a JSON/TOML key are model settings, not text about one."""
    lowered = key.lower()
    if any(word in lowered for word in ("placeholder", "example", "description", "label")):
        return False
    return inherited or "model" in lowered


def _lines(source: str) -> Iterator[tuple[int, str]]:
    for number, line in enumerate(source.split("\n"), start=1):
        if len(line) <= _MAX_LINE_CHARS:
            yield number, line.rstrip("\r")


def _code_strings(
    source: str, known: KnownModelId, *, go: bool
) -> Iterator[tuple[int, str | None, str]]:
    """String literals outside comments, excluding comparisons and mapping keys."""
    backtick = _BACKTICK_GO if go else _BACKTICK_JS
    position = 0
    line = 1
    counted = 0
    while (start := _CODE_START.search(source, position)) is not None:
        pattern = backtick if start.group() == "`" else _CODE_TOKEN
        token = pattern.match(source, start.start())
        if token is None:  # pragma: no cover - every start has a matching token
            position = start.end()
            continue
        position = token.end()
        text = token.group()
        # The context patterns below are costlier, so look up the value first.
        if text[0] == "/" or not _exact_ids_in(text[1:-1], known):
            continue
        line += source.count("\n", counted, token.start())
        counted = token.start()
        before = source[max(0, token.start() - _KEY_WINDOW) : token.start()]
        if _COMPARISON_BEFORE.search(before):
            continue
        after = source[token.end() : token.end() + 16].lstrip()
        if after.startswith((":", "==", "!=")) and not before.rstrip().endswith("?"):
            continue
        key = _KEY_BEFORE.search(before)
        yield line, None if key is None else key.group(1), text[1:-1]


def _env_values(source: str) -> Iterator[tuple[int, str | None, str]]:
    for number, line in _lines(source):
        match = _ENV_LINE.match(line)
        if match is not None:
            yield number, match.group(1), _scalar(match.group(2))


def _yaml_values(source: str) -> Iterator[tuple[int, str | None, str]]:
    for number, line in _lines(source):
        text = line.strip()
        while text.startswith("- "):
            text = text[2:].lstrip()
        if not text or text[0] == "#":
            continue
        key: str | None = None
        match = _YAML_KEY.match(text)
        if match is not None:
            key = match.group(1).strip("\"'").strip()
            text = (match.group(2) or "").strip()
        for fallback in _actions_fallbacks(text):
            yield number, key, fallback
        if text[:1] in {"[", "{"}:
            for part in text.split(" #", 1)[0].strip("[]{} ").split(","):
                name, separator, rest = part.partition(": ")
                yield (
                    number,
                    name.strip("\"' ") if separator else key,
                    _scalar(rest if separator else part),
                )
            continue
        yield number, key, _scalar(text)


def _actions_fallbacks(text: str) -> Iterator[str]:
    """Quoted values after ``||`` inside ``${{ }}``, which GitHub uses as defaults."""
    position = 0
    while (start := text.find("${{", position)) >= 0:
        end = text.find("}}", start)
        if end < 0 or " #" in text[position:start]:
            return
        for match in _ACTIONS_STRING.finditer(text[start + 3 : end]):
            if match["or"] and not match["compared"]:
                yield match["value"]
        position = end + 2


def _shell_values(source: str) -> Iterator[tuple[int, str | None, str]]:
    """Shell words and one-word quoted strings. Quoted prose is skipped."""
    for number, line in _lines(source):
        if line.lstrip().startswith("#") or _SHELL_SKIP.search(line):
            continue
        for match in _SHELL_JSON_MODEL.finditer(line):
            yield number, "model", match.group(1)
        unquoted = _SHELL_QUOTED.sub(_keep_one_word, line)
        previous: str | None = None
        for match in _SHELL_WORD.finditer(unquoted.split(" #", 1)[0]):
            # `${MODEL:-gpt-x}` leaves `MODEL:-gpt-x` once braces are delimiters.
            name, separator, default = match.group().rpartition(":-")
            key = name if separator else previous
            named = is_model_setting(key) or is_azure_setting(key)
            yield number, key if named else None, default
            previous = match.group()


def _keep_one_word(match: re.Match[str]) -> str:
    text = match.group()
    return "''" if any(char.isspace() for char in text) else text


def _scalar(raw: str) -> str:
    """Unquote one YAML/dotenv value and drop a trailing comment."""
    text = raw.strip()
    if text[:1] in {'"', "'"}:
        end = text.find(text[0], 1)
        return text[1:end] if end > 0 else ""
    return text.split(" #", 1)[0].strip()
