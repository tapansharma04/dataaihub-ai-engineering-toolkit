"""Python AST extractor (stdlib ``ast`` only).

Direct string literals in model-shaped slots become bound model references.
Level 1 same-file string constants may bind a Name to a model id.
Other non-literal slots become AI operations with unresolved or dynamic identity.
No execution, imports, or cross-file lookup.
"""

from __future__ import annotations

import ast
import re
from dataclasses import replace
from functools import cached_property
from urllib.parse import urlparse

from samyak.app.extractors.constant_bindings import (
    ConstantBindingTable,
    collect_constant_bindings,
)
from samyak.app.extractors.text_scan import (
    PROVIDER_AZURE,
    KnownModelId,
    is_azure_setting,
    is_short_id,
    known_ids_in,
)
from samyak.app.extractors.usage import UsageClassifier, call_symbol, constant_usage
from samyak.app.models import (
    ACTIVE_USAGES,
    AiOperationKind,
    ApplicationIdentityState,
    EvidenceType,
    ResolutionMethod,
    SourceLocation,
    UnboundReason,
    Usage,
)
from samyak.app.observations import Observation, ObservationKind, sort_observations

MODEL_SLOT_KEYS = frozenset({"model", "model_id", "model_name"})
MODEL_KWARG_NAMES = frozenset({"model", "model_id"})
PROVIDER_OPENAI = "openai"
PROVIDER_ANTHROPIC = "anthropic"
PROVIDER_NVIDIA = "nvidia"
_NVIDIA_API_HOST = "integrate.api.nvidia.com"
_OPENAI_CLIENT_NAMES = frozenset({"OpenAI", "AsyncOpenAI", "ChatOpenAI", "OpenAIEmbeddings"})
_AZURE_CLIENT_NAMES = frozenset(
    {"AzureOpenAI", "AsyncAzureOpenAI", "AzureChatOpenAI", "AzureOpenAIEmbeddings"}
)
_AZURE_CALL = "<azure client>"
_BASE_URL_KWARGS = frozenset({"base_url", "openai_api_base"})
_MAX_EXPRESSION_CHARS = 160
_ID_WORD = re.compile(r"[\w./:@-]+")
_GETENV_NAMES = frozenset({"getenv", "getenvb"})


def extract_python_observations(
    relative_path: str, source: str, known: KnownModelId | None = None
) -> tuple[Observation, ...]:
    """Parse ``source`` as Python and return model/import observations.

    With ``known``, other string literals that are exactly a catalog id are
    included too, e.g. ``Model("gpt-x")``, lists, and default values.
    """
    tree = ast.parse(source, filename=relative_path)
    visitor = _Extractor(relative_path, tree)
    visitor.visit(tree)
    if known is not None and mentions_known_id(source, known):
        visitor.add_known_strings(tree, known)
    return visitor.finish()


class _Extractor(ast.NodeVisitor):
    def __init__(self, relative_path: str, tree: ast.AST) -> None:
        self._path = relative_path
        self._tree = tree
        self._observations: list[Observation] = []
        self._imported_providers: set[str] = set()
        self._openai_client_providers: set[str] = set()
        # Dotted variable name -> whether each client assigned to it is an Azure one.
        self._client_names: dict[str, set[bool]] = {}
        # Positions of values given to an Azure client or an `azure_deployment` setting.
        self._azure_values: set[tuple[int, int]] = set()
        # Model slots of calls on a variable, decided once every client is known.
        self._receivers: dict[int, str] = {}

    @cached_property
    def _bindings(self) -> ConstantBindingTable:
        """Built on first use: it needs its own tree walk, and most files never ask."""
        return collect_constant_bindings(self._path, self._tree)

    @cached_property
    def _usages(self) -> UsageClassifier:
        """Built on first use, like the bindings."""
        return UsageClassifier(self._path, self._tree)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            provider = _provider_from_module(alias.name)
            if provider is None:
                continue
            self._imported_providers.add(provider)
            self._observations.append(_import_observation(self._path, node, provider, alias.name))
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if not node.module:
            self.generic_visit(node)
            return
        provider = _provider_from_module(node.module)
        if provider is not None:
            self._imported_providers.add(provider)
            self._observations.append(_import_observation(self._path, node, provider, node.module))
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._record_client(target, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._record_client(node.target, node.value)
        self.generic_visit(node)

    def visit_withitem(self, node: ast.withitem) -> None:
        if node.optional_vars is not None:
            self._record_client(node.optional_vars, node.context_expr)
        self.generic_visit(node)

    def _record_client(self, target: ast.expr, value: ast.expr) -> None:
        if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple):
            if len(target.elts) == len(value.elts):
                for inner, item in zip(target.elts, value.elts, strict=True):
                    self._record_client(inner, item)
            return
        name = _dotted_name(target)
        if name is None:
            return
        if is_azure_setting(name):
            self._mark_azure(value)
        if isinstance(value, ast.Call):
            is_azure = call_symbol(value.func) in _AZURE_CLIENT_NAMES
            self._client_names.setdefault(name, set()).add(is_azure)

    def _mark_azure(self, value: ast.expr) -> None:
        for item in ast.walk(value):
            if isinstance(item, ast.Constant):
                self._azure_values.add((item.lineno, item.col_offset))

    def visit_Call(self, node: ast.Call) -> None:
        if _is_dict_constructor(node.func):
            for keyword in node.keywords:
                if keyword.arg is None:
                    continue
                self._emit_dict_slot(keyword.arg, keyword.value)
            self.generic_visit(node)
            return
        symbol = call_symbol(node.func)
        if symbol in _AZURE_CLIENT_NAMES:
            self._openai_client_providers.add(PROVIDER_AZURE)
            for argument in (*node.args, *(item.value for item in node.keywords)):
                self._mark_azure(argument)
        if symbol in _OPENAI_CLIENT_NAMES:
            self._openai_client_providers.add(self._openai_client_provider(node))
        receiver = _dotted_name(node.func)
        for keyword in node.keywords:
            if keyword.arg is not None and is_azure_setting(keyword.arg):
                self._mark_azure(keyword.value)
            if keyword.arg not in MODEL_KWARG_NAMES:
                continue
            if symbol in _AZURE_CLIENT_NAMES:
                self._receivers[len(self._observations)] = _AZURE_CALL
            elif receiver is not None:
                self._receivers[len(self._observations)] = receiver
            self._emit_call_slot(keyword.arg, keyword.value, symbol)
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        for key_node, value_node in zip(node.keys, node.values, strict=True):
            if key_node is None:
                continue
            key = _string_constant(key_node)
            if key is None:
                continue
            if is_azure_setting(key):
                self._mark_azure(value_node)
            self._emit_dict_slot(key, value_node)
        self.generic_visit(node)

    def _openai_client_provider(self, node: ast.Call) -> str:
        """Serving provider of one OpenAI-compatible client, from its base URL."""
        for keyword in node.keywords:
            if keyword.arg not in _BASE_URL_KWARGS:
                continue
            url = _string_constant(keyword.value)
            if url is None and isinstance(keyword.value, ast.Name):
                binding = self._bindings.resolve(keyword.value.id)
                url = None if binding is None else binding.value
            if url is not None and _is_nvidia_url(url):
                return PROVIDER_NVIDIA
        return PROVIDER_OPENAI

    def _serving_provider(self) -> str | None:
        """The one provider this file's model ids belong to, if established.

        NVIDIA and Azure are normally called through the OpenAI SDK. When a file
        has clients for more than one service, no provider is attached. An Azure
        client only speaks for the ids passed to it, so it settles nothing here.
        """
        if PROVIDER_AZURE in self._openai_client_providers:
            return None
        providers = set(self._imported_providers)
        if PROVIDER_NVIDIA in self._openai_client_providers:
            providers.discard(PROVIDER_OPENAI)
            providers |= self._openai_client_providers
        return next(iter(providers)) if len(providers) == 1 else None

    def _emit_call_slot(self, key: str, value_node: ast.expr, symbol: str | None) -> None:
        literal = _string_constant(value_node)
        if literal is not None:
            usage, setting = self._usages.classify(value_node, literal)
            self._observations.append(
                Observation(
                    kind=ObservationKind.MODEL_REFERENCE,
                    location=SourceLocation(
                        path=self._path,
                        evidence_type=EvidenceType.PYTHON_KEYWORD,
                        detected_value=literal,
                        line_start=value_node.lineno,
                        line_end=_end_lineno(value_node),
                        symbol=symbol,
                        config_key=key,
                    ),
                    usage=usage,
                    setting=setting,
                    in_azure_scope=self._usages.in_azure_scope(value_node),
                )
            )
            return
        if self._emit_resolved_name(
            key, value_node, evidence_type=EvidenceType.PYTHON_KEYWORD, symbol=symbol
        ):
            return
        identity, reason, expression = _unbound_slot(value_node)
        self._observations.append(
            Observation(
                kind=ObservationKind.AI_OPERATION,
                location=SourceLocation(
                    path=self._path,
                    evidence_type=EvidenceType.PYTHON_KEYWORD,
                    detected_value="",
                    line_start=value_node.lineno,
                    line_end=_end_lineno(value_node),
                    symbol=symbol,
                    config_key=key,
                ),
                identity_state=identity,
                unbound_reason=reason,
                expression=expression,
                operation_kind=AiOperationKind.MODEL_INFERENCE,
            )
        )

    def _emit_dict_slot(self, key: str, value_node: ast.expr) -> None:
        if key not in MODEL_SLOT_KEYS:
            return
        literal = _string_constant(value_node)
        if literal is not None:
            usage, setting = self._usages.classify(value_node, literal)
            self._observations.append(
                Observation(
                    kind=ObservationKind.MODEL_REFERENCE,
                    location=SourceLocation(
                        path=self._path,
                        evidence_type=EvidenceType.PYTHON_LITERAL,
                        detected_value=literal,
                        line_start=value_node.lineno,
                        line_end=_end_lineno(value_node),
                        config_key=key,
                    ),
                    usage=usage,
                    setting=setting,
                    in_azure_scope=self._usages.in_azure_scope(value_node),
                )
            )
            return
        if self._emit_resolved_name(
            key, value_node, evidence_type=EvidenceType.PYTHON_LITERAL, symbol=None
        ):
            return
        identity, reason, expression = _unbound_slot(value_node)
        self._observations.append(
            Observation(
                kind=ObservationKind.AI_OPERATION,
                location=SourceLocation(
                    path=self._path,
                    evidence_type=EvidenceType.PYTHON_LITERAL,
                    detected_value="",
                    line_start=value_node.lineno,
                    line_end=_end_lineno(value_node),
                    config_key=key,
                ),
                identity_state=identity,
                unbound_reason=reason,
                expression=expression,
                operation_kind=AiOperationKind.MODEL_INFERENCE,
            )
        )

    def _emit_resolved_name(
        self,
        key: str,
        value_node: ast.expr,
        *,
        evidence_type: EvidenceType,
        symbol: str | None,
    ) -> bool:
        if not isinstance(value_node, ast.Name):
            return False
        binding = self._bindings.resolve(value_node.id)
        if binding is None:
            return False
        usage, setting = self._usages.classify(value_node, binding.value)
        if usage in {Usage.OPTION, Usage.OTHER}:
            # The constant can still be a default, wherever else it is listed.
            usage = constant_usage(binding.name, binding.value)
        self._observations.append(
            Observation(
                kind=ObservationKind.MODEL_REFERENCE,
                location=SourceLocation(
                    path=self._path,
                    evidence_type=evidence_type,
                    detected_value=binding.value,
                    line_start=value_node.lineno,
                    line_end=_end_lineno(value_node),
                    symbol=symbol,
                    config_key=key,
                ),
                expression=value_node.id,
                resolution_method=ResolutionMethod.SAME_FILE_CONSTANT,
                resolution_source=binding.location,
                usage=usage,
                setting=setting,
            )
        )
        return True

    def add_known_strings(self, tree: ast.AST, known: KnownModelId) -> None:
        """Add exact catalog ids that are not already covered by a model slot."""
        covered: set[tuple[int | None, str]] = set()
        for item in self._observations:
            for location in (item.location, item.resolution_source):
                if location is not None:
                    covered.add((location.line_start, location.detected_value))
        strings = _StringCollector()
        strings.visit(tree)
        # An id such as "o3" is also ozone. It needs a variable named after a model,
        # a provider import, or a longer id in the same file to count as one.
        supported = bool(self._imported_providers)
        short: list[Observation] = []
        matches: list[tuple[ast.Constant, str | None, str, Usage, str | None]] = []
        for node, value in strings.found:
            key = strings.settings.get(id(node))
            model_ids = known_ids_in(value, known, key)
            for model_id in model_ids:
                usage, setting = self._usages.classify(node, model_id)
                if len(model_ids) > 1 and usage in ACTIVE_USAGES:
                    usage = Usage.OPTION
                matches.append((node, key, model_id, usage, setting))
        # One line can hold an id twice, e.g. as a tokenizer name and as a default.
        matches.sort(key=lambda item: item[3] not in ACTIVE_USAGES)
        for node, key, model_id, usage, setting in matches:
            if (node.lineno, model_id) in covered:
                continue
            covered.add((node.lineno, model_id))
            unsure = key is None and is_short_id(model_id)
            supported = supported or not unsure
            (short if unsure else self._observations).append(
                Observation(
                    kind=ObservationKind.MODEL_REFERENCE,
                    location=SourceLocation(
                        path=self._path,
                        evidence_type=EvidenceType.PYTHON_LITERAL,
                        detected_value=model_id,
                        line_start=node.lineno,
                        line_end=_end_lineno(node),
                    ),
                    provider_id=(
                        PROVIDER_AZURE
                        if (node.lineno, node.col_offset) in self._azure_values
                        else None
                    ),
                    usage=usage,
                    setting=setting,
                    in_azure_scope=self._usages.in_azure_scope(node),
                )
            )

        if supported or any(
            item.kind is ObservationKind.MODEL_REFERENCE for item in self._observations
        ):
            self._observations.extend(short)

    def finish(self) -> tuple[Observation, ...]:
        unique_provider = self._serving_provider()
        calls_azure = PROVIDER_AZURE in self._openai_client_providers
        attached: list[Observation] = []
        for index, item in enumerate(self._observations):
            if item.provider_id is None and self._is_azure_receiver(self._receivers.get(index)):
                attached.append(replace(item, provider_id=PROVIDER_AZURE))
                continue
            if (
                calls_azure
                and item.kind is ObservationKind.MODEL_REFERENCE
                and item.provider_id is None
            ):
                attached.append(replace(item, possible_host=PROVIDER_AZURE))
                continue
            if (
                item.kind in {ObservationKind.MODEL_REFERENCE, ObservationKind.AI_OPERATION}
                and item.provider_id is None
                and unique_provider is not None
            ):
                attached.append(replace(item, provider_id=unique_provider))
                continue
            attached.append(item)
        return sort_observations(attached)

    def _is_azure_receiver(self, receiver: str | None) -> bool:
        """Whether a call is made on a variable that only ever holds Azure clients."""
        if receiver is None:
            return False
        if receiver == _AZURE_CALL:
            return True
        parts = receiver.split(".")
        for end in range(len(parts) - 1, 0, -1):
            kinds = self._client_names.get(".".join(parts[:end]))
            if kinds is not None:
                return kinds == {True}
        return False


def mentions_known_id(source: str, known: KnownModelId) -> bool:
    """Cheap text check that avoids another tree walk for most files."""
    return any(known(word.strip(".:/-")) for word in set(_ID_WORD.findall(source)))


class _StringCollector(ast.NodeVisitor):
    """String literals that could select a model.

    Skips docstrings, f-string fragments, comparisons, ``Literal[...]`` types,
    ``case`` patterns, and mapping keys: none of those sends a request.
    """

    def __init__(self) -> None:
        self.found: list[tuple[ast.Constant, str]] = []
        # Node id -> the name its value is assigned to, when that names a model.
        self.settings: dict[int, str] = {}

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            self.found.append((node, node.value))

    def _note_setting(self, name: str | None, value: ast.expr | None) -> None:
        """Cover ``model = "x"``, ``model="x"``, ``def f(model="x")`` and lists of these."""
        if name is None or value is None or "model" not in name.rsplit(".", 1)[-1].lower():
            return
        candidates = [value]
        if isinstance(value, ast.Call) and _is_environment_expression(value):
            candidates = value.args[1:]
        elif isinstance(value, ast.BoolOp):
            candidates = value.values
        elif isinstance(value, ast.List | ast.Tuple | ast.Set):
            candidates = value.elts
        for item in candidates:
            if isinstance(item, ast.Constant):
                self.settings[id(item)] = name

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._note_setting(_dotted_name(target), node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._note_setting(_dotted_name(node.target), node.value)
        self.generic_visit(node)

    def visit_keyword(self, node: ast.keyword) -> None:
        self._note_setting(node.arg, node.value)
        self.generic_visit(node)

    def visit_arguments(self, node: ast.arguments) -> None:
        positional = [*node.posonlyargs, *node.args]
        defaults = node.defaults
        if defaults:
            for argument, default in zip(positional[-len(defaults) :], defaults, strict=True):
                self._note_setting(argument.arg, default)
        for argument, kw_default in zip(node.kwonlyargs, node.kw_defaults, strict=True):
            self._note_setting(argument.arg, kw_default)
        self.generic_visit(node)

    def visit_Expr(self, node: ast.Expr) -> None:
        if not isinstance(node.value, ast.Constant):
            self.generic_visit(node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        return

    def visit_Compare(self, node: ast.Compare) -> None:
        for operand in (node.left, *node.comparators):
            if isinstance(operand, ast.Call):
                self.visit(operand)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in {"startswith", "endswith"}:
            return
        if _is_environment_expression(node):
            # The first argument is a variable name; only the default can be a model.
            for argument in node.args[1:]:
                self.visit(argument)
            return
        self.generic_visit(node)

    def visit_MatchValue(self, node: ast.MatchValue) -> None:
        return

    def visit_Subscript(self, node: ast.Subscript) -> None:
        # Covers `Literal["x"]` and lookups such as `prices["x"]`.
        self.visit(node.value)

    def visit_Dict(self, node: ast.Dict) -> None:
        for key, value in zip(node.keys, node.values, strict=True):
            self._note_setting(None if key is None else _string_constant(key), value)
            self.visit(value)


def _import_observation(path: str, node: ast.stmt, provider: str, detected: str) -> Observation:
    return Observation(
        kind=ObservationKind.PROVIDER_SDK_IMPORT,
        location=SourceLocation(
            path=path,
            evidence_type=EvidenceType.PYTHON_IMPORT,
            detected_value=detected,
            line_start=node.lineno,
            line_end=_end_lineno(node),
            symbol=provider,
        ),
        provider_id=provider,
    )


def _provider_from_module(name: str) -> str | None:
    if name == PROVIDER_OPENAI or name.startswith("openai."):
        return PROVIDER_OPENAI
    if name == PROVIDER_ANTHROPIC or name.startswith("anthropic."):
        return PROVIDER_ANTHROPIC
    if name == "langchain_nvidia_ai_endpoints" or name.startswith("langchain_nvidia_ai_endpoints."):
        return PROVIDER_NVIDIA
    return None


def _is_nvidia_url(url: str) -> bool:
    try:
        return urlparse(url).hostname == _NVIDIA_API_HOST
    except ValueError:
        return False


def _string_constant(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _unbound_slot(node: ast.expr) -> tuple[ApplicationIdentityState, UnboundReason, str]:
    identity, reason = _classify_unbound(node)
    return identity, reason, _expression_text(node)


def _classify_unbound(node: ast.expr) -> tuple[ApplicationIdentityState, UnboundReason]:
    if isinstance(node, ast.Name):
        return ApplicationIdentityState.UNRESOLVED, UnboundReason.NAME_NOT_BOUND
    if isinstance(node, ast.Attribute):
        return ApplicationIdentityState.UNRESOLVED, UnboundReason.UNRESOLVED_ATTRIBUTE
    if _is_environment_expression(node):
        return ApplicationIdentityState.DYNAMIC, UnboundReason.DYNAMIC_EXPRESSION
    if isinstance(node, ast.Call):
        return ApplicationIdentityState.DYNAMIC, UnboundReason.DYNAMIC_CALL
    if isinstance(node, ast.Subscript):
        return ApplicationIdentityState.DYNAMIC, UnboundReason.DYNAMIC_SUBSCRIPT
    if isinstance(node, ast.JoinedStr | ast.BinOp | ast.BoolOp | ast.IfExp | ast.Await):
        return ApplicationIdentityState.DYNAMIC, UnboundReason.DYNAMIC_EXPRESSION
    return ApplicationIdentityState.UNRESOLVED, UnboundReason.UNRESOLVED_EXPRESSION


def _is_environment_expression(node: ast.expr) -> bool:
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id in _GETENV_NAMES:
            return True
        if isinstance(func, ast.Attribute) and func.attr in _GETENV_NAMES:
            return True
        return (
            isinstance(func, ast.Attribute) and func.attr == "get" and _is_environ_name(func.value)
        )
    if isinstance(node, ast.Subscript):
        return _is_environ_name(node.value)
    return False


def _is_environ_name(node: ast.expr) -> bool:
    if isinstance(node, ast.Name) and node.id == "environ":
        return True
    return isinstance(node, ast.Attribute) and node.attr == "environ"


def _expression_text(node: ast.expr) -> str:
    try:
        text = ast.unparse(node)
    except (ValueError, RecursionError):
        text = node.__class__.__name__
    compact = " ".join(text.split())
    if len(compact) <= _MAX_EXPRESSION_CHARS:
        return compact
    return compact[: _MAX_EXPRESSION_CHARS - 3] + "..."


def _end_lineno(node: ast.AST) -> int:
    end = getattr(node, "end_lineno", None)
    if isinstance(end, int):
        return end
    lineno = getattr(node, "lineno", None)
    if isinstance(lineno, int):
        return lineno
    raise TypeError("AST node is missing lineno")


def _dotted_name(node: ast.expr) -> str | None:
    """``self.client`` for a name or attribute chain, else ``None``."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([node.id, *reversed(parts)])


def _is_dict_constructor(func: ast.expr) -> bool:
    return isinstance(func, ast.Name) and func.id == "dict"
