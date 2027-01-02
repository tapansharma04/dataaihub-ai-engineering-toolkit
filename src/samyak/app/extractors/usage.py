"""Say how Python source uses a model id, from the syntax tree alone.

The classifier climbs from a string (or a resolved constant name) to its statement.
It answers only for shapes it recognizes; everything else is ``Usage.OTHER``.
"""

from __future__ import annotations

import ast
import re
from pathlib import PurePosixPath

from samyak.app.models import Usage

_HUMP = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_LEADING_WORD = re.compile(r"[a-z]+")

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_MIGRATION_DIRS = frozenset({"migrations", "alembic"})
_TOKENIZER = re.compile(r"tokeniz|tiktoken|encoding")
# A bare function such as `count_tokens(...)`. Unlike `client.messages.count_tokens(...)`
# it is usually local, but that is not certain.
_COUNTS_TOKENS = re.compile(r"(?:count|num|estimate)_(?:\w+_)?tokens")
# Functions that read or reshape a model name instead of calling the model.
_HELPER = re.compile(r"_*(?:to|is|has|supports|format|convert|parse|validate|check)_")
_TEXT_WORDS = frozenset(
    {"description", "desc", "example", "examples", "help", "hint", "placeholder", "title", "label"}
)
_TEXT_NAMES = frozenset({"json_schema_extra", "schema_extra", "__doc__"})
_MODEL_WORDS = frozenset({"llm", "lm", "engine"})
# Constructors of records that describe a model rather than use one.
_DESCRIBES_MODEL = re.compile(
    r"(?:info|spec|pric(?:e|es|ing)|costs?|card|entry|metadata|option|choice|limits?"
    r"|capabilit(?:y|ies)|profile|definition)$",
    re.IGNORECASE,
)
# Calls whose first positional argument is the model to use, such as
# `GenerativeModel("x")`, `llm_factory("x")` and `openai_complete("x", prompt)`.
_MODEL_FIRST = re.compile(
    r"GenerativeModel|LM|LLM|Chat(?:OpenAI|Anthropic|GoogleGenerativeAI)"
    r"|init_chat_model|(?:llm|model)_factory|(?:get|create|make|build)_llm"
    r"|(?:\w+_)?(?:complete|completion)(?:_\w+)?"
)
# Agent frameworks such as Agno name the model with `id=`.
_MODEL_BY_ID = re.compile(r"\w*(?:Chat|Responses|LLM)|Claude|Gemini")
_FIELD_CALLS = frozenset({"Field", "field", "PrivateAttr", "Option", "Argument"})
_DEFAULT_KEYWORDS = frozenset({"default", "default_factory", "default_value"})
# `settings.get("model", "x")`, `getattr(self, "model", "x")`, `env("MODEL", "x")`
_LOOKUP_CALL = re.compile(r"get|env|pop|default|config|setting", re.IGNORECASE)
_PAYLOAD_KEYS = frozenset({"messages", "input", "prompt", "contents"})
_CONFIG_NAME = re.compile(r"config|json|body|payload|params|kwargs|settings|options|llm|model")


def _words(name: str) -> list[str]:
    return [word for word in _HUMP.sub("_", name).replace("-", "_").lower().split("_") if word]


def _is_text(name: str) -> bool:
    words = _words(name)
    return (
        name in _TEXT_NAMES
        or bool(words)
        and (words[-1] in _TEXT_WORDS or words[0] in {"example", "examples"})
    )


def _is_tokenizer(name: str) -> bool:
    return _TOKENIZER.search(name.lower()) is not None


def _names_model(name: str) -> bool:
    return any(word.startswith("model") or word in _MODEL_WORDS for word in _words(name))


def constant_usage(name: str, model_id: str) -> Usage:
    """Usage of ``name = "model-id"``, judged from the name."""
    if _is_text(name):
        return Usage.OTHER
    if _is_tokenizer(name):
        return Usage.TOKENIZER
    words = _words(name)
    if "default" in words or _names_model(name):
        return Usage.DEFAULT
    family = _LEADING_WORD.match(model_id.rpartition("/")[2].rpartition(":")[2])
    if family is not None and any(word.startswith(family.group()) for word in words):
        # `GPT_4O = "gpt-4o"` names one choice; it does not choose it.
        return Usage.OPTION
    return Usage.OTHER


class UsageClassifier:
    """Classify expression nodes of one parsed file."""

    def __init__(self, relative_path: str, tree: ast.AST) -> None:
        self._is_migration = not _MIGRATION_DIRS.isdisjoint(
            PurePosixPath(relative_path.lower()).parts
        )
        self._parents: dict[int, ast.AST] = {}
        if not self._is_migration:
            for parent in ast.walk(tree):
                for child in ast.iter_child_nodes(parent):
                    self._parents[id(child)] = parent

    def classify(self, node: ast.expr, model_id: str) -> tuple[Usage, str | None]:
        """The usage of ``node``, and the setting or parameter it is given to, if named."""
        if self._is_migration:
            return Usage.OTHER, None
        found: Usage | None = None
        setting: str | None = None
        # Inside `{"model": ...}`, whose meaning depends on where the mapping goes.
        in_mapping = False
        child: ast.AST = node
        while (parent := self._parents.get(id(child))) is not None:
            if found is Usage.CALL:
                break
            name: str | None = None
            step: Usage | None = None
            if isinstance(parent, ast.keyword):
                call = self._parents[id(parent)]
                if not isinstance(call, ast.Call):
                    return found or Usage.OTHER, setting
                symbol = call_symbol(call.func) or ""
                name = parent.arg
                if name in _DEFAULT_KEYWORDS:
                    # `add_argument("--model", default=...)` names the setting first.
                    name = _string(call.args[0]) if call.args else None
                    step = Usage.DEFAULT
                elif symbol == "dict" and name is not None:
                    step, in_mapping = self._mapping_step(
                        name, {item.arg for item in call.keywords}, in_mapping
                    )
                elif in_mapping:
                    wanted = name is None or _CONFIG_NAME.search(name) is not None
                    step = Usage.CALL if wanted else Usage.OTHER
                elif name is not None and (
                    _names_model(name) or name == "id" and _MODEL_BY_ID.fullmatch(symbol)
                ):
                    step = _call_step(call.func, symbol)
                else:
                    step = Usage.OTHER
                if _is_tokenizer(symbol) and parent.arg not in _DEFAULT_KEYWORDS:
                    return Usage.TOKENIZER, name
                parent = call
            elif isinstance(parent, ast.Call):
                if child is parent.func:
                    return found or Usage.OTHER, setting
                symbol = call_symbol(parent.func) or ""
                if _is_tokenizer(symbol):
                    return Usage.TOKENIZER, setting
                if symbol not in {"str", "cast"}:
                    name, step = _positional_step(parent, child, symbol)
            elif isinstance(parent, ast.Dict):
                key = _mapping_key(parent, child)
                if key is None:
                    step = Usage.OPTION
                else:
                    name = key
                    siblings = {None if item is None else _string(item) for item in parent.keys}
                    step, in_mapping = self._mapping_step(key, siblings, in_mapping)
            elif isinstance(parent, ast.List | ast.Tuple | ast.Set):
                step = Usage.OPTION
            elif isinstance(parent, ast.BoolOp):
                if isinstance(parent.op, ast.Or) and child is not parent.values[0]:
                    step = Usage.DEFAULT
            elif isinstance(parent, ast.IfExp):
                if child is parent.test:
                    return found or Usage.OTHER, setting
                if _falls_back(parent, child):
                    step = Usage.DEFAULT
            elif isinstance(parent, ast.arguments):
                name = _parameter_of(parent, child)
                step = Usage.DEFAULT
                function = self._parents.get(id(parent))
                if name is not None and isinstance(function, _FUNCTIONS):
                    counted = self._token_counting(function, name)
                    if counted is not None:
                        return counted, name
            elif isinstance(parent, ast.stmt):
                name, step = self._statement_step(parent, child, model_id, in_mapping)
            elif not isinstance(parent, ast.Lambda | ast.Await | ast.NamedExpr):
                return found or Usage.OTHER, setting
            if name is not None:
                setting = setting or name
                if _is_text(name):
                    return Usage.OTHER, setting
                if _is_tokenizer(name) and step is not Usage.CALL:
                    return Usage.TOKENIZER, setting
            found = found or step
            if isinstance(parent, ast.stmt | ast.arguments):
                break
            child = parent
        return found or Usage.OTHER, setting

    @staticmethod
    def _mapping_step(
        key: str, siblings: set[str | None], in_mapping: bool
    ) -> tuple[Usage | None, bool]:
        if in_mapping:
            return (None, True) if _CONFIG_NAME.search(key.lower()) else (Usage.OPTION, True)
        if not _names_model(key):
            return Usage.OPTION, False
        return (Usage.CALL if siblings & _PAYLOAD_KEYS else None), True

    def _statement_step(
        self, statement: ast.stmt, child: ast.AST, model_id: str, in_mapping: bool
    ) -> tuple[str | None, Usage | None]:
        if isinstance(statement, ast.Return):
            function = self._enclosing(statement, _FUNCTIONS)
            name = getattr(function, "name", "")
            return None, Usage.DEFAULT if "default" in _words(name) else Usage.OTHER
        if isinstance(statement, ast.Assign):
            target = statement.targets[0]
        elif isinstance(statement, ast.AnnAssign):
            target = statement.target
        else:
            return None, Usage.OTHER
        if child is not statement.value:
            return None, Usage.OTHER
        name = _target_name(target)
        if name is None:
            return None, Usage.OTHER
        if in_mapping:
            return name, Usage.DEFAULT if "default" in _words(name) else Usage.OTHER
        owner = self._parents.get(id(statement))
        usage = constant_usage(name, model_id)
        if isinstance(owner, ast.ClassDef):
            if any((call_symbol(base) or "").endswith("Enum") for base in owner.bases):
                return name, Usage.OPTION
            if _is_tokenizer(owner.name):
                return name, Usage.TOKENIZER
            if usage is Usage.OTHER and isinstance(statement, ast.AnnAssign):
                return name, Usage.DEFAULT
        elif usage is Usage.DEFAULT:
            if self._renames(statement, target):
                return name, Usage.OTHER
            function = self._enclosing(statement, _FUNCTIONS)
            if isinstance(target, ast.Name) and isinstance(function, _FUNCTIONS):
                usage = self._token_counting(function, name) or usage
        return name, usage

    def _renames(self, statement: ast.stmt, target: ast.expr) -> bool:
        """Whether the assignment normalizes a model already given.

        ``if "gpt-4o" in model: model = "gpt-4o"`` maps one name to another, while
        ``if model is None: model = "gpt-4o"`` is a default.
        """
        wanted = ast.dump(target).replace("Store()", "Load()")
        node: ast.AST | None = self._parents.get(id(statement))
        while node is not None and not isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            if isinstance(node, ast.If):
                for item in ast.walk(node.test):
                    if (
                        isinstance(item, ast.Compare | ast.Call)
                        and not _is_none_check(item)
                        and any(ast.dump(inner) == wanted for inner in ast.walk(item))
                    ):
                        return True
            node = self._parents.get(id(node))
        return False

    def _token_counting(
        self, function: ast.FunctionDef | ast.AsyncFunctionDef, name: str
    ) -> Usage | None:
        """Usage of a parameter or local that only ever reaches token counting, if so.

        Local tokenizers are ``tokenizer``. A helper that merely sounds like one is
        ``other``, because it could still ask the provider to count.
        """
        owner = self._parents.get(id(function))
        if isinstance(owner, ast.ClassDef) and _is_tokenizer(owner.name):
            return Usage.TOKENIZER
        found: set[Usage | None] = set()
        for item in ast.walk(function):
            if not (
                isinstance(item, ast.Name) and item.id == name and isinstance(item.ctx, ast.Load)
            ):
                continue
            parent = self._parents.get(id(item))
            if isinstance(parent, ast.Attribute) and parent.attr in {"lower", "strip"}:
                continue
            if isinstance(parent, ast.keyword):
                parent = self._parents.get(id(parent))
            if not isinstance(parent, ast.Call):
                return None
            symbol = call_symbol(parent.func) or ""
            if _is_tokenizer(symbol):
                found.add(Usage.TOKENIZER)
            elif isinstance(parent.func, ast.Name) and _COUNTS_TOKENS.search(symbol):
                found.add(Usage.OTHER)
            else:
                return None
        if not found:
            return None
        return Usage.OTHER if Usage.OTHER in found else Usage.TOKENIZER

    def in_azure_scope(self, node: ast.AST) -> bool:
        """Whether the node is inside a call, function, or class named after Azure."""
        item: ast.AST | None = node
        while item is not None:
            name = ""
            if isinstance(item, ast.Call):
                name = call_symbol(item.func) or ""
            elif isinstance(item, (*_FUNCTIONS, ast.ClassDef)):
                name = item.name
            if "azure" in name.lower():
                return True
            item = self._parents.get(id(item))
        return False

    def _enclosing(self, node: ast.AST, kinds: tuple[type[ast.AST], ...]) -> ast.AST | None:
        parent = self._parents.get(id(node))
        while parent is not None and not isinstance(parent, kinds):
            parent = self._parents.get(id(parent))
        return parent


def call_symbol(func: ast.expr) -> str | None:
    """The last part of a name or attribute chain: ``create`` for ``client.create``."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _call_step(func: ast.expr, symbol: str) -> Usage:
    """Usage of ``model="..."`` given to a call."""
    if _DESCRIBES_MODEL.search(symbol):
        return Usage.OPTION
    if _HELPER.match(symbol) or isinstance(func, ast.Name) and _COUNTS_TOKENS.search(symbol):
        return Usage.OTHER
    return Usage.CALL


def _positional_step(
    call: ast.Call, child: ast.AST, symbol: str
) -> tuple[str | None, Usage | None]:
    index = next((number for number, item in enumerate(call.args) if item is child), 0)
    if index == 0:
        if _MODEL_FIRST.fullmatch(symbol):
            return None, Usage.CALL
        return None, Usage.DEFAULT if symbol in _FIELD_CALLS else Usage.OTHER
    key = _string(call.args[index - 1])
    if key is None or _LOOKUP_CALL.search(symbol) is None:
        return None, Usage.OTHER
    if symbol in {"getenv", "getenvb"} or _names_model(key) or "default" in _words(key):
        return key, Usage.DEFAULT
    # `judge_model = config.get("judge", "x")` is decided by the name it is assigned to.
    return key, None


def _mapping_key(mapping: ast.Dict, child: ast.AST) -> str | None:
    for key, value in zip(mapping.keys, mapping.values, strict=True):
        if value is child:
            return None if key is None else _string(key)
    return None


def _parameter_of(arguments: ast.arguments, default: ast.AST) -> str | None:
    positional = [*arguments.posonlyargs, *arguments.args]
    pairs = zip(reversed(positional), reversed(arguments.defaults), strict=False)
    for argument, value in (*pairs, *zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)):
        if value is default:
            return argument.arg
    return None


def _falls_back(choice: ast.IfExp, child: ast.AST) -> bool:
    """Whether ``child`` is used when the other branch's own value is missing."""
    other = choice.body if child is choice.orelse else choice.orelse
    if not isinstance(other, ast.Name | ast.Attribute):
        return False
    wanted = ast.dump(other)
    return any(ast.dump(item) == wanted for item in ast.walk(choice.test))


def _is_none_check(node: ast.Compare | ast.Call) -> bool:
    return isinstance(node, ast.Compare) and all(
        isinstance(item, ast.Constant) and not item.value for item in node.comparators
    )


def _target_name(target: ast.expr) -> str | None:
    if isinstance(target, ast.Subscript):
        return _string(target.slice)
    return call_symbol(target)


def _string(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None
