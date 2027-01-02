"""Usage labels: how Python source uses a model id."""

from __future__ import annotations

from pathlib import Path

import pytest

from helpers import make_project
from samyak.app.extractors.python_ast import extract_python_observations
from samyak.app.models import FINDING_MODEL_REFERENCE_RETIRED, Usage
from samyak.app.observations import ObservationKind
from samyak.app.pipeline import extract_application
from samyak.app.report import render_app_report
from samyak.cli import main
from samyak.model.facts import LifecycleState
from test_app_resolution import _known, _model, _save_catalog

KNOWN = frozenset({"gpt-4o", "gpt-4", "openai:gpt-4o", "gemini-2.5-flash"}).__contains__


def _usages(source: str, path: str = "pkg/mod.py") -> list[str | None]:
    return [
        None if item.usage is None else item.usage.value
        for item in extract_python_observations(path, source, KNOWN)
        if item.kind is ObservationKind.MODEL_REFERENCE
    ]


@pytest.mark.parametrize(
    "source",
    [
        'def judge(model="gpt-4o"): ...',
        'def judge(*, model: str = "gpt-4o"): ...',
        'class A:\n    model: str = "gpt-4o"',
        'class A:\n    id: str = "gpt-4o"',
        'class A:\n    DEFAULT_MODEL_ENGINE: ClassVar[str] = "gpt-4o"',
        'class A:\n    agent_model: str = Field(\n        default="openai:gpt-4o",\n    )',
        'class A:\n    model: str = Field("gpt-4o", description="The model")',
        'class A:\n    model: str = field(default_factory=lambda: "gpt-4o")',
        'DEFAULT_MODEL = "gpt-4o"',
        '_DEFAULT_JUDGE_MODEL = "gemini-2.5-flash"',
        'x = os.getenv("MODEL", "gpt-4o")',
        'x = os.environ.get("LLM", "gpt-4o")',
        'x = get_env_value("LLM_MODEL", "gpt-4o")',
        'x = kwargs.get("model", "gpt-4o")',
        'x = getattr(self, "model", "gpt-4o")',
        'judge_model = config.get("judge", "gpt-4o")',
        'run(model or "gpt-4o")',
        'client.create(model=model or "gpt-4o")',
        'x = model if model is not None else "gpt-4o"',
        'def f(model=None):\n    if model is None:\n        model = "gpt-4o"\n    ask(model)',
        'parser.add_argument("--model", default="gpt-4o", help="Model")',
        'def get_default_model():\n    return "gpt-4o"',
        'def f(config={"model": "gpt-4o"}): ...',
    ],
)
def test_defaults(source: str) -> None:
    assert _usages(source) == ["default"]


@pytest.mark.parametrize(
    "source",
    [
        'client.responses.create(model="gpt-4o")',
        'agent = Agent(llm_config={"model": "gpt-4o"})',
        'post(url, json={"model": "gpt-4o", "messages": []})',
        'genai.GenerativeModel("gemini-2.5-flash")',
        'llm = llm_factory("gpt-4o", client=client)',
        'openai_complete_if_cache("gpt-4o", prompt)',
        'self.model = OpenAIChat(id="gpt-4o")',
        'MODEL = "gpt-4o"\nclient.create(model=MODEL)',
    ],
)
def test_calls(source: str) -> None:
    assert _usages(source) == ["call"]


@pytest.mark.parametrize(
    "source",
    [
        'MODELS = ["gpt-4o"]',
        'DEFAULT_MODELS = ("gpt-4o",)',
        'NAMES = {"gpt-4o"}',
        'MODEL_BY_TIER = {"fast": "gpt-4o"}',
        'MODELS = [{"model": "gpt-4o", "price": 1}]',
        'class Model(StrEnum):\n    GPT_4O = "gpt-4o"',
        'GPT_4O = "gpt-4o"',
        'INFO = ModelInfo(model="gpt-4o")',
        'parser.add_argument("--model", choices=["gpt-4o"])',
        'MODELS = os.getenv("MODELS", "gpt-4o,gpt-4")',
    ],
)
def test_options(source: str) -> None:
    assert set(_usages(source)) == {"option"}


@pytest.mark.parametrize(
    "source",
    [
        'tiktoken.encoding_for_model("gpt-4o")',
        'tiktoken.encoding_for_model(model or "gpt-4o")',
        'get_tokenizer(model="gpt-4o")',
        'split(tokenizer="gpt-4")',
        'def split(tokenizer="gpt-4"): ...',
        'class A:\n    tiktoken_model_name: str = field(default="gpt-4o")',
        'class TiktokenTokenizer:\n    def __init__(self, model_name="gpt-4o"):\n        pass',
        'def size(text, model="gpt-4o"):\n    return tiktoken.encoding_for_model(model)',
    ],
)
def test_tokenizers(source: str) -> None:
    assert _usages(source) == ["tokenizer"]


@pytest.mark.parametrize(
    "source",
    [
        'x = Field(description="gpt-4o")',
        'x = Field(examples=["gpt-4o"])',
        'EXAMPLE = {"model": "gpt-4o"}',
        'name = "gpt-4o"',
        'print("gpt-4o")',
        'def f():\n    return "gpt-4o"',
        'if "gpt-4o" in model:\n    model = "gpt-4o"',
        'to_message(text, model="gpt-4o")',
        'def size(text, model="gpt-4o"):\n    return count_tokens(text, model)',
    ],
)
def test_unclear_shapes_are_other(source: str) -> None:
    assert _usages(source) == ["other"]


def test_remote_token_counting_is_not_a_tokenizer() -> None:
    source = (
        'def size(text, model="gpt-4o"):\n'
        "    return client.messages.count_tokens(model=model, messages=text)\n"
    )
    assert _usages(source) == ["default"]


def test_migrations_are_other() -> None:
    source = 'op.add_column("t", Column("model", String, default="gpt-4o"))'
    assert _usages(source, "pkg/migrations/0001_init.py") == ["other"]


def test_a_default_wins_over_a_tokenizer_on_the_same_line() -> None:
    assert _usages('def f(tokenizer="gpt-4o", model="gpt-4o"): ...') == ["default"]


def test_a_constant_used_in_a_table_is_still_a_default() -> None:
    assert _usages('DEFAULT_MODEL = "gpt-4o"\nROWS = [{"model": DEFAULT_MODEL}]') == ["default"]


def test_app_check_shows_defaults_and_calls_first(tmp_path: Path) -> None:
    _save_catalog(_model("gpt-4o", lifecycle=_known(LifecycleState.RETIRED)))
    project = make_project(
        tmp_path,
        {"a.py": 'MODELS = ["gpt-4o"]\n', "b.py": 'DEFAULT_MODEL = "gpt-4o"\n', ".env": "M=gpt-4o"},
    )
    report = extract_application(project).report
    assert [(item.evidence.path, item.usage) for item in report.findings] == [
        (".env", None),
        ("b.py", Usage.DEFAULT),
        ("a.py", Usage.OPTION),
    ]
    assert {item.code for item in report.findings} == {FINDING_MODEL_REFERENCE_RETIRED}
    assert [item["usage"] for item in report.to_dict()["findings"]] == [None, "default", "option"]
    text = render_app_report(report, "text")
    assert text.index("Usage: option") > text.index("b.py:1")


def test_usage_does_not_change_the_app_check_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _save_catalog(_model("gpt-4o", lifecycle=_known(LifecycleState.RETIRED)))
    project = make_project(tmp_path, {"a.py": 'tiktoken.encoding_for_model("gpt-4o")\n'})
    assert main(["app", "check", str(project), "--fail-on", "retired"]) == 1
    assert "keeps working" in capsys.readouterr().out
