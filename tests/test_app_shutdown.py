"""Shutdown findings: inferred providers, dates, CI failure, file types, and noise."""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from helpers import make_project, write_text
from samyak.app.catalog_view import CATALOG_PROVIDERS
from samyak.app.errors import ENGINE_EXIT_CODE, FINDINGS_EXIT_CODE, USAGE_EXIT_CODE
from samyak.app.extractors.text_scan import extract_text_observations
from samyak.app.models import (
    FINDING_MODEL_PROVIDER_AMBIGUOUS,
    FINDING_MODEL_REFERENCE_DEPRECATED,
    FINDING_MODEL_REFERENCE_REROUTED,
    FINDING_MODEL_REFERENCE_RETIRED,
    FINDING_MODEL_REFERENCE_UNKNOWN,
    NOTICE_CATALOG_OUTDATED,
    NOTICE_MODEL_ON_OTHER_HOST,
    NOTICE_MODEL_PLACEHOLDER_IGNORED,
    AppFinding,
    AppReport,
    Confidence,
    PathContext,
    ProviderBasis,
    Severity,
    describe_days,
)
from samyak.app.path_context import classify_path
from samyak.app.pipeline import extract_application
from samyak.app.placeholders import is_placeholder
from samyak.app.report import render_app_report
from samyak.cli import _UPDATE_HANDLERS, main
from samyak.model.facts import LifecycleState, Reroute
from samyak.model.identity import IdentityKind, ModelIdentity
from test_app_resolution import (
    _conflict,
    _known,
    _model,
    _openai_source,
    _plain_source,
    _save_catalog,
)

# Fixture catalogs are verified at 2026-09-09T12:00:00+00:00.
NOW = datetime(2026, 9, 10, 12, tzinfo=UTC)
ROOT = Path(__file__).resolve().parents[1]


def _dep(model_id: str, when: str | None = "2026-09-23", provider: str = "openai", **extra):
    fields = dict(extra)
    if when is not None:
        fields["retirement_at"] = _known(when, provider)
    return _model(
        model_id,
        provider_id=provider,
        lifecycle=_known(LifecycleState.DEPRECATED, provider),
        **fields,
    )


def _ret(model_id: str, when: str | None = "2026-01-01", provider: str = "openai"):
    fields = {} if when is None else {"retirement_at": _known(when, provider)}
    return _model(
        model_id,
        provider_id=provider,
        lifecycle=_known(LifecycleState.RETIRED, provider),
        **fields,
    )


def _active(model_id: str, provider: str = "openai"):
    return _model(model_id, provider_id=provider, lifecycle=_known(LifecycleState.ACTIVE, provider))


def _report(tmp_path: Path, files: dict[str, str], now: datetime = NOW) -> AppReport:
    return extract_application(make_project(tmp_path, files), now=now).report


def _lifecycle(report: AppReport) -> list[AppFinding]:
    return [item for item in report.findings if item.is_lifecycle]


def _detected(report: AppReport) -> list[str]:
    return [item.evidence.detected_value for item in _lifecycle(report)]


# --- inferred providers ---------------------------------------------------


def test_inferred_provider_is_reported_but_never_established(tmp_path: Path) -> None:
    _save_catalog(_dep("gpt-4o"))
    report = _report(tmp_path, {"inferred.py": _plain_source("gpt-4o")})
    (finding,) = report.findings
    evidence = finding.catalog_evidence
    assert finding.code == FINDING_MODEL_REFERENCE_DEPRECATED
    assert finding.confidence is Confidence.MEDIUM
    assert "inferred from the model ID" in finding.message
    assert "not established from source" in finding.message
    assert evidence is not None
    assert evidence.provider_id is None
    assert evidence.samyak_id is None
    assert evidence.inferred_provider_id == "openai"
    assert evidence.provider_basis is ProviderBasis.MODEL_ID
    dependency = report.to_dict()["inventory"]["dependencies"][0]
    assert dependency["provider_id"] is None
    assert dependency["application_identity"] == "candidate"


def test_proven_provider_keeps_high_confidence(tmp_path: Path) -> None:
    _save_catalog(_dep("gpt-4o"))
    (finding,) = _report(tmp_path, {"proven.py": _openai_source("gpt-4o")}).findings
    assert finding.confidence is Confidence.HIGH
    assert "inferred" not in finding.message
    assert finding.catalog_evidence is not None
    assert finding.catalog_evidence.provider_basis is ProviderBasis.SOURCE


def test_ambiguous_ids_stay_separate_even_when_all_are_retired(tmp_path: Path) -> None:
    _save_catalog(_ret("org/m-1", provider="nvidia"), _ret("org/m-1", provider="together"))
    report = _report(tmp_path, {"a.py": _plain_source("org/m-1")})
    assert [item.code for item in report.findings] == [FINDING_MODEL_PROVIDER_AMBIGUOUS]


def test_active_and_unlisted_models_produce_no_finding(tmp_path: Path) -> None:
    _save_catalog(_active("gpt-new"), _dep("gpt-4o"))
    files = {"a.py": _plain_source("gpt-new"), "b.py": _plain_source("gpt-4o-custom")}
    assert _report(tmp_path, files).findings == ()


@pytest.mark.parametrize("value", ["openai/gpt-4o", "openai:gpt-4o"])
def test_routing_prefix_is_matched_as_inferred(tmp_path: Path, value: str) -> None:
    _save_catalog(_dep("gpt-4o"))
    (finding,) = _report(tmp_path, {"a.py": _plain_source(value)}).findings
    assert finding.evidence.detected_value == value
    assert finding.confidence is Confidence.MEDIUM
    assert finding.catalog_evidence is not None
    assert finding.catalog_evidence.provider_basis is ProviderBasis.MODEL_ID_PREFIX


@pytest.mark.parametrize(
    "value", ["azure/gpt-4o", "openrouter/openai/gpt-4o", "bedrock/gpt-4o", "anthropic/gpt-4o"]
)
def test_other_hosts_are_not_matched(tmp_path: Path, value: str) -> None:
    _save_catalog(_dep("gpt-4o"))
    assert _report(tmp_path, {"a.py": _plain_source(value)}).findings == ()


def test_azure_client_is_not_openai(tmp_path: Path) -> None:
    _save_catalog(_dep("gpt-4o"))
    source = (
        "from openai import AzureOpenAI\n"
        "DEFAULTS = ['gpt-4o']\n"
        "client = AzureOpenAI()\n"
        "client.chat.completions.create(model='gpt-4o')\n"
    )
    report = _report(tmp_path, {"a.py": source})
    # Only the id passed to the client is Azure's. The other one is listed with a caveat.
    (finding,) = report.findings
    assert finding.evidence.line_start == 2
    assert finding.confidence is Confidence.LOW
    assert "Azure client" in finding.message
    (notice,) = [item for item in report.notices if item.code == NOTICE_MODEL_ON_OTHER_HOST]
    assert "'gpt-4o'" in notice.message and "a.py:4" in notice.message


def test_azure_and_openai_clients_together_prove_nothing(tmp_path: Path) -> None:
    _save_catalog(_dep("gpt-4o"))
    source = (
        "from openai import AzureOpenAI, OpenAI\n"
        "a, b = AzureOpenAI(), OpenAI()\n"
        "b.responses.create(model='gpt-4o')\n"
    )
    (finding,) = _report(tmp_path, {"a.py": source}).findings
    assert finding.confidence is Confidence.LOW


TRULENS_STYLE = """import openai as oai

class OpenAI(Provider):
    DEFAULT_MODEL_ENGINE: ClassVar[str] = "gpt-4o-mini"

class AzureOpenAI(OpenAI):
    def __init__(self, **client_kwargs):
        self.endpoint = Endpoint(client=oai.AzureOpenAI(**client_kwargs))
"""


def test_azure_class_does_not_hide_the_openai_default(tmp_path: Path) -> None:
    _save_catalog(_dep("gpt-4o-mini"))
    (finding,) = _report(tmp_path, {"provider.py": TRULENS_STYLE}).findings
    assert finding.evidence.detected_value == "gpt-4o-mini"
    assert finding.confidence is Confidence.LOW
    assert "Azure client" in finding.message


@pytest.mark.parametrize(
    "line",
    [
        "AzureOpenAI(azure_deployment='gpt-4o')",
        "AzureChatOpenAI(model='gpt-4o')",
        "AzureChatOpenAI(model=NAME)",
        "self.client.responses.create(model='gpt-4o')",
        "settings = {'azure_deployment': 'gpt-4o'}",
        "AZURE_OPENAI_DEPLOYMENT = 'gpt-4o'",
    ],
)
def test_ids_given_to_azure_are_listed_in_a_notice(tmp_path: Path, line: str) -> None:
    _save_catalog(_dep("gpt-4o"))
    source = f"NAME = 'gpt-4o'\n{line}\n" if "NAME)" in line else f"{line}\n"
    source = "class A:\n  def f(self):\n    self.client = AzureOpenAI()\n" + source
    report = _report(tmp_path, {"a.py": source})
    assert report.findings == ()
    (notice,) = [item for item in report.notices if item.code == NOTICE_MODEL_ON_OTHER_HOST]
    assert "'gpt-4o'" in notice.message


def test_name_that_may_hold_either_client_is_not_azure(tmp_path: Path) -> None:
    _save_catalog(_dep("gpt-4o"))
    source = "client = AzureOpenAI()\nclient = OpenAI()\nclient.responses.create(model='gpt-4o')\n"
    (finding,) = _report(tmp_path, {"a.py": source}).findings
    assert finding.confidence is Confidence.LOW


@pytest.mark.parametrize(
    ("name", "text"),
    [
        (".env", "AZURE_OPENAI_DEPLOYMENT=gpt-4o\n"),
        ("a.yaml", "azure_deployment: gpt-4o\n"),
        ("a.json", '{"azure_deployment": "gpt-4o"}'),
        ("a.toml", 'azure_deployment = "gpt-4o"\n'),
        ("a.ts", 'const o = { azureDeployment: "gpt-4o" }\n'),
    ],
)
def test_azure_deployment_settings_are_listed_in_a_notice(
    tmp_path: Path, name: str, text: str
) -> None:
    _save_catalog(_dep("gpt-4o"))
    report = _report(tmp_path, {name: text})
    assert report.findings == ()
    assert NOTICE_MODEL_ON_OTHER_HOST in [item.code for item in report.notices]


# --- ids that are everyday words ------------------------------------------


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("a.py", "LANGS = ['ada', 'python']\nEXT = {'adb': 'ada'}\nuser(id='ada')\n"),
        ("a.ts", 'const user = { id: "ada", langs: ["ada"] }\n'),
        ("a.go", 'var lang = "ada"\n'),
        ("a.yaml", "language: ada\nlanguages: [ada, c]\n"),
        ("a.json", '{"model_names": ["ada"], "language": "ada"}'),
        ("a.toml", 'default_models = ["ada"]\nlanguage = "ada"\n'),
        (".env", "USER=ada\n"),
        ("a.sh", "adduser ada\n"),
    ],
)
def test_plain_words_are_not_models(tmp_path: Path, name: str, text: str) -> None:
    _save_catalog(_ret("ada"))
    assert _report(tmp_path, {name: text}).findings == ()


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("a.py", "model = 'ada'\n"),
        ("b.py", "create(model='ada')\n"),
        ("c.py", "def f(model_name='ada'): ...\n"),
        ("d.py", "config = {'model_id': 'ada'}\n"),
        ("a.ts", 'run({ modelName: "ada" })\n'),
        ("a.yaml", "model: ada\n"),
        ("a.json", '{"model": "ada"}'),
        ("a.toml", 'model_name = "ada"\n'),
        (".env", "MODEL=ada\n"),
        ("a.sh", "run --model ada\n"),
    ],
)
def test_plain_words_in_model_settings_are_reported(tmp_path: Path, name: str, text: str) -> None:
    _save_catalog(_ret("ada"))
    assert _detected(_report(tmp_path, {name: text})) == ["ada"]


@pytest.mark.parametrize(
    ("name", "text", "count"),
    [
        ("a.py", "GASES = ['o3', 'no2']\n", 0),
        ("b.ts", 'const gases = ["o3", "no2"]\n', 0),
        ("c.py", "DEFAULT_MODEL = 'o3'\n", 1),
        ("d.py", "MODELS = ['o3']\n", 1),
        ("e.py", "import openai\nask('o3')\n", 1),
        ("f.py", "CHOICES = ['o3', 'gpt-4o']\n", 2),
        ("g.ts", 'const all = ["o3", "gpt-4o"]\n', 2),
        ("h.env", "DEFAULT_MODEL=o3\n", 1),
    ],
)
def test_very_short_ids_need_support(tmp_path: Path, name: str, text: str, count: int) -> None:
    _save_catalog(_ret("o3"), _dep("gpt-4o"))
    assert len(_report(tmp_path, {name: text}).findings) == count


# --- rerouted models -------------------------------------------------------


def _rerouted(model_id: str, start: str | None, state: LifecycleState | None = None):
    target = ModelIdentity("google", "gemini-new-1")
    fields = {} if state is None else {"lifecycle": _known(state, "google")}
    return _model(
        model_id,
        provider_id="google",
        replacement=_known((target,), "google"),
        rerouting=_known(Reroute(target=target, effective_from=start), "google"),
        **fields,
    )


@pytest.mark.parametrize("state", [None, LifecycleState.DEPRECATED])
@pytest.mark.parametrize("start", [None, "2026-09-01"])
def test_rerouted_model_is_not_described_as_shut_down(
    tmp_path: Path, state: LifecycleState | None, start: str | None
) -> None:
    _save_catalog(_rerouted("gemini-old-1", start, state))
    report = _report(tmp_path, {"a.py": _plain_source("gemini-old-1")})
    (finding,) = report.findings
    assert finding.code == FINDING_MODEL_REFERENCE_REROUTED
    assert (
        "Requests are now answered by gemini-new-1. Calls still work, but output, "
        "price and limits may change."
    ) in finding.message
    assert not finding.is_shut_down
    evidence = finding.to_dict()["catalog_evidence"]
    assert evidence["replacement_samyak_ids"] == ["google:gemini-new-1"]
    assert evidence["rerouting"] == {
        "samyak_id": "google:gemini-new-1",
        "effective_from": start,
        "in_effect": True,
    }
    text = render_app_report(report, "text")
    assert "0 already shut down, 1 rerouted to another model, 0 deprecated" in text
    assert "Replacement: google:gemini-new-1" in text


def test_reroute_with_a_future_date_says_so(tmp_path: Path) -> None:
    _save_catalog(_rerouted("gemini-old-1", "2026-09-20"))
    (finding,) = _report(tmp_path, {"a.py": _plain_source("gemini-old-1")}).findings
    assert "From 2026-09-20 (10 days left), requests will be answered by" in finding.message
    assert "now answered" not in finding.message
    assert not finding.is_rerouted


@pytest.mark.parametrize(
    ("args", "rerouted", "scheduled", "gone", "deprecated"),
    [
        (("--fail-on", "retired"), 0, 0, 1, 0),
        (("--fail-on", "rerouted"), 1, 0, 1, 0),
        (("--fail-on", "deprecated"), 1, 1, 1, 1),
        (("--fail-within", "30"), 0, 0, 1, 0),
    ],
)
def test_fail_on_rerouted(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    args: tuple[str, ...],
    rerouted: int,
    scheduled: int,
    gone: int,
    deprecated: int,
) -> None:
    _save_catalog(
        _rerouted("gemini-old-1", _day(-5)),
        _rerouted("gemini-old-2", _day(5)),
        _ret("gpt-gone-1"),
        _dep("gpt-dep-1", None),
    )
    for model_id, expected in (
        ("gemini-old-1", rerouted),
        ("gemini-old-2", scheduled),
        ("gpt-gone-1", gone),
        ("gpt-dep-1", deprecated),
    ):
        root = tmp_path / model_id
        write_text(root / "a.py", _plain_source(model_id))
        assert _check(root, *args) == expected, model_id
    capsys.readouterr()


def test_shared_open_weight_name_is_low_confidence(tmp_path: Path) -> None:
    _save_catalog(_ret("Qwen/Qwen3-8B", provider="together"))
    report = _report(tmp_path, {"a.py": _plain_source("Qwen/Qwen3-8B")})
    (finding,) = report.findings
    assert finding.confidence is Confidence.LOW
    assert "self-hosted" in finding.message


def test_path_naming_another_host_is_low_confidence(tmp_path: Path) -> None:
    _save_catalog(_dep("gpt-4o"))
    (finding,) = _report(tmp_path, {"llm/azure/models.go": 'var m = "gpt-4o"\n'}).findings
    assert finding.confidence is Confidence.LOW
    assert "another model host" in finding.message


def test_alias_without_lifecycle_follows_its_target(tmp_path: Path) -> None:
    alias = _model(
        "m-latest",
        identity_kind=IdentityKind.ALIAS,
        resolves_to=_known(ModelIdentity("openai", "m-2025")),
    )
    _save_catalog(alias, _dep("m-2025"))
    (finding,) = _report(tmp_path, {"a.py": _openai_source("m-latest")}).findings
    assert finding.code == FINDING_MODEL_REFERENCE_DEPRECATED
    assert "resolves_to openai:m-2025" in finding.message


# --- dates, replacements, and order ----------------------------------------


def test_finding_has_date_days_and_replacement(tmp_path: Path) -> None:
    new = ModelIdentity("openai", "gpt-new")
    _save_catalog(_dep("gpt-4o", replacement=_known((new,))), _active("gpt-new"))
    report = _report(tmp_path, {"a.py": _openai_source("gpt-4o")})
    evidence = report.to_dict()["findings"][0]["catalog_evidence"]
    assert evidence["retirement_date"] == "2026-09-23"
    assert evidence["days_until_retirement"] == 13
    assert evidence["replacement_samyak_ids"] == ["openai:gpt-new"]
    text = render_app_report(report, "text")
    assert "Retirement: 2026-09-23 (13 days left)" in text
    assert "Replacement: openai:gpt-new" in text
    assert "1 model affected: 0 already shut down, 1 deprecated (next shutdown 2026-09-23)" in text


def test_replacement_that_is_also_going_away_is_flagged(tmp_path: Path) -> None:
    successor = ModelIdentity("openai", "gpt-mid")
    _save_catalog(_dep("gpt-old", replacement=_known((successor,))), _dep("gpt-mid", "2026-10-01"))
    (finding,) = _report(tmp_path, {"a.py": _openai_source("gpt-old")}).findings
    assert "openai:gpt-mid is itself deprecated (retirement date 2026-10-01)" in (
        finding.recommendation
    )


def test_missing_and_conflicting_dates_are_not_invented(tmp_path: Path) -> None:
    _save_catalog(
        _dep("undated-1", None),
        _dep("conflict-1", None, retirement_at=_conflict("2026-10-01", "2026-11-01")),
    )
    report = _report(
        tmp_path, {"a.py": _openai_source("undated-1"), "b.py": _openai_source("conflict-1")}
    )
    messages = {item.evidence.detected_value: item.message for item in report.findings}
    assert "no retirement date" in messages["undated-1"]
    assert "conflict (2026-10-01, 2026-11-01); none was selected" in messages["conflict-1"]
    assert all(item.days_until_retirement is None for item in report.findings)


@pytest.mark.parametrize(
    ("now", "days", "shut_down"),
    [
        (datetime(2026, 9, 22, 23, 59, tzinfo=UTC), 1, False),
        (datetime(2026, 9, 23, 0, 0, tzinfo=UTC), 0, True),
        (datetime(2026, 9, 24, 0, 0, tzinfo=UTC), -1, True),
    ],
)
def test_deprecated_model_counts_as_shut_down_from_its_date(
    tmp_path: Path, now: datetime, days: int, shut_down: bool
) -> None:
    _save_catalog(_dep("gpt-4o"))
    (finding,) = _report(tmp_path, {"a.py": _openai_source("gpt-4o")}, now).findings
    assert finding.days_until_retirement == days
    assert finding.is_shut_down is shut_down
    assert finding.severity is (Severity.HIGH if shut_down else Severity.MEDIUM)


def test_order_is_application_first_then_soonest(tmp_path: Path) -> None:
    _save_catalog(
        _dep("later", "2026-12-01"), _dep("soon", "2026-09-12"), _dep("undated", None), _ret("gone")
    )
    report = _report(
        tmp_path,
        {
            "a_later.py": _openai_source("later"),
            "b_undated.py": _openai_source("undated"),
            "c_soon.py": _openai_source("soon"),
            "d_gone.py": _openai_source("gone"),
            "a_unknown.py": _openai_source("who-knows"),
            "tests/t.py": _openai_source("gone"),
        },
    )
    assert [item.evidence.path for item in report.findings] == [
        "d_gone.py",
        "c_soon.py",
        "a_later.py",
        "b_undated.py",
        "tests/t.py",
        "a_unknown.py",
    ]


def test_describe_days() -> None:
    assert [describe_days(n) for n in (2, 1, 0, -1, -2)] == [
        "2 days left",
        "1 day left",
        "today",
        "1 day ago",
        "2 days ago",
    ]


# --- CI failure -------------------------------------------------------------


def _check(project: Path, *args: str) -> int:
    return main(["app", "check", str(project), *args])


def _day(offset: int) -> str:
    return datetime.fromtimestamp(time.time() + offset * 86_400, UTC).date().isoformat()


@pytest.mark.parametrize(
    ("args", "soon", "gone"),
    [
        ((), 0, 0),
        (("--fail-on", "retired"), 0, 1),
        (("--fail-on", "deprecated"), 1, 1),
        (("--fail-within", "5"), 0, 1),
        (("--fail-within", "20"), 1, 1),
        (("--fail-on", "retired", "--fail-within", "20"), 1, 1),
    ],
)
def test_fail_options_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    args: tuple[str, ...],
    soon: int,
    gone: int,
) -> None:
    _save_catalog(_dep("soon", _day(10)), _ret("gone"))
    for model_id, expected in (("soon", soon), ("gone", gone)):
        root = tmp_path / model_id
        write_text(root / "a.py", _plain_source(model_id))
        assert _check(root, *args) == expected
    assert FINDINGS_EXIT_CODE == 1
    assert len({0, FINDINGS_EXIT_CODE, USAGE_EXIT_CODE, ENGINE_EXIT_CODE}) == 4
    capsys.readouterr()


def test_past_date_fails_on_retired_even_if_recorded_deprecated(tmp_path: Path) -> None:
    _save_catalog(_dep("gpt-4o", _day(-1)))
    project = make_project(tmp_path, {"a.py": _plain_source("gpt-4o")})
    assert _check(project, "--fail-on", "retired") == FINDINGS_EXIT_CODE


def test_undated_deprecation_does_not_match_fail_within(tmp_path: Path) -> None:
    _save_catalog(_dep("gpt-4o", None))
    project = make_project(tmp_path, {"a.py": _plain_source("gpt-4o")})
    assert _check(project, "--fail-within", "9999") == 0


def test_tests_examples_docs_fail_only_when_asked(tmp_path: Path) -> None:
    _save_catalog(_ret("gone"))
    project = make_project(tmp_path, {"tests/test_a.py": _openai_source("gone")})
    assert _check(project, "--fail-on", "retired") == 0
    assert _check(project, "--fail-on", "retired", "--fail-include-non-app") == 1
    assert _check(project, "--fail-include-non-app") == 0


def test_low_confidence_unknown_and_ambiguous_never_fail(tmp_path: Path) -> None:
    _save_catalog(
        _ret("Qwen/Qwen3-8B", provider="together"),
        _ret("org/m-1", provider="nvidia"),
        _ret("org/m-1", provider="together"),
        _active("gpt-new"),
    )
    project = make_project(
        tmp_path,
        {
            "a.py": _plain_source("Qwen/Qwen3-8B"),
            "b.py": _plain_source("org/m-1"),
            "c.py": _openai_source("nope-1"),
        },
    )
    assert _check(project, "--fail-on", "deprecated", "--fail-within", "999") == 0


def test_missing_catalog_cannot_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    project = make_project(tmp_path, {"a.py": _plain_source("gpt-4o")})
    assert _check(project, "--fail-on", "retired") == USAGE_EXIT_CODE
    assert "no usable model catalog" in capsys.readouterr().err
    assert _check(project) == 0


def test_truncated_scan_cannot_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _save_catalog(_ret("gone"), _active("gpt-new"))
    from samyak.app.models import AppConfig

    def limited(path: str) -> object:
        return extract_application(path, AppConfig(max_analyzed_files=1))

    monkeypatch.setattr("samyak.cli.extract_application", limited)
    clean = tmp_path / "clean"
    write_text(clean / "a.py", "x = 1\n")
    write_text(clean / "b.py", "x = 1\n")
    assert _check(clean, "--fail-on", "retired") == USAGE_EXIT_CODE
    assert "file limit" in capsys.readouterr().err
    found = tmp_path / "found"
    write_text(found / "a.py", _plain_source("gone"))
    write_text(found / "b.py", "x = 1\n")
    assert _check(found, "--fail-on", "retired") == FINDINGS_EXIT_CODE


def test_fail_message_is_on_stderr_and_json_stays_clean(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _save_catalog(_ret("gone"))
    project = make_project(tmp_path, {"a.py": _plain_source("gone")})
    assert _check(project, "--fail-on", "retired", "--format", "json") == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["findings"]
    assert "1 finding(s) matched the fail options: 'gone'" in captured.err


@pytest.mark.parametrize(
    "args", [("--fail-within", "-1"), ("--fail-within", "soon"), ("--fail-on", "active")]
)
def test_invalid_fail_options_are_usage_errors(args: tuple[str, str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["app", "check", ".", *args])
    assert caught.value.code == USAGE_EXIT_CODE


# --- noise -------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    ["", "n/a", "N/A", "None", "<model>", "${MODEL}", "{{ model }}", "your-model-name", "my_model"],
)
def test_placeholders_are_recognized(value: str) -> None:
    assert is_placeholder(value)


@pytest.mark.parametrize("value", ["gpt-4", "o3", "llama3", "text-model-1", "modelscope/x"])
def test_real_looking_ids_are_not_placeholders(value: str) -> None:
    assert not is_placeholder(value)


def test_placeholders_are_noted_not_reported(tmp_path: Path) -> None:
    _save_catalog(_active("gpt-new"))
    report = _report(tmp_path, {"a.py": _openai_source("n/a"), "b.py": _plain_source("n/a")})
    assert report.findings == ()
    (notice,) = [i for i in report.notices if i.code == NOTICE_MODEL_PLACEHOLDER_IGNORED]
    assert "Ignored 2 placeholder values" in notice.message


def test_catalog_id_wins_over_placeholder_words(tmp_path: Path) -> None:
    _save_catalog(_ret("test-model"))
    assert _detected(_report(tmp_path, {"a.py": _plain_source("test-model")})) == ["test-model"]


def test_unknown_models_are_grouped_in_text_and_complete_in_json(tmp_path: Path) -> None:
    _save_catalog(_active("gpt-new"))
    files = {f"f{n:02d}.py": _openai_source(f"unknown-{n:02d}") for n in range(30)}
    files["again.py"] = _openai_source("unknown-29")
    report = _report(tmp_path, files)
    text = render_app_report(report, "text")
    assert "31 references to 30 model IDs" in text
    assert "'unknown-29' (2)" in text
    assert "and 22 more" in text
    assert "Code: MODEL_REFERENCE_UNKNOWN" not in text
    payload = json.loads(render_app_report(report, "json"))
    codes = [item["code"] for item in payload["findings"]]
    assert codes == [FINDING_MODEL_REFERENCE_UNKNOWN] * 31


def test_repeated_references_are_grouped_in_text(tmp_path: Path) -> None:
    _save_catalog(_ret("gone"))
    files = {f"f{n:02d}.py": _openai_source("gone") for n in range(12)}
    report = _report(tmp_path, files)
    text = render_app_report(report, "text")
    assert text.count("Code: MODEL_REFERENCE_RETIRED") == 1
    assert "Also at 11 more locations:" in text
    assert "6 more in the JSON report" in text
    assert len(report.findings) == 12


# --- catalog age -------------------------------------------------------------


def _outdated(report: AppReport) -> list[str]:
    return [item.message for item in report.notices if item.code == NOTICE_CATALOG_OUTDATED]


def test_catalog_age_warning_starts_after_fourteen_days(tmp_path: Path) -> None:
    _save_catalog(_active("gpt-new"))
    project = make_project(tmp_path, {"a.py": "x = 1\n"})
    fresh = extract_application(project, now=datetime(2026, 9, 23, 12, tzinfo=UTC)).report
    assert _outdated(fresh) == []
    assert fresh.catalog.provider_ages[0].age_days == 14
    old = extract_application(project, now=datetime(2026, 11, 9, 12, tzinfo=UTC)).report
    (message,) = _outdated(old)
    assert "openai (61 days old)" in message
    assert "samyak model update openai" in message
    assert "WARNING: Saved model data is out of date" in render_app_report(old, "text")


def test_one_fresh_provider_does_not_hide_an_old_one(tmp_path: Path) -> None:
    recent = {"verified_at": "2026-11-09T00:00:00+00:00"}
    _save_catalog(
        _active("gpt-old"),
        _model(
            "claude-x",
            provider_id="anthropic",
            lifecycle=_known(LifecycleState.ACTIVE, "anthropic", **recent),
        ),
    )
    report = _report(tmp_path, {"a.py": "x = 1\n"}, datetime(2026, 11, 10, tzinfo=UTC))
    (message,) = _outdated(report)
    assert "openai (61 days old)" in message
    assert "anthropic" not in message


def test_providers_without_data_are_named(tmp_path: Path) -> None:
    _save_catalog(_active("gpt-new"))
    text = render_app_report(_report(tmp_path, {"a.py": "x = 1\n"}), "text")
    assert "Not checked:              anthropic, fireworks, google, nvidia, together" in text
    assert set(CATALOG_PROVIDERS) == set(_UPDATE_HANDLERS)


def test_check_opens_no_socket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _save_catalog(_ret("gone"))

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("app check must stay offline")

    monkeypatch.setattr("socket.socket", refuse)
    project = make_project(tmp_path, {"a.yaml": "model: gone\n"})
    assert _check(project, "--fail-on", "retired") == FINDINGS_EXIT_CODE


# --- file types --------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "source", "line"),
    [
        ("a.yaml", "llm:\n  model: gpt-4o  # main\n", 2),
        ("a.yml", "models:\n  - 'gpt-4o'\n", 2),
        ("a.yaml", "models: [other, gpt-4o]\n", 1),
        ("a.yaml", "- {name: gpt-4o, n: 1}\n", 1),
        (".env", "A=1\nexport OPENAI_MODEL='gpt-4o'\n", 2),
        (".env.local", "MODELS=gpt-4o,other\n", 1),
        ("prod.env", "MODEL=gpt-4o # main\n", 1),
        ("a.ts", "const x = {\n  model: 'gpt-4o',\n};\n", 2),
        ("a.tsx", "const m = big ? 'gpt-4o' : 'other';\n", 1),
        ("a.js", "run(`gpt-4o`)\n", 1),
        ("a.mjs", 'const url = "http://x"; const m = "gpt-4o";\n', 1),
        ("a.go", 'package a\nvar Model = "gpt-4o"\n', 2),
        ("a.go", "var m = `gpt-4o`\n", 1),
        ("a.sh", 'MODEL="${MODEL:-gpt-4o}"\n', 1),
        ("a.sh", "llm --model gpt-4o\n", 1),
        ("a.sh", 'curl x -d \'{"model": "gpt-4o", "n": 1}\'\n', 1),
        ("a.py", "m = Model('gpt-4o')\n", 1),
        ("a.py", "def f(name='gpt-4o'): ...\n", 1),
        ("a.py", "import os\nm = os.getenv('MODEL', 'gpt-4o')\n", 2),
        ("a.json", '{"models": {"fast": "gpt-4o"}}\n', None),
        ("a.toml", "default_model = 'gpt-4o'\n", None),
    ],
)
def test_reference_is_found(tmp_path: Path, name: str, source: str, line: int | None) -> None:
    _save_catalog(_dep("gpt-4o"))
    (finding,) = _report(tmp_path, {name: source}).findings
    assert finding.evidence.detected_value == "gpt-4o"
    assert finding.evidence.line_start == line


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("a.yaml", "# model: gpt-4o\n"),
        ("a.yaml", "note: we moved off gpt-4o, finally\n"),
        ("a.yaml", "model: gpt-4o-custom\n"),
        ("a.yaml", "gpt-4o: 0.5\n"),
        (".env", "# MODEL=gpt-4o\nNOTE=was gpt-4o before\n"),
        ("a.ts", "// model: 'gpt-4o'\n/* 'gpt-4o' */\n"),
        ("a.ts", "if (model === 'gpt-4o') {}\n"),
        ("a.ts", "if (model.startsWith('gpt-4o')) {}\n"),
        ("a.ts", "const price = { 'gpt-4o': 1 };\n"),
        ("a.ts", "const s = 'try gpt-4o today';\n"),
        ("a.min.js", "x='gpt-4o'\n"),
        ("a.go", 'switch m {\ncase "gpt-4o":\n}\n'),
        ("a.go", 'if strings.HasPrefix(m, "gpt-4o") {}\n'),
        ("a.sh", 'echo "gpt-4o"\ngrep -n "gpt-4o" file\n'),
        ("a.sh", 'check "no gpt-4o here"\n'),
        ("a.py", '"""gpt-4o"""\n# gpt-4o\n'),
        ("a.py", "if name == 'gpt-4o': pass\n"),
        ("a.py", "if name in ('gpt-4o',): pass\n"),
        ("a.py", "if name.startswith('gpt-4o'): pass\n"),
        ("a.py", "prices = {'gpt-4o': 1}\nprices['gpt-4o']\n"),
        ("a.py", "x = f'{y}gpt-4o'\n"),
        ("a.json", '{"title": "gpt-4o"}\n'),
        ("a.json", '{"model_form": {"placeholder": "gpt-4o"}}\n'),
        ("README.md", "model: gpt-4o\n"),
    ],
)
def test_mention_is_not_a_finding(tmp_path: Path, name: str, source: str) -> None:
    _save_catalog(_dep("gpt-4o"))
    assert _report(tmp_path, {name: source}).findings == ()


def test_constant_used_in_a_model_slot_is_reported_once(tmp_path: Path) -> None:
    _save_catalog(_dep("gpt-4o"))
    source = "import openai\nMODEL = 'gpt-4o'\nclient.create(model=MODEL)\n"
    (finding,) = _report(tmp_path, {"a.py": source}).findings
    assert finding.evidence.line_start == 3


def test_env_secrets_never_reach_any_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _save_catalog(_dep("gpt-4o"))
    secret = "sk-THIS-IS-SECRET-123"
    project = make_project(
        tmp_path,
        {
            ".env": (
                f"OPENAI_API_KEY={secret}\nMODEL=gpt-4o\n"
                f"MODELS=gpt-4o,{secret}\nDEFAULT_MODEL={secret}\n{secret}\n"
            ),
            "a.yaml": f"model: {secret}\nkey: {secret}\n",
        },
    )
    extraction = extract_application(project, now=NOW)
    assert [item.evidence.line_start for item in extraction.report.findings] == [2, 3]
    assert secret not in json.dumps(extraction.to_dict())
    for fmt in ("text", "json"):
        _check(project, "--format", fmt, "--fail-on", "deprecated")
        captured = capsys.readouterr()
        assert secret not in captured.out + captured.err


def test_text_files_without_a_catalog_yield_nothing(tmp_path: Path) -> None:
    extraction = extract_application(make_project(tmp_path, {".env": "MODEL=gpt-4o\n"}))
    assert extraction.observations == ()


# --- untrusted input -----------------------------------------------------------


@pytest.mark.parametrize(
    ("extension", "source"),
    [
        (".js", "`" + "\\`" * 300_000),
        (".js", "/*" * 300_000),
        (".js", '"' + '\\"' * 300_000),
        (".js", "x" + " " * 600_000 + "'gpt-4o'"),
        (".go", "`" * 600_001),
        (".yaml", "a" * 600_000 + ":"),
        (".yaml", ("a " * 1_900 + "\n") * 150),
        (".sh", ("'\" " * 1_200 + "\n") * 120),
        (".env", ("A" * 3_900 + "\n") * 150),
    ],
)
def test_hostile_text_is_scanned_quickly(extension: str, source: str) -> None:
    started = time.perf_counter()
    extract_text_observations("x", extension, source, lambda value: value == "gpt-4o")
    assert time.perf_counter() - started < 5


def test_deeply_nested_files_do_not_abort_the_scan(tmp_path: Path) -> None:
    _save_catalog(_ret("gone"))
    report = _report(
        tmp_path,
        {
            "deep.json": "[" * 200_000,
            "deep.py": "x = " + "-" * 50_000 + "1\n",
            "a.py": _plain_source("gone"),
        },
    )
    assert _detected(report) == ["gone"]
    assert report.summary.parse_failures >= 1


def test_lone_surrogates_do_not_break_output(tmp_path: Path) -> None:
    _save_catalog(_active("gpt-new"))
    project = make_project(tmp_path, {"a.py": "client.create(model='x\\ud800')\n"})
    for fmt in ("text", "json"):
        output = tmp_path / f"out.{fmt}"
        assert _check(project, "--format", fmt, "--output", str(output)) == 0
    payload = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert payload["inventory"]["dependencies"][0]["detected_model_id"] == "x\ud800"


def test_control_characters_are_escaped_in_text(tmp_path: Path) -> None:
    _save_catalog(_ret("gone"))
    name = "a\n::error::x\x1b[31m\u202e.py"
    text = render_app_report(_report(tmp_path, {name: _plain_source("gone")}), "text")
    assert "\x1b" not in text
    assert "\u202e" not in text
    assert "\n::error::" not in text
    assert "a\\n::error::x\\x1b[31m\\u202e.py" in text


# --- path context ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("src/app.py", PathContext.APPLICATION),
        ("src/latest/contest.py", PathContext.APPLICATION),
        ("src/template.py", PathContext.APPLICATION),
        ("testing.py", PathContext.APPLICATION),
        ("tests/a.py", PathContext.TEST),
        ("pkg/test_a.py", PathContext.TEST),
        ("pkg/a_test.go", PathContext.TEST),
        ("web/a.spec.tsx", PathContext.TEST),
        ("docs/tests/a.py", PathContext.TEST),
        ("benchmarks/run.py", PathContext.TEST),
        ("examples/a.py", PathContext.EXAMPLE),
        (".env.example", PathContext.EXAMPLE),
        ("config.sample.yaml", PathContext.EXAMPLE),
        ("docs/conf.py", PathContext.DOCUMENTATION),
    ],
)
def test_classify_path(path: str, expected: PathContext) -> None:
    assert classify_path(path) is expected


def test_non_application_findings_are_labeled_and_compact(tmp_path: Path) -> None:
    _save_catalog(_ret("gone"))
    report = _report(
        tmp_path,
        {
            "tests/a.py": _plain_source("gone"),
            "examples/a.py": _plain_source("gone"),
            "docs/a.py": _plain_source("gone"),
        },
    )
    assert {item["path_context"] for item in report.to_dict()["findings"]} == {
        "test",
        "example",
        "documentation",
    }
    text = render_app_report(report, "text")
    assert "No deprecated, rerouted, or retired models confirmed in application code." in text
    for heading in ("Tests and benchmarks", "Examples", "Documentation"):
        assert f"\n{heading}\n  gone: retired, 2026-01-01" in text
    assert "Why it matters" not in text


@pytest.mark.parametrize("other_providers_saved", [True, False])
def test_other_providers_model_is_reported_but_never_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], other_providers_saved: bool
) -> None:
    saved = [
        _ret("claude-gone-1", provider="anthropic"),
        _ret("gemini-gone-1", provider="google"),
        _rerouted("gemini-old-1", _day(-5)),
    ]
    if other_providers_saved:
        saved.append(_active("gpt-4o"))
    _save_catalog(*saved)
    ids = ["claude-gone-1", "gemini-gone-1", "gemini-old-1"]
    source = (
        f"import openai\nMODELS = {ids!r}\n"
        "openai.OpenAI().responses.create(model='claude-gone-1')\n"
    )
    project = make_project(tmp_path, {"a.py": source})
    for option in ("retired", "rerouted", "deprecated"):
        assert _check(project, "--fail-on", option) == 0, option
    assert _check(project, "--fail-within", "90") == 0
    capsys.readouterr()

    report = extract_application(project).report
    assert sorted((item.evidence.detected_value, item.code) for item in report.findings) == [
        ("claude-gone-1", FINDING_MODEL_REFERENCE_RETIRED),
        ("claude-gone-1", FINDING_MODEL_REFERENCE_RETIRED),
        ("gemini-gone-1", FINDING_MODEL_REFERENCE_RETIRED),
        ("gemini-old-1", FINDING_MODEL_REFERENCE_REROUTED),
    ]
    for finding in report.findings:
        assert finding.confidence is Confidence.LOW
        assert "inferred from the model ID" in finding.message
        assert "differs from the one this file imports or calls (openai)" in finding.message
        assert "another service may be serving the model" in finding.message


def test_id_listed_by_several_other_providers_stays_unknown(tmp_path: Path) -> None:
    _save_catalog(
        _ret("shared-1", provider="together"),
        _ret("shared-1", provider="fireworks"),
        _active("gpt-4o"),
    )
    source = "import openai\nopenai.OpenAI().responses.create(model='shared-1')\n"
    (finding,) = _report(tmp_path, {"a.py": source}).findings
    assert finding.code == FINDING_MODEL_REFERENCE_UNKNOWN


def test_plain_words_from_another_provider_still_need_a_model_setting(tmp_path: Path) -> None:
    _save_catalog(_ret("ada"), _active("claude-x", "anthropic"))
    source = "import anthropic\nLANGS = ['ada']\n"
    assert _report(tmp_path, {"a.py": source}).findings == ()


# --- GitHub Actions fallbacks in YAML ------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("${{ vars.M || secrets.M || 'openai/gpt-4o-mini' }}", ["openai/gpt-4o-mini"]),
        ("${{ secrets.M != '' && secrets.M || 'openai/gpt-4o-mini' }}", ["openai/gpt-4o-mini"]),
        ("\"${{ vars.M||'gpt-4o-mini' }}\"", ["gpt-4o-mini"]),
        ("${{ vars.A }}-${{ vars.M || 'gpt-4o-mini' }}", ["gpt-4o-mini"]),
        ("${{ vars.M == 'gpt-4o-mini' }}", []),
        ("${{ vars.M != 'gpt-4o-mini' && 'x' || 'y' }}", []),
        ("${{ vars.A || 'gpt-4o-mini' == vars.M }}", []),
        ("${{ vars.A || 'gpt-4o-mini' != vars.M }}", []),
        ("${{ vars.M || 'my gpt-4o-mini' }}", []),
        ("${{ vars.M || 'it''s' || 'gpt-4o-mini' }}", ["gpt-4o-mini"]),
        ("x || 'gpt-4o-mini'", []),
        ("x # ${{ vars.M || 'gpt-4o-mini' }}", []),
        ("${{ vars.M || 'gpt-4o-mini'", []),
    ],
)
def test_actions_fallback_values(tmp_path: Path, value: str, expected: list[str]) -> None:
    _save_catalog(_dep("gpt-4o-mini"))
    report = _report(tmp_path, {".github/workflows/t.yml": f"env:\n  LLM_MODEL: {value}\n"})
    assert _detected(report) == expected


def test_actions_fallbacks_that_do_not_match_are_never_kept(tmp_path: Path) -> None:
    _save_catalog(_dep("gpt-4o-mini"))
    text = "env:\n  KEY: ${{ secrets.K || 'sk-hidden-value' || 'gpt-4o-mini' }}\n"
    project = make_project(tmp_path, {"t.yml": text})
    extraction = extract_application(project)
    assert _detected(extraction.report) == ["gpt-4o-mini"]
    assert "sk-hidden-value" not in repr(extraction)
    assert "secrets.K" not in repr(extraction)


def test_retired_code_is_unchanged(tmp_path: Path) -> None:
    _save_catalog(_ret("gone"))
    (finding,) = _report(tmp_path, {"a.py": _plain_source("gone")}).findings
    assert finding.code == FINDING_MODEL_REFERENCE_RETIRED


# --- GitHub Action ------------------------------------------------------------------


def _run_action(tmp_path: Path, status: int = 0, **inputs: str) -> subprocess.CompletedProcess[str]:
    """Run action/run.sh with a stub `samyak` that records its arguments."""
    stub = tmp_path / "bin" / "samyak"
    log = tmp_path / "calls.log"
    write_text(
        stub,
        '#!/usr/bin/env bash\nprintf "%s|" "$@" >>"$CALLS"; echo >>"$CALLS"\n'
        f'[ "$1" != app ] || exit {status}\n'
        '[ "${BROKEN:-}" != "$3" ] || exit 2\n',
    )
    stub.chmod(0o755)
    (tmp_path / "ws" / "my app").mkdir(parents=True, exist_ok=True)
    (tmp_path / "tmp").mkdir(exist_ok=True)
    env = {
        "PATH": os.environ["PATH"],
        "GITHUB_WORKSPACE": str(tmp_path / "ws"),
        "RUNNER_TEMP": str(tmp_path / "tmp"),
        "SAMYAK_BIN": str(stub),
        "CALLS": str(log),
        "SAMYAK_INPUT_PATH": "my app",
        "SAMYAK_INPUT_PROVIDERS": "openai, anthropic",
        "SAMYAK_INPUT_FAIL_ON": "retired",
        "SAMYAK_INPUT_FAIL_WITHIN": "30",
        **inputs,
    }
    return subprocess.run(
        ["bash", str(ROOT / "action" / "run.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _calls(tmp_path: Path) -> list[str]:
    log = tmp_path / "calls.log"
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def test_action_refreshes_chosen_providers_then_checks(tmp_path: Path) -> None:
    result = _run_action(tmp_path)
    assert result.returncode == 0, result.stderr
    target = (tmp_path / "ws" / "my app").resolve()
    assert _calls(tmp_path) == [
        "model|update|openai|",
        "model|update|anthropic|",
        f"app|check|--fail-on=retired|--fail-within=30|--|{target}|",
    ]


@pytest.mark.parametrize("status", [1, 2, 3])
def test_action_passes_the_exit_code_through(tmp_path: Path, status: int) -> None:
    result = _run_action(tmp_path, status)
    assert result.returncode == status
    assert "::error::" in result.stdout


def test_action_stops_when_a_refresh_fails(tmp_path: Path) -> None:
    result = _run_action(tmp_path, BROKEN="anthropic")
    assert result.returncode == 2
    assert not any(call.startswith("app|") for call in _calls(tmp_path))


@pytest.mark.parametrize(
    "inputs",
    [
        {"SAMYAK_INPUT_PROVIDERS": "openai;touch-x"},
        {"SAMYAK_INPUT_PROVIDERS": " "},
        {"SAMYAK_INPUT_PATH": "missing"},
    ],
)
def test_action_rejects_bad_inputs(tmp_path: Path, inputs: dict[str, str]) -> None:
    result = _run_action(tmp_path, **inputs)
    assert result.returncode == 2
    assert _calls(tmp_path) == []


def test_action_without_fail_options(tmp_path: Path) -> None:
    result = _run_action(tmp_path, SAMYAK_INPUT_FAIL_ON="", SAMYAK_INPUT_FAIL_WITHIN="")
    assert result.returncode == 0, result.stderr
    assert _calls(tmp_path)[-1].startswith("app|check|--|")


def test_action_never_expands_inputs_inside_the_script() -> None:
    text = (ROOT / "action.yml").read_text(encoding="utf-8")
    script = text[text.index("      run:") :]
    assert "${{" not in script
