"""`samyak app deps`: retiring models used by installed packages."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from helpers import write_text
from samyak.app.deps import SKIPPED_PACKAGES, DepsReport, PackageReport, inspect_dependencies
from samyak.app.deps_report import render_deps_report
from samyak.app.errors import AppCatalogError, AppPathError
from samyak.app.models import Confidence
from samyak.cli import main
from samyak.model.facts import LifecycleState, Reroute
from samyak.model.identity import ModelIdentity
from test_app_resolution import _known, _model, _save_catalog

NOW = datetime(2026, 9, 10, 12, tzinfo=UTC)
SITE = "lib/python3.12/site-packages"
DEFAULT = 'def ask(prompt, model="gpt-old"):\n    return client.create(model=model)\n'


@pytest.fixture(autouse=True)
def catalog() -> None:
    soon = {"lifecycle": _known(LifecycleState.DEPRECATED)}
    _save_catalog(
        _model(
            "gpt-old",
            lifecycle=_known(LifecycleState.RETIRED),
            retirement_at=_known("2026-01-01"),
            replacement=_known((ModelIdentity("openai", "gpt-new"),)),
        ),
        _model("gpt-soon", retirement_at=_known("2026-09-23"), **soon),
        _model("gpt-later", retirement_at=_known("2026-12-01"), **soon),
        _model(
            "gpt-moved",
            lifecycle=_known(LifecycleState.DEPRECATED),
            rerouting=_known(Reroute(target=ModelIdentity("openai", "gpt-new"))),
        ),
        _model("gpt-new", lifecycle=_known(LifecycleState.ACTIVE)),
        _model("org/open-7b", provider_id="together", lifecycle=_known(LifecycleState.RETIRED)),
    )


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "app"
    root.mkdir()
    monkeypatch.chdir(root)
    return root


def install(
    app: Path,
    name: str,
    files: dict[str, str],
    *,
    requires: tuple[str, ...] = (),
    record: tuple[str, ...] = (),
    site: str = f".venv/{SITE}",
    direct_url: dict[str, object] | None = None,
) -> Path:
    """Write one installed package by hand, as pip lays it out."""
    root = app / site
    for path, content in files.items():
        write_text(root / path, content)
    info = root / f"{name.replace('-', '_')}-1.0.dist-info"
    headers = [f"Requires-Dist: {item}" for item in requires]
    description = "Requires-Dist: not-a-header"
    write_text(
        info / "METADATA",
        "\n".join(["Metadata-Version: 2.4", f"Name: {name}", "Version: 1.0", *headers])
        + f"\n\n{description}\n",
    )
    write_text(info / "RECORD", "".join(f"{path},,\n" for path in (*files, *record)))
    if direct_url is not None:
        write_text(info / "direct_url.json", json.dumps(direct_url))
    return root


def scan(app: Path) -> DepsReport:
    return inspect_dependencies(app, now=NOW)


def only(report: DepsReport) -> PackageReport:
    (package,) = report.packages
    return package


def names(report: DepsReport) -> list[str]:
    return [item.name for item in report.packages]


# --- reading the environment ---------------------------------------------


def test_packages_are_never_imported(app: Path) -> None:
    source = f'raise RuntimeError("imported")\n{DEFAULT}'
    install(app, "trap", {"trap/__init__.py": source, "sitecustomize.py": source})
    write_text(app / "main.py", "import trap\n")
    package = only(scan(app))
    assert package.is_direct
    assert package.hits[0].location.line_start == 2
    assert "trap" not in sys.modules


@pytest.mark.parametrize("listed", ["../../../../outside.py", "pkg/../../../../../outside.py"])
def test_record_paths_outside_the_environment_are_not_read(app: Path, listed: str) -> None:
    write_text(app / "outside.py", DEFAULT)
    install(app, "sneaky", {"pkg/__init__.py": ""}, record=(listed,))
    report = scan(app)
    assert report.packages == ()
    assert report.analyzed_files == 1


def test_absolute_record_paths_are_not_read(app: Path) -> None:
    outside = write_text(app / "outside.py", DEFAULT)
    install(app, "sneaky", {"pkg/__init__.py": ""}, record=(str(outside),))
    report = scan(app)
    assert report.packages == ()
    assert "outside the environment" in report.unchecked[0].reason


@pytest.mark.parametrize("folder", [False, True])
def test_symlinks_that_leave_the_environment_are_not_read(app: Path, folder: bool) -> None:
    outside = write_text(app / "elsewhere" / "mod.py", DEFAULT)
    site = install(app, "linked", {"real/__init__.py": ""}, record=("pkg/mod.py",))
    try:
        if folder:
            (site / "pkg").symlink_to(outside.parent, target_is_directory=True)
        else:
            (site / "pkg").mkdir()
            (site / "pkg" / "mod.py").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are not available")
    report = scan(app)
    assert report.packages == ()
    assert "1 file missing or outside" in report.unchecked[0].reason


@pytest.mark.parametrize(
    "site", [f".venv/{SITE}", f"venv/{SITE}", ".venv/Lib/site-packages", f".venv/lib64/{SITE[4:]}"]
)
def test_environment_layouts(app: Path, site: str) -> None:
    install(app, "pkg", {"pkg.py": DEFAULT}, site=site)
    assert names(scan(app)) == ["pkg"]


def test_environment_option(app: Path) -> None:
    install(app, "pkg", {"pkg.py": DEFAULT}, site=f"other/{SITE}")
    with pytest.raises(AppPathError):
        scan(app)
    assert names(inspect_dependencies(app, "other", now=NOW)) == ["pkg"]


def test_editable_and_unreadable_installs_are_listed_as_not_checked(app: Path) -> None:
    editable = {"url": "file:///src/mine", "dir_info": {"editable": True}}
    install(app, "mine", {"mine_finder.py": DEFAULT}, direct_url=editable)
    site = install(app, "bare", {"bare.py": DEFAULT})
    (site / "bare-1.0.dist-info" / "RECORD").unlink()
    write_text(site / "ancient-2.0-py3.12.egg-info", "Name: ancient\n")
    report = scan(app)
    assert report.packages == ()
    assert [(item.name, item.version) for item in report.unchecked] == [
        ("ancient", "2.0"),
        ("bare", "1.0"),
        ("mine", "1.0"),
    ]
    assert "mine 1.0: editable install" in render_deps_report(report, "text")


def test_large_and_broken_files_are_counted(app: Path) -> None:
    big = DEFAULT + "#" * 1_048_576
    install(app, "pkg", {"pkg/big.py": big, "pkg/broken.py": 'model = ("gpt-old"'})
    report = scan(app)
    assert report.packages == ()
    assert report.unread_files == 2


# --- what is reported -----------------------------------------------------


def test_only_defaults_and_calls_are_reported(app: Path) -> None:
    files = {
        "pkg/a.py": DEFAULT,
        "pkg/b.py": 'client.create(model="gpt-old")\n',
        "pkg/c.py": 'MODELS = ["gpt-old"]\n',
        "pkg/d.py": 'encoding_for_model("gpt-old")\n',
        "pkg/e.py": 'print("gpt-old")\n',
        "pkg/f.py": 'def load(model="org/open-7b"): ...\n',
        "pkg/g.py": 'def ask(model="gpt-new"): ...\n',
    }
    install(app, "pkg", files)
    report = scan(app)
    assert [item.usage.value for item in only(report).hits] == ["default", "call"]
    assert report.not_reported == {"option": 1, "tokenizer": 1, "other": 1, "open_model": 1}


def test_tests_examples_and_docs_inside_packages_are_skipped(app: Path) -> None:
    folders = ("tests", "examples", "docs", "benchmarks", "evals")
    install(app, "pkg", {f"pkg/{name}/mod.py": DEFAULT for name in folders})
    (hit,) = only(scan(app)).hits
    # An evals package is a product feature here, unlike in an app.
    assert hit.location.path == "pkg/evals/mod.py"


def test_model_listing_packages_are_skipped_and_shown(app: Path) -> None:
    install(app, "litellm", {"litellm/__init__.py": DEFAULT})
    report = scan(app)
    assert "litellm" in SKIPPED_PACKAGES
    assert report.packages == ()
    assert "Skipped (they list or serve models): litellm 1.0" in render_deps_report(report, "text")


def test_a_shared_constant_is_reported_where_it_is_set(app: Path) -> None:
    source = 'DEFAULT_MODEL = "gpt-old"\n\nclient.create(model=DEFAULT_MODEL)\n'
    install(app, "pkg", {"pkg.py": source})
    (hit,) = only(scan(app)).hits
    assert (hit.location.line_start, hit.usage.value) == (1, "default")


@pytest.mark.parametrize(
    ("path", "source", "confidence"),
    [
        ("pkg/llm.py", DEFAULT, Confidence.MEDIUM),
        ("pkg/azure/llm.py", DEFAULT, Confidence.LOW),
        ("pkg/azure/llm.py", f"import openai\n{DEFAULT}", Confidence.LOW),
        ("pkg/llm.py", 'def ask(azure_deployment="gpt-old"): ...\n', Confidence.LOW),
        ("pkg/llm.py", 'class A:\n    azure_deployment: str = "gpt-old"\n', Confidence.LOW),
        ("pkg/llm.py", 'class AzureJudge:\n    model: str = "gpt-old"\n', Confidence.LOW),
        # An Azure client elsewhere in the file says nothing about this default.
        ("pkg/llm.py", f"{DEFAULT}other = AzureOpenAI()\n", Confidence.MEDIUM),
    ],
)
def test_azure_lowers_confidence(app: Path, path: str, source: str, confidence: Confidence) -> None:
    install(app, "pkg", {path: source})
    (hit,) = only(scan(app)).hits
    assert hit.finding.confidence is confidence


def test_repeated_hits_are_grouped(app: Path) -> None:
    install(app, "pkg", {f"pkg/m{number:02}.py": DEFAULT for number in range(60)})
    report = scan(app)
    text = render_deps_report(report, "text")
    assert len(only(report).hits) == 60
    assert text.count("pkg 1.0 ") == 1
    assert "gpt-old  (60 places)" in text
    assert text.count("pkg/m") == 3
    assert "and 57 more in the JSON report" in text
    assert len(json.loads(render_deps_report(report, "json"))["packages"][0]["hits"]) == 60


def test_text_report_wording(app: Path) -> None:
    install(app, "pkg", {"pkg.py": DEFAULT, "moved.py": DEFAULT.replace("gpt-old", "gpt-moved")})
    write_text(app / "app" / "evals.py", "\n\nimport pkg\n")
    text = render_deps_report(scan(app), "text")
    assert "pkg 1.0   direct (imported in app/evals.py:3)" in text
    assert "  OpenAI provider, default model  gpt-old\n" in text
    assert "  Shut down 2026-01-01 (252 days ago)   Replacement: gpt-new\n" in text
    assert "calls still work, but gpt-new answers them" in text
    assert "has a default or a call that uses a retiring model" in text
    assert "will break" not in text


def test_control_characters_in_package_names_are_escaped(app: Path) -> None:
    install(app, "pkg\x1b[31m", {"pkg.py": DEFAULT})
    assert "\x1b" not in render_deps_report(scan(app), "text")


# --- direct and indirect --------------------------------------------------


def test_direct_indirect_and_order(app: Path) -> None:
    soon = DEFAULT.replace("gpt-old", "gpt-soon")
    later = DEFAULT.replace("gpt-old", "gpt-later")
    install(app, "zeta", {"zeta.py": later}, requires=("Middle.Part>=1",))
    install(app, "alpha", {"alpha.py": soon})
    install(app, "middle-part", {"middle.py": ""}, requires=('deep ; python_version > "3"',))
    install(app, "deep", {"deep.py": DEFAULT})
    install(app, "loner", {"loner.py": soon})
    write_text(app / "main.py", "import zeta\nfrom alpha import ask\n")
    report = scan(app)
    assert [(item.name, item.is_direct, item.required_by) for item in report.packages] == [
        ("alpha", True, None),
        ("zeta", True, None),
        ("deep", False, "zeta"),
        ("loner", False, None),
    ]
    text = render_deps_report(report, "text")
    assert "deep 1.0   indirect (installed because of zeta)" in text
    assert "no imported package requires it" in text


def test_a_certain_requirement_explains_a_package_before_an_extra(app: Path) -> None:
    install(app, "a", {"a.py": ""}, requires=('deep ; extra == "all"',))
    install(app, "b", {"b.py": ""}, requires=("deep",))
    install(app, "deep", {"deep.py": DEFAULT})
    write_text(app / "main.py", "import a, b\n")
    assert only(scan(app)).required_by == "b"


def test_import_names_come_from_record(app: Path) -> None:
    install(app, "Fancy-Name", {"plain/__init__.py": DEFAULT})
    install(app, "plain", {"other.py": DEFAULT})
    write_text(app / "main.py", "from plain import ask\n")
    direct = {item.name: item.is_direct for item in scan(app).packages}
    assert direct == {"Fancy-Name": True, "plain": False}


def test_namespace_packages_are_told_apart(app: Path) -> None:
    for name in ("one", "two"):
        install(app, f"ns-{name}", {f"ns/{name}/__init__.py": DEFAULT, "ns/__init__.py": ""})
    write_text(app / "main.py", "from ns import one\nimport ns.missing\n")
    direct = {item.name: item.is_direct for item in scan(app).packages}
    assert direct == {"ns-one": True, "ns-two": False}


def test_the_apps_own_module_is_not_a_package(app: Path) -> None:
    install(app, "utils", {"utils.py": DEFAULT})
    write_text(app / "utils.py", "")
    write_text(app / "main.py", "import utils\n")
    assert not only(scan(app)).is_direct


# --- command and exit codes -----------------------------------------------


def test_missing_environment_exits_2(app: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["app", "deps"]) == 2
    assert "samyak app deps --env path/to/venv" in capsys.readouterr().err
    assert main(["app", "deps", "--env", "nowhere"]) == 2
    (app / "empty").mkdir()
    assert main(["app", "deps", "--env", "empty"]) == 2
    captured = capsys.readouterr()
    assert "No site-packages folder found in empty" in captured.err
    assert captured.out == ""


def test_missing_catalog_exits_2(
    app: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install(app, "pkg", {"pkg.py": DEFAULT})
    monkeypatch.setenv("SAMYAK_CACHE_DIR", str(tmp_path / "no-cache"))
    with pytest.raises(AppCatalogError):
        scan(app)
    assert main(["app", "deps"]) == 2
    assert "samyak model update" in capsys.readouterr().err


def test_exit_codes(app: Path, capsys: pytest.CaptureFixture[str]) -> None:
    install(app, "pkg", {"pkg.py": DEFAULT})
    fail = ["app", "deps", "--fail-on", "retired"]
    assert main(["app", "deps"]) == 0
    assert main(fail) == 0
    assert main([*fail, "--fail-include-indirect"]) == 1
    write_text(app / "main.py", "import pkg\n")
    capsys.readouterr()
    assert main(fail) == 1
    assert "'gpt-old'" in capsys.readouterr().err
    assert main(["app", "deps", "--fail-within", "0"]) == 1


def test_options_and_low_confidence_never_fail(app: Path) -> None:
    install(app, "pkg", {"pkg/a.py": 'MODELS = ["gpt-old"]\n', "pkg/azure.py": DEFAULT})
    write_text(app / "main.py", "import pkg.a\n")
    assert only(scan(app)).is_direct
    assert main(["app", "deps", "--fail-on", "deprecated"]) == 0


def test_json_output_file(app: Path) -> None:
    install(app, "pkg", {"pkg.py": DEFAULT})
    write_text(app / "main.py", "import pkg\n")
    assert main(["app", "deps", "--format", "json", "--output", "out.json"]) == 0
    payload = json.loads((app / "out.json").read_text(encoding="utf-8"))
    assert payload["capability"] == "app_deps"
    assert payload["environment"] == ".venv"
    (package,) = payload["packages"]
    assert package["relationship"] == "direct"
    assert package["imported_at"] == {"path": "main.py", "line_start": 1}
    assert package["hits"][0]["usage"] == "default"
    assert package["hits"][0]["setting"] == "model"
