"""Deprecation pages in their January 2027 layout, and layouts we cannot read."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import test_model_openai_http as openai_http
import test_model_together_http as together_http
import test_model_update as updates
from samyak.cli import main
from samyak.model.catalog import CatalogOverlay, ModelCatalog
from samyak.model.errors import ModelCatalogError
from samyak.model.facts import FactStatus, LifecycleState, Reroute
from samyak.model.identity import IdentityKind, ModelIdentity
from samyak.model.markdown import has_unread_table
from samyak.model.providers import anthropic, fireworks, google, openai, together
from samyak.model.providers.anthropic.sources import DEPRECATIONS_URL as ANTHROPIC_URL
from samyak.model.providers.fireworks.sources import CHANGELOG_URL as FIREWORKS_URL
from samyak.model.providers.google.sources import DEPRECATIONS_URL as GOOGLE_URL
from samyak.model.providers.openai.sources import DEPRECATIONS_URL as OPENAI_URL
from samyak.model.providers.together.fetch import refresh_together_catalog
from samyak.model.providers.together.sources import CHANGELOG_URL as TOGETHER_CHANGELOG_URL
from samyak.model.providers.together.sources import DEPRECATIONS_URL as TOGETHER_URL
from samyak.model.records import ModelRecord
from samyak.model.serialize import catalog_from_json, catalog_to_json
from samyak.model.store import FileCatalogStore

FIXTURES = Path(__file__).parent / "fixtures" / "models"
NOW = "2027-01-01T12:00:00+00:00"


def _text(relative: str) -> str:
    return (FIXTURES / relative).read_text(encoding="utf-8")


def _build(provider: Any, build: Callable[..., ModelCatalog], url: str, body: str) -> ModelCatalog:
    source = provider.captured_markdown(
        source_id=provider.SOURCE_ID_DEPRECATIONS, source_url=url, body=body, retrieved_at=NOW
    )
    return build((source,), generated_at=NOW, verified_at=NOW, overlay=CatalogOverlay.BUNDLED)


def _openai(body: str) -> dict[str, ModelRecord]:
    catalog = _build(openai, openai.catalog_from_openai_sources, OPENAI_URL, body)
    return {item.provider_model_id: item for item in catalog.models}


def _anthropic(body: str) -> dict[str, ModelRecord]:
    catalog = _build(anthropic, anthropic.catalog_from_anthropic_sources, ANTHROPIC_URL, body)
    return {item.provider_model_id: item for item in catalog.models}


def _google(body: str) -> dict[str, ModelRecord]:
    catalog = _build(google, google.catalog_from_google_sources, GOOGLE_URL, body)
    return {item.provider_model_id: item for item in catalog.models}


def _together(body: str) -> dict[str, ModelRecord]:
    catalog = _build(together, together.catalog_from_together_sources, TOGETHER_URL, body)
    return {item.provider_model_id: item for item in catalog.models}


# --- OpenAI's "Past deprecations" columns ---------------------------------

OPENAI_PAGE = _text("openai/deprecations-2027-01.md")


def test_openai_past_models_are_retired_with_dates_and_replacement() -> None:
    models = _openai(OPENAI_PAGE)
    retired = {key for key, item in models.items() if item.lifecycle.value == "retired"}
    assert len(retired) == 131
    for model_id, when, successor in (
        ("gpt-5-mini", "2026-12-11", "gpt-6.1-terra"),
        ("o3", "2026-12-11", "gpt-6.2-sol"),
        ("gpt-4-turbo", "2026-10-23", "gpt-5.6-sol"),
    ):
        record = models[model_id]
        assert record.lifecycle.value is LifecycleState.RETIRED
        assert record.retirement_at.value == when
        assert [item.provider_model_id for item in record.replacement.value or ()] == [successor]
    assert models["gpt-5-mini"].deprecated_at.value == "2026-06-11"  # Notice date


def test_openai_upcoming_models_stay_deprecated() -> None:
    record = _openai(OPENAI_PAGE)["gpt-4o-mini"]
    assert record.lifecycle.value is LifecycleState.DEPRECATED
    assert record.retirement_at.value == "2027-01-14"


def test_openai_feature_rows_are_not_models() -> None:
    models = _openai(OPENAI_PAGE)
    assert not [item for item in models if "/" in item or " " in item or "api" in item.lower()]
    # "Fine-tuning on `davinci`" lists other replacements than the model's own row.
    (successor,) = models["davinci"].replacement.value or ()
    assert successor.provider_model_id == "davinci-002"
    # "New fine-tuning training on `babbage-002`" ended long before the model did.
    assert models["babbage-002"].retirement_at.value == "2026-09-28"


def test_openai_plain_words_in_the_shared_column_are_not_models() -> None:
    page = (
        "# Deprecations\n\n## Past deprecations\n\n"
        "| Shutdown date | Affected model or feature | Listed replacement | Notice date |\n"
        "| --- | --- | --- | --- |\n"
        "| Dec 1, 2026 | playground | `gpt-new` | Jun 1, 2026 |\n"
        "| Dec 1, 2026 | `gpt-old` | `gpt-new` | Jun 1, 2026 |\n"
    )
    assert set(_openai(page)) == {"gpt-old"}


# --- a layout change is a failure, not a smaller catalog --------------------


@pytest.mark.parametrize(
    ("old", "new", "section"),
    [
        ("Affected model or feature", "Retired offering", "Past deprecations"),
        ("| Affected model |", "| Offering |", "Upcoming deprecations"),
        ("| Shutdown date |", "| Ends |", "Upcoming deprecations"),
        ("## Past deprecations", "## Shut down earlier", "Shut down earlier"),
    ],
)
def test_openai_layout_changes_name_the_section(old: str, new: str, section: str) -> None:
    assert old in OPENAI_PAGE
    with pytest.raises(ModelCatalogError, match=f'"{section}"'):
        _openai(OPENAI_PAGE.replace(old, new))


def test_openai_unreadable_table_format_fails() -> None:
    head, _, _ = OPENAI_PAGE.partition("## Past deprecations")
    page = head + "## Past deprecations\n\n<table><tr><td>`gpt-4-turbo`</td></tr></table>\n"
    with pytest.raises(ModelCatalogError, match='"Past deprecations"'):
        _openai(page)


ANTHROPIC_PAGE = _text("anthropic/deprecations-2027-01.md")


@pytest.mark.parametrize(
    ("old", "new", "section"),
    [
        ("API model name", "Identifier", "Model status"),
        ("Deprecated model |", "Identifier |", "2026-11-23: Claude Opus 4.5 model"),
        ("`claude-opus-4-5-20251101` |", "Opus 4.5 |", "2026-11-23: Claude Opus 4.5 model"),
    ],
)
def test_anthropic_layout_changes_name_the_section(old: str, new: str, section: str) -> None:
    assert old in ANTHROPIC_PAGE
    with pytest.raises(ModelCatalogError, match=f'"{section}"'):
        _anthropic(ANTHROPIC_PAGE.replace(old, new))


GOOGLE_PAGE = _text("google/aistudio-html-deprecations.md")


def test_google_layout_change_names_the_section() -> None:
    with pytest.raises(ModelCatalogError, match='"Gemini 4 models"'):
        _google(GOOGLE_PAGE.replace("\nModel\n", "\nOffering\n"))


def test_google_section_with_no_readable_model_fails() -> None:
    page = (
        "# Gemini deprecations\n\n## Gemini 9 models\n\n"
        "| Model | Shutdown date |\n|---|---|\n| `gemini-9` | N/A |\n\n"
        "### Deprecated models\n\n| Model | Shutdown date |\n|---|---|\n| Gemini Eight | N/A |\n"
    )
    with pytest.raises(ModelCatalogError, match='"Deprecated models"'):
        _google(page)


def test_google_agent_and_field_tables_are_not_failures() -> None:
    assert "Managed agents" in GOOGLE_PAGE
    assert len(_google(GOOGLE_PAGE)) > 50


TOGETHER_PAGE = _text("together/deprecations.md")


@pytest.mark.parametrize(
    ("old", "new", "section"),
    [
        (
            "| Removal date | Model | Recommended",
            "| Removal date | Name | Recommended",
            "Scheduled",
        ),
        ("| Removal date | Model | Supported", "| Ends | Model | Supported", "Inference"),
        ("| Original model |", "| From |", "Active model redirects"),
    ],
)
def test_together_layout_changes_name_the_section(old: str, new: str, section: str) -> None:
    assert old in TOGETHER_PAGE
    with pytest.raises(ModelCatalogError, match=f'"{section}'):
        _together(TOGETHER_PAGE.replace(old, new))


def test_together_changelog_layout_change_fails_the_refresh() -> None:
    """The changelog is optional, but a table we cannot read is not a missing page."""
    changelog = (
        _text("together/changelog.md")
        + "\n## Model deprecations\n\n| When | What |\n| --- | --- |\n| 2027-01-01 | Kimi |\n"
    )
    pages = together_http._official_pages(
        **{TOGETHER_CHANGELOG_URL: together_http.FixtureHop(body=changelog.encode())}
    )
    result = refresh_together_catalog(
        together_http._transport(pages), generated_at=NOW, verified_at=NOW
    )
    assert not result.ok
    assert result.catalog is None
    assert '"Model deprecations"' in (result.error or "")


def test_together_policy_tables_and_display_names_are_not_failures() -> None:
    policy = (
        "\n## Deprecation policy\n\n| Model type | Notice |\n| --- | --- |\n| Preview | 24h |\n"
    )
    assert _together(TOGETHER_PAGE + policy).keys() == _together(TOGETHER_PAGE).keys()
    changelog = (
        _text("together/changelog.md") + "\n## Model redirects\n\n"
        "| Original model | Redirects to |\n| --- | --- |\n| `Kimi-K2` | `Kimi-K2-0905` |\n"
    )
    pages = together_http._official_pages(
        **{TOGETHER_CHANGELOG_URL: together_http.FixtureHop(body=changelog.encode())}
    )
    assert refresh_together_catalog(
        together_http._transport(pages), generated_at=NOW, verified_at=NOW
    ).ok


def test_fireworks_changelog_table_without_models_fails() -> None:
    notice = "\n## Model deprecations\n\nThese models will be removed on January 9, 2027.\n\n"
    table = "| Offering | Date |\n| --- | --- |\n| {} | 2027-01-09 |\n"

    def parse(row: str) -> object:
        source = fireworks.captured_markdown(
            source_id="fireworks-docs-changelog",
            source_url=FIREWORKS_URL,
            body=_text("fireworks/changelog.md") + notice + table.format(row),
            retrieved_at=NOW,
        )
        return fireworks.parse_fireworks_sources((source,))

    with pytest.raises(ModelCatalogError, match='"Model deprecations"'):
        parse("Some model")


def test_update_keeps_saved_data_and_exits_non_zero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    good = updates.FixtureHop(body=OPENAI_PAGE.encode())
    updates._patch_cli_transport(monkeypatch, updates._official_pages(**{OPENAI_URL: good}))
    assert main(["model", "update", "openai"]) == 0
    saved = FileCatalogStore().catalog_path.read_bytes()
    capsys.readouterr()

    changed = OPENAI_PAGE.replace("Affected model or feature", "Retired offering")
    bad = updates.FixtureHop(body=changed.encode())
    updates._patch_cli_transport(monkeypatch, updates._official_pages(**{OPENAI_URL: bad}))
    assert main(["model", "update", "openai"]) == 2
    captured = capsys.readouterr()
    assert '"Past deprecations"' in captured.err
    assert "not changed" in captured.err
    assert "complete" not in captured.out
    assert FileCatalogStore().catalog_path.read_bytes() == saved


@pytest.mark.parametrize(
    ("text", "unread"),
    [
        ("| a | b |\n| --- | --- |\n| 1 | 2 |", False),
        ("Prose with a | pipe", False),
        ("---", False),
        ("a | b\n--- | ---\n1 | 2", True),
        ("| a | b |\n| --- | --- |\n| 1 | 2", True),
        ("<table>", True),
        ("{% table %}", True),
    ],
)
def test_has_unread_table(text: str, unread: bool) -> None:
    assert has_unread_table(text) is unread


# --- Anthropic's undated ids -----------------------------------------------


def test_anthropic_statement_saves_the_undated_alias() -> None:
    models = _anthropic(ANTHROPIC_PAGE)
    alias = models["claude-sonnet-4-5"]
    assert alias.identity_kind is IdentityKind.ALIAS
    assert alias.resolves_to.value == ModelIdentity("anthropic", "claude-sonnet-4-5-20250929")
    assert alias.lifecycle.value is LifecycleState.RETIRED
    assert alias.retirement_at.value == "2026-11-30"
    assert models["claude-sonnet-4-5-20250929"].aliases.value == ("claude-sonnet-4-5",)
    assert models["claude-opus-4-5"].lifecycle.value is LifecycleState.DEPRECATED


def test_anthropic_aliases_are_never_guessed() -> None:
    page = ANTHROPIC_PAGE.replace("This retirement includes", "This section mentions")
    models = _anthropic(page)
    assert "claude-sonnet-4-5" not in models
    assert "claude-opus-4-1" not in _anthropic(ANTHROPIC_PAGE)


# --- Gemini reroutes ---------------------------------------------------------


@pytest.mark.parametrize(
    ("model_id", "target", "start"),
    [
        ("gemini-2.5-flash", "gemini-3.5-flash-lite", "2026-12-01"),
        ("gemini-2.5-pro", "gemini-3.8-flash", "2026-12-01"),
        ("gemini-4-argon", "gemini-4-carbon", "2026-12-15"),
        ("gemini-embedding-2-preview", "gemini-embedding-2", "2026-11-06"),
        ("gemini-3.7-flash", "gemini-3.8-flash", None),
    ],
)
def test_google_reroutes_are_their_own_fact(model_id: str, target: str, start: str | None) -> None:
    record = _google(GOOGLE_PAGE)[model_id]
    identity = ModelIdentity("google", target)
    assert record.rerouting.value == Reroute(target=identity, effective_from=start)
    assert record.replacement.value == (identity,)
    assert record.lifecycle.value is not LifecycleState.RETIRED


def test_google_shutdown_without_rerouting_stays_retired() -> None:
    models = _google(GOOGLE_PAGE)
    assert models["lyria-realtime-exp"].lifecycle.value is LifecycleState.RETIRED
    assert models["lyria-realtime-exp"].rerouting.status is FactStatus.NOT_VERIFIED
    assert models["gemini-2.5-flash-preview-05-20"].lifecycle.value is LifecycleState.RETIRED


@pytest.mark.parametrize(
    "note",
    [
        "`gemini-b` (the endpoint does not automatically route API requests to `gemini-b`)",
        "`gemini-b` (API requests to `gemini-z-1` route to `gemini-b-1`)",
        "`gemini-b-1` (API requests to `gemini-a-1` no longer route to `gemini-b-1`)",
        "`gemini-b-1` (update your model string to `gemini-b-1`)",
    ],
)
def test_google_other_wording_is_not_a_reroute(note: str) -> None:
    page = (
        "# Gemini deprecations\n\n## Gemini 9 models\n\n"
        "| Model | Shutdown date | Recommended replacement |\n|---|---|---|\n"
        f"| `gemini-a-1` | N/A | {note} |\n"
    )
    assert _google(page)["gemini-a-1"].rerouting.status is FactStatus.NOT_VERIFIED


def test_rerouting_round_trips_and_is_optional_in_json() -> None:
    catalog = _build(google, google.catalog_from_google_sources, GOOGLE_URL, GOOGLE_PAGE)
    text = catalog_to_json(catalog)
    assert catalog_from_json(text) == catalog
    rows = {item["provider_model_id"]: item for item in catalog.to_dict()["models"]}
    assert rows["gemini-2.5-flash"]["rerouting"]["value"] == {
        "target": {
            "provider_id": "google",
            "provider_model_id": "gemini-3.5-flash-lite",
            "samyak_id": "google:gemini-3.5-flash-lite",
        },
        "effective_from": "2026-12-01",
    }
    # Absent elsewhere, so catalogs saved before this field existed still load.
    assert "rerouting" not in rows["lyria-realtime-exp"]


def test_rerouting_cannot_target_itself() -> None:
    record = _google(GOOGLE_PAGE)["gemini-2.5-flash"]
    fact = record.rerouting
    with pytest.raises(ModelCatalogError, match="itself"):
        ModelRecord(identity=ModelIdentity("google", "gemini-3.5-flash-lite"), rerouting=fact)


def test_openai_http_refresh_reads_the_current_page() -> None:
    hop = openai_http.FixtureHop(body=OPENAI_PAGE.encode())
    result = openai_http.refresh_openai_catalog(
        openai_http._transport(openai_http._official_pages(**{OPENAI_URL: hop})),
        generated_at=NOW,
        verified_at=NOW,
    )
    assert result.ok and not result.partial
