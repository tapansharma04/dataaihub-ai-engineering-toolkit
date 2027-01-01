"""NVIDIA hosted-endpoint adapter, capture, and app-check tests. No live network.

Notice wording, slug spellings, and id mismatches are copied from documents
NVIDIA published on 2027-01-01.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from samyak.app.extractors.python_ast import extract_python_observations
from samyak.app.observations import ObservationKind
from samyak.cli import main
from samyak.model.facts import FactStatus, LifecycleState
from samyak.model.http import FixtureHop, FixtureTransport, TransportSecurityError
from samyak.model.override_diagnostic import diagnose_overrides
from samyak.model.providers.nvidia import NvidiaParseError, captured_document, parse_nvidia_sources
from samyak.model.providers.nvidia.fetch import nvidia_docs_policy, refresh_nvidia_catalog
from samyak.model.providers.nvidia.sources import (
    LISTING_URL,
    SOURCE_ID_MODEL_CARD_PREFIX,
    SOURCE_ID_MODEL_PAGE_PREFIX,
    model_page_descriptors,
    source_url_for_id,
)
from samyak.model.source_archive import refresh_id_from_stamp
from samyak.model.store import FileCatalogStore
from samyak.model.update import update_nvidia_catalog

STAMP = "2027-01-01T12:00:00+00:00"
JSON_HEADERS = (("Content-Type", "application/json"),)
NOTICE = (
    "This API will be deprecated on {0}. It will no longer be supported after {1}. "
    "Please transition to another model to avoid any service interruptions. For more models "
    "information, visit our <a href='https://docs.api.nvidia.com/nim/reference/llm-apis' "
    "target='_blank'>API Reference</a>."
)


@pytest.fixture(autouse=True)
def deny_live_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("NVIDIA tests must not use the network")

    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr("urllib.request.urlopen", blocked)


def _page_url(slug: str) -> str:
    return source_url_for_id(f"{SOURCE_ID_MODEL_PAGE_PREFIX}:{slug}")


def _card_url(slug: str) -> str:
    return source_url_for_id(f"{SOURCE_ID_MODEL_CARD_PREFIX}:{slug}")


def _index_url(page: str) -> str:
    return source_url_for_id(f"nvidia-docs-index:{page}")


def _json(payload: object) -> FixtureHop:
    return FixtureHop(headers=JSON_HEADERS, body=json.dumps(payload).encode())


def _spec(model_id: str | None, notice: str | None = None, **attributes: object) -> FixtureHop:
    properties = {} if model_id is None else {"model": {"type": "string", "default": model_id}}
    spec = {
        "info": {"title": "NVIDIA NIM API"},
        "components": {"schemas": {"ChatRequest": {"properties": properties}}},
    }
    if notice is not None:
        attributes["deprecationNotice"] = notice
    return _json({"openAPISpec": json.dumps(spec), "attributes": json.dumps(attributes)})


def _card(publisher: str, display_name: str | None, description: str = "") -> FixtureHop:
    artifact = {"publisher": publisher, "displayName": display_name, "description": description}
    return _json({"artifact": artifact})


def _index(*titles: str) -> FixtureHop:
    rows = "\n".join(
        f"| [{title}](https://docs.api.nvidia.com/x) | [Create](y) |" for title in titles
    )
    return FixtureHop(body=f"## Models\n\n| Model | Endpoint |\n| :-- | :-- |\n{rows}\n".encode())


def nvidia_pages(**overrides: FixtureHop) -> dict[str, FixtureHop]:
    """Fixture capture. Names without a page answer 404 or 403 like NVIDIA does."""
    missing = FixtureHop(status=404, headers=JSON_HEADERS)
    pages = {
        LISTING_URL: _json(
            {
                "data": [
                    {"id": "moonshotai/kimi-k3.1-pro", "context_window": 1048576},
                    {"id": "nvidia/nemotron-3.5-embed-1b"},
                    {"id": "snowflake/arctic-embed-l"},
                    {"id": "google/gemma-3-4b-it"},
                ]
            }
        ),
        _index_url("llm-apis"): _index(
            "openai / gpt-oss-120b",
            "mistralai / mixtral-8x7b-instruct",
            "thinking machines / inkling",
            "qwen / qwq-32b",
            "z-ai / glm4.7",
        ),
        _index_url("visual-models-apis"): _index("nvidia / nemotron-3\\_5-super-vl-120b-a12b"),
        _index_url("multimodal-apis"): _index("nvidia / nvclip"),
        _index_url("retrieval-apis"): _index("nvidia / nemotron-3-embed-1b"),
        _page_url("kimi-k3_1-pro"): _spec(
            "moonshotai/kimi-k3.1-pro",
            specifications={
                "contextLength": 1048576,
                "inputModalities": ["Text", "Image"],
                "outputModalities": ["Text"],
            },
            modelCapability={"functionCalling": True, "structuredOutput": False},
        ),
        _page_url("nemotron-3_5-embed-1b"): _spec("nvidia/nemotron-3.5-embed-1b"),
        _page_url("arctic-embed-l"): _spec(
            "snowflake/arctic-embed-l", NOTICE.format("12/19/2025", "12/19/2025")
        ),
        _page_url("gemma-3-4b-it"): FixtureHop(status=403, headers=JSON_HEADERS),
        _page_url("gpt-oss-120b"): _spec(
            "openai/gpt-oss-120b", NOTICE.format("09/02/2026", "09/02/2026")
        ),
        _page_url("mixtral-8x7b-instruct"): _spec(
            "mistralai/mixtral-8x7b-instruct-v0.1", NOTICE.format("07/27/2026", "07/27/2026")
        ),
        _page_url("inkling"): _spec(
            "thinkingmachines/inkling", NOTICE.format("12/31/2026", "01/15/2027")
        ),
        _page_url("qwq-32b"): _spec(
            "qwen/qwq-32b",
            "This API will be deprecated on 04/15/2026. It will no longer be supported after "
            "04/15/2026. Please use <a href='https://build.nvidia.com/openai/gpt-oss-120b' "
            "target='_blank'>openai/gpt-oss-120b</a> instead.",
        ),
        _page_url("nvclip"): _spec(
            "nvidia/nvclip", "NV-CLIP has been discontinued and is no longer available."
        ),
        _page_url("nemotron-3-embed-1b"): _spec(
            "nvidia/nemotron-3-embed-1b",
            "This API will be deprecated on 11/22/2026. It will no longer be supported from "
            "11/23/2026 at 1:00 AM PT (09:00 UTC). Please transition to "
            "<a href='https://build.nvidia.com/nvidia/nemotron-3_5-embed-1b' target='_blank'>"
            "Nemotron 3.5 Embed</a> or <a href='https://build.nvidia.com/z-ai/glm-5-3-flash'>x</a>.",
        ),
        _card_url("kimi-k3_1-pro"): _card(
            "moonshotai", "kimi-k3.1-pro", "# Kimi K3.1 Pro\n\n## Description\n"
        ),
        _card_url("nemotron-3_5-embed-1b"): _card(
            "nvidia", "nemotron-3.5-embed-1b", "# Nemotron 3.5 Embed 1B Overview\n"
        ),
        _card_url("arctic-embed-l"): _card("snowflake", "arctic-embed-l", "# Model Overview\n"),
        _card_url("gpt-oss-120b"): _card("openai", "gpt-oss-120b", "# GPT OSS 120B Overview\n"),
        _card_url("mixtral-8x7b-instruct"): _card("mistralai", "mixtral-8x7b-instruct-v0.1"),
        _card_url("inkling"): _card("thinkingmachines", "inkling", "# Inkling\n"),
        _card_url("qwq-32b"): _card("qwen", "qwq-32b", "# **Model Overview**\n"),
        _card_url("nvclip"): _card("nvidia", "nvclip", "# NV-CLIP (Commercial Foundation Model)\n"),
        _card_url("nemotron-3-embed-1b"): missing,
    }
    names = (
        "kimi-k3.1-pro",
        "nemotron-3.5-embed-1b",
        "glm4.7",
        "nemotron-3_5-super-vl-120b-a12b",
    )
    for name in names:
        for descriptor in model_page_descriptors(name):
            pages.setdefault(descriptor.url, missing)
    pages.update(overrides)
    return pages


def nvidia_transport(
    pages: dict[str, FixtureHop], *, clock: object | None = None
) -> FixtureTransport:
    return FixtureTransport(
        pages,
        policy=nvidia_docs_policy(),
        clock=clock if callable(clock) else (lambda: STAMP),
    )


def _refresh(pages: dict[str, FixtureHop] | None = None, *, stamp: str = STAMP):
    return refresh_nvidia_catalog(
        nvidia_transport(nvidia_pages() if pages is None else pages),
        generated_at=stamp,
        verified_at=stamp,
    )


def _records(**kwargs: object):
    result = _refresh(**kwargs)  # type: ignore[arg-type]
    assert result.ok and result.catalog is not None, result.error
    return {item.provider_model_id: item for item in result.catalog.models}


def _notice(text: str):
    url = _page_url("x")
    source = captured_document(
        source_id=f"{SOURCE_ID_MODEL_PAGE_PREFIX}:x",
        source_url=url,
        body=_spec("a/x", text).body.decode(),
        retrieved_at=STAMP,
    )
    return parse_nvidia_sources((source,))[0]


def test_delisted_model_is_retired_with_its_date() -> None:
    record = _records()["openai/gpt-oss-120b"]
    assert record.lifecycle.value is LifecycleState.RETIRED
    assert record.retirement_at.value == "2026-09-02"
    assert record.api_access.value is False
    assert record.lifecycle.provenance.source_url == _page_url("gpt-oss-120b")


def test_past_retirement_notice_wins_over_the_listing() -> None:
    assert _records()["snowflake/arctic-embed-l"].lifecycle.value is LifecycleState.RETIRED


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        ("2026-12-01", LifecycleState.DEPRECATED),
        ("2027-01-14", LifecycleState.DEPRECATED),
        ("2027-01-15", LifecycleState.RETIRED),
    ],
)
def test_scheduled_retirement_follows_the_end_of_support_date(
    day: str, expected: LifecycleState
) -> None:
    record = _records(stamp=f"{day}T12:00:00+00:00")["thinkingmachines/inkling"]
    assert record.lifecycle.value is expected
    assert record.deprecated_at.value == "2026-12-31"
    assert record.retirement_at.value == "2027-01-15"


def test_api_id_comes_from_the_specification_not_the_index_title() -> None:
    records = _records()
    assert "mistralai/mixtral-8x7b-instruct-v0.1" in records
    assert "mistralai/mixtral-8x7b-instruct" not in records
    assert not any(" " in model_id for model_id in records)


def test_listed_model_without_notice_is_active_with_capabilities() -> None:
    record = _records()["moonshotai/kimi-k3.1-pro"]
    assert record.lifecycle.value is LifecycleState.ACTIVE
    assert record.context_window.value.tokens == 1048576
    assert record.tool_calling.value is True
    assert record.structured_output.value is False
    assert [item.value for item in record.input_modalities.value] == ["text", "image"]


def test_listed_model_without_readable_specification_is_not_called_active() -> None:
    record = _records()["google/gemma-3-4b-it"]
    assert record.lifecycle.status is FactStatus.UNKNOWN


def test_display_names_come_from_the_endpoint_description() -> None:
    records = _records()
    name = records["moonshotai/kimi-k3.1-pro"].display_name
    assert name.status is FactStatus.KNOWN
    assert name.value == "Kimi K3.1 Pro"
    assert name.provenance.source_url == _card_url("kimi-k3_1-pro")
    # The API id and the endpoint slug differ; the slug joins the two documents.
    mixtral = records["mistralai/mixtral-8x7b-instruct-v0.1"]
    assert mixtral.display_name.value == "mixtral-8x7b-instruct-v0.1"


@pytest.mark.parametrize(
    ("display_name", "description", "expected"),
    [
        ("kimi-k3", "# Kimi-K3\n\n## Description\n", "Kimi-K3"),
        ("gpt-oss-120b", "# GPT OSS 120B Overview\n", "GPT OSS 120B"),
        ("qwen3-next-80b-a3b-instruct", "# **Qwen3-Next-80B-A3B-Instruct**\n", None),
        ("Mistral Large 4", "# mistral large 4\n", "Mistral Large 4"),
        # Titles that name a family, a section, or a weights file are not this model.
        ("gemma-3-27b-it", "# Gemma 3 model\n", "gemma-3-27b-it"),
        ("llama-3.1-70b-instruct", "## Model Information\n", "llama-3.1-70b-instruct"),
        (
            "nemotron-3-ultra-550b-a55b",
            "# NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4\n",
            "nemotron-3-ultra-550b-a55b",
        ),
        ("starcoder2-15b", "", "starcoder2-15b"),
    ],
)
def test_display_name_spelling(display_name: str, description: str, expected: str | None) -> None:
    card = _card("openai", display_name, description)
    records = _records(pages=nvidia_pages(**{_card_url("gpt-oss-120b"): card}))
    expected = expected or "Qwen3-Next-80B-A3B-Instruct"
    assert records["openai/gpt-oss-120b"].display_name.value == expected


@pytest.mark.parametrize(
    ("publisher", "expected"), [("snowflake", "Arctic Embed L"), ("someone-else", None)]
)
def test_listed_model_is_named_only_by_its_own_publisher(
    publisher: str, expected: str | None
) -> None:
    """A specification without an API id leaves the listing to establish it."""
    pages = nvidia_pages(
        **{
            _page_url("arctic-embed-l"): _spec(None),
            _card_url("arctic-embed-l"): _card(publisher, "Arctic Embed L"),
        }
    )
    record = _records(pages=pages)["snowflake/arctic-embed-l"]
    assert record.display_name.value == expected
    assert record.lifecycle.status is FactStatus.UNKNOWN


def test_unpublished_description_leaves_the_name_unverified() -> None:
    result = _refresh()
    record = next(
        item
        for item in result.catalog.models
        if item.provider_model_id == "nvidia/nemotron-3-embed-1b"
    )
    assert record.display_name.status is FactStatus.NOT_VERIFIED
    assert not result.partial


@pytest.mark.parametrize(
    ("hop", "stage"),
    [(FixtureHop(status=500), "FETCH"), (_card("openai", None), "PARSE"), (_json({}), "PARSE")],
)
def test_failed_description_is_reported_and_keeps_the_other_facts(
    hop: FixtureHop, stage: str
) -> None:
    result = _refresh(nvidia_pages(**{_card_url("gpt-oss-120b"): hop}))
    assert result.ok and result.partial
    assert f"SOURCE_{stage}_FAILED:nvidia-docs-model-card:gpt-oss-120b" in {
        item.code for item in result.notices
    }
    record = next(
        item for item in result.catalog.models if item.provider_model_id == "openai/gpt-oss-120b"
    )
    assert record.display_name.status is FactStatus.NOT_VERIFIED
    assert record.lifecycle.value is LifecycleState.RETIRED


def test_archived_descriptions_reproduce_the_catalog_names(tmp_path: Path) -> None:
    store = FileCatalogStore(root=tmp_path)
    update_nvidia_catalog(
        transport=nvidia_transport(nvidia_pages()),
        store=store,
        clock=lambda: STAMP,
        archive_sources=True,
    )
    report = diagnose_overrides(
        archive_root=store.models_dir / "source-archive",
        generations=(("nvidia", refresh_id_from_stamp(STAMP)),),
        catalog=store.load(),
        fact_name="display_name",
    )
    assert not [item for item in report.limitations if item.provider == "nvidia"]
    checks = {item.samyak_id: item.status for item in report.catalog_checks}
    assert checks["nvidia:openai/gpt-oss-120b"] == checks["nvidia:moonshotai/kimi-k3.1-pro"]
    assert "mismatch" not in checks.values()


def test_replacements_keep_only_captured_api_ids() -> None:
    records = _records()
    embed = records["nvidia/nemotron-3-embed-1b"].replacement.value
    assert [item.samyak_id for item in embed] == ["nvidia:nvidia/nemotron-3.5-embed-1b"]
    assert records["openai/gpt-oss-120b"].replacement.status is FactStatus.UNKNOWN


@pytest.mark.parametrize(
    ("text", "deprecated_at", "retirement_at"),
    [
        (
            "This API has been deprecated as of 01/16/2025. It will no longer be available "
            "after 01/30/2025.",
            "2025-01-16",
            "2025-01-30",
        ),
        (
            "This API will be deprecated on 12/14/2026 and shut down on 12/15/2026 at 1:00 AM PST.",
            "2026-12-14",
            "2026-12-15",
        ),
        ("NV-CLIP has been discontinued and is no longer available.", None, None),
    ],
)
def test_notice_wordings(text: str, deprecated_at: str | None, retirement_at: str | None) -> None:
    observation = _notice(text)
    assert observation.lifecycle is not None
    assert (observation.deprecated_at, observation.retirement_at) == (deprecated_at, retirement_at)


def test_unrecognized_notice_is_an_error_not_silence() -> None:
    with pytest.raises(NvidiaParseError, match="unrecognized retirement notice"):
        _notice("This endpoint is going away soon.")


def test_endpoint_without_a_model_parameter_is_not_a_record() -> None:
    pages = nvidia_pages(**{_page_url("inkling"): _spec(None)})
    result = _refresh(pages)
    assert result.ok and not result.partial
    assert not any("inkling" in item.samyak_id for item in result.catalog.models)


def test_unpublished_pages_are_coverage_notes_not_failures() -> None:
    result = _refresh()
    assert result.partial is False
    assert [item.code for item in result.notices] == ["DOCUMENTED_SUBSET:nvidia"]


def test_failed_page_is_reported_and_does_not_make_the_model_active() -> None:
    pages = nvidia_pages(**{_page_url("arctic-embed-l"): FixtureHop(status=500)})
    result = _refresh(pages)
    assert result.ok and result.partial
    assert "SOURCE_FETCH_FAILED:nvidia-docs-model-page:arctic-embed-l" in {
        item.code for item in result.notices
    }
    record = next(
        item for item in result.catalog.models if item.provider_model_id.endswith("arctic-embed-l")
    )
    assert record.lifecycle.status is FactStatus.UNKNOWN


def test_one_transient_failure_is_retried() -> None:
    good = nvidia_pages()[_page_url("gpt-oss-120b")]
    pages = nvidia_pages()
    pages[_page_url("gpt-oss-120b")] = (FixtureHop(status=503), good)  # type: ignore[assignment]
    result = _refresh(pages)
    assert result.ok and not result.partial


@pytest.mark.parametrize("url", [LISTING_URL, _index_url("llm-apis")])
def test_required_source_failure_fails_the_refresh(url: str) -> None:
    result = _refresh(nvidia_pages(**{url: FixtureHop(status=500)}))
    assert result.ok is False and result.catalog is None


def test_refresh_without_any_specification_fails() -> None:
    pages = {
        url: FixtureHop(status=403, headers=JSON_HEADERS) if url.endswith("/spec") else hop
        for url, hop in nvidia_pages().items()
    }
    assert _refresh(pages).ok is False


def test_delisted_record_survives_a_failed_page(tmp_path: Path) -> None:
    store = FileCatalogStore(root=tmp_path)
    update_nvidia_catalog(transport=nvidia_transport(nvidia_pages()), store=store)
    pages = nvidia_pages(**{_page_url("gpt-oss-120b"): FixtureHop(status=500)})
    result = update_nvidia_catalog(transport=nvidia_transport(pages), store=store)
    assert result.ok and result.partial
    record = next(
        item for item in store.load().models if item.samyak_id == "nvidia:openai/gpt-oss-120b"
    )
    assert record.lifecycle.value is LifecycleState.RETIRED
    # Its description was readable, but a name alone is not evidence of presence.
    assert record.display_name.value == "GPT OSS 120B"


@pytest.mark.parametrize(
    "url",
    [
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "https://api.ngc.nvidia.com/v2/orgs",
        "https://build.nvidia.com/v1/models",
        "http://integrate.api.nvidia.com/v1/models",
    ],
)
def test_policy_rejects_everything_but_the_documents(url: str) -> None:
    with pytest.raises(TransportSecurityError):
        nvidia_transport({}).get(url)


NVIDIA_URL = "https://integrate.api.nvidia.com/v1"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (f"from openai import OpenAI\nc = OpenAI(base_url='{NVIDIA_URL}')\n", "nvidia"),
        (f"import openai\nURL = '{NVIDIA_URL}'\nc = openai.AsyncOpenAI(base_url=URL)\n", "nvidia"),
        (
            "from langchain_openai import ChatOpenAI\n"
            f"c = ChatOpenAI(model='a', base_url='{NVIDIA_URL}')\n",
            "nvidia",
        ),
        ("from langchain_nvidia_ai_endpoints import ChatNVIDIA\n", "nvidia"),
        ("from openai import OpenAI\nc = OpenAI()\n", "openai"),
        ("from openai import OpenAI\nc = OpenAI(base_url=load())\n", "openai"),
        (
            "from openai import OpenAI\n"
            "c = OpenAI(base_url='https://integrate.api.nvidia.com.evil.example/v1')\n",
            "openai",
        ),
        (f"from openai import OpenAI\na = OpenAI()\nb = OpenAI(base_url='{NVIDIA_URL}')\n", None),
        (f"import openai, anthropic\na = openai.OpenAI(base_url='{NVIDIA_URL}')\n", None),
    ],
)
def test_scanner_attributes_the_serving_provider(source: str, expected: str | None) -> None:
    source += "x.create(model='some/model')\n"
    found = [
        item
        for item in extract_python_observations("app.py", source)
        if item.kind is ObservationKind.MODEL_REFERENCE
        and item.location.detected_value == "some/model"
    ]
    assert [item.provider_id for item in found] == [expected]


def test_app_check_flags_a_retired_nvidia_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SAMYAK_CACHE_DIR", str(tmp_path / "cache"))
    update_nvidia_catalog(transport=nvidia_transport(nvidia_pages()))
    project = tmp_path / "project"
    project.mkdir()
    (project / "bot.py").write_text(
        f"from openai import OpenAI\nclient = OpenAI(base_url='{NVIDIA_URL}')\n"
        "client.chat.completions.create(model='openai/gpt-oss-120b')\n",
        encoding="utf-8",
    )
    main(["app", "check", str(project), "--format", "json"])
    findings = json.loads(capsys.readouterr().out)["findings"]
    assert len(findings) == 1
    assert findings[0]["title"] == "Retired model reference"
    assert findings[0]["catalog_evidence"]["samyak_id"] == "nvidia:openai/gpt-oss-120b"
