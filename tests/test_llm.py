from __future__ import annotations

import asyncio
import gc
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import google.auth
import httpx
import pytest
from google.auth.exceptions import DefaultCredentialsError
from google.genai.errors import ClientError
from google.genai.types import Candidate, Content, GenerateContentResponse, Part
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.fallbacks import RunnableWithFallbacks
from langchain_core.utils._gateway import langsmith_gateway
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr, ValidationError

if TYPE_CHECKING:
    from app.core.config import Settings

AMBIENT_PROVIDER_ENV_VARS = (
    "OPENAI_API_TYPE",
    "OPENAI_API_BASE",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_PROXY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_GENAI_USE_ENTERPRISE",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "LANGCHAIN_GOOGLE_USE_INTERACTIONS_API",
    "LANGSMITH_GATEWAY",
    "LANGSMITH_GATEWAY_API_KEY",
    "LANGSMITH_API_KEY",
)

APP_SETTINGS_ENV_VARS = (
    "APP_ENV",
    "DATABASE_URL",
    "LLM_PROVIDER",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_CHAT_MODEL",
    "OPENAI_REASONING_EFFORT",
    "OPENAI_EMBEDDING_MODEL",
    "OPENAI_EMBEDDING_SEND_DIMENSIONS",
    "GEMINI_API_KEY",
    "GEMINI_CHAT_MODEL",
    "GEMINI_EMBEDDING_MODEL",
    "LLM_TEMPERATURE",
    "LLM_FALLBACK_ENABLED",
    "EMBEDDING_DIM",
    "SIMILARITY_THRESHOLD",
    "SUMMARY_TRIGGER_MESSAGES",
    "SUMMARY_TRIGGER_TOKENS",
    "SUMMARY_KEEP_MESSAGES",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
)


def _ai() -> ModuleType:
    """Import app.ai lazily after test environment isolation has run."""
    import app.ai as ai_pkg

    return ai_pkg


def _llm() -> Any:
    """Import app.ai.llm lazily after test environment isolation has run."""
    from app.ai import llm as llm_mod

    return llm_mod


def _settings_cls() -> type[Settings]:
    """Import Settings lazily after test environment isolation has run."""
    from app.core.config import Settings as settings_cls

    return settings_cls


def get_chat_model(**kwargs: Any) -> Any:
    return _llm().get_chat_model(**kwargs)


def get_fallback_chat_model(**kwargs: Any) -> Any:
    return _llm().get_fallback_chat_model(**kwargs)


def get_chat_model_with_fallback(**kwargs: Any) -> Any:
    return _llm().get_chat_model_with_fallback(**kwargs)


def get_embeddings_model(**kwargs: Any) -> Any:
    return _llm().get_embeddings_model(**kwargs)


@pytest.fixture(autouse=True)
def _clear_ambient_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate offline LLM tests from host provider and application settings env vars."""
    for env_var in (*AMBIENT_PROVIDER_ENV_VARS, *APP_SETTINGS_ENV_VARS):
        monkeypatch.delenv(env_var, raising=False)


def _make_settings(**overrides: Any) -> Settings:
    """Build an isolated Settings instance independent of .env and host env vars."""
    defaults: dict[str, Any] = {
        "llm_provider": "openai",
        "openai_api_key": None,
        "openai_base_url": None,
        "openai_chat_model": "gpt-6-luna",
        "openai_embedding_model": "text-embedding-3-small",
        "openai_embedding_send_dimensions": None,
        "gemini_api_key": None,
        "gemini_chat_model": "gemini-3.5-flash",
        "gemini_embedding_model": "gemini-embedding-2-preview",
        "llm_temperature": None,
        "llm_fallback_enabled": True,
        "embedding_dim": 1536,
    }
    defaults.update(overrides)
    return _settings_cls()(_env_file=None, **defaults)


def test_ambient_provider_env_vars_are_cleared_by_fixture() -> None:
    for env_var in (*AMBIENT_PROVIDER_ENV_VARS, *APP_SETTINGS_ENV_VARS):
        assert os.getenv(env_var) is None


def test_ai_module_imports_offline_without_api_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_exports = {
        "LLMConfigurationError",
        "LLMProvider",
        "get_chat_model",
        "get_chat_model_with_fallback",
        "get_embeddings_model",
        "get_fallback_chat_model",
    }

    ai_pkg = _ai()
    llm_mod = _llm()
    settings_cls = _settings_cls()
    assert expected_exports.issubset(set(llm_mod.__all__))
    assert expected_exports.issubset(set(ai_pkg.__all__))
    for name in expected_exports:
        assert hasattr(ai_pkg, name)

    # Ensure APP_SETTINGS_ENV_VARS stays in sync with Settings fields.
    assert {name.upper() for name in settings_cls.model_fields} <= set(APP_SETTINGS_ENV_VARS)

    # Simulate invalid/host app settings in the parent env to verify the child scrubs them all.
    monkeypatch.setenv("LLM_TEMPERATURE", "9.9")
    monkeypatch.setenv("EMBEDDING_DIM", "-5")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://remote-invalid.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-be-scrubbed")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-should-be-scrubbed")
    monkeypatch.setenv("LLM_PROVIDER", "unsupported")

    repo_root = str(Path(__file__).resolve().parent.parent)
    scrubbed_vars = (
        {var.upper() for var in AMBIENT_PROVIDER_ENV_VARS}
        | {var.upper() for var in APP_SETTINGS_ENV_VARS}
        | {field.upper() for field in settings_cls.model_fields}
    )
    env = {key: value for key, value in os.environ.items() if key.upper() not in scrubbed_vars}
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else repo_root
    )

    code = (
        "import app.ai as ai_pkg, app.ai.llm as llm_mod\n"
        f"expected = {sorted(expected_exports)!r}\n"
        "assert set(expected).issubset(set(llm_mod.__all__))\n"
        "assert set(expected).issubset(set(ai_pkg.__all__))\n"
        "for name in expected:\n"
        "    assert hasattr(ai_pkg, name)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Cold import failed: {proc.stderr or proc.stdout}"


def test_get_chat_model_openai_from_settings() -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_chat_model="gpt-4.1-mini",
        llm_temperature=0.3,
    )

    model = get_chat_model(app_settings=cfg)

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "gpt-4.1-mini"
    assert model.temperature == 0.3
    assert model.openai_api_base == "https://api.openai.com/v1"
    assert model.openai_api_key is not None
    assert model.openai_api_key.get_secret_value() == "test-openai-key"


@pytest.mark.parametrize("llm_temperature", [0.3, None])
@pytest.mark.parametrize("blank_key", [None, "", "   "])
def test_get_chat_model_openai_with_base_url(
    llm_temperature: float | None,
    blank_key: str | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=blank_key,
        openai_base_url="http://localhost:11434/v1",
        openai_chat_model="qwen2.5:7b",
        llm_temperature=llm_temperature,
    )

    model = get_chat_model(app_settings=cfg)

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "qwen2.5:7b"
    assert model.openai_api_base == "http://localhost:11434/v1"
    if llm_temperature is not None:
        assert model.temperature == llm_temperature
    assert model.openai_api_key is not None
    assert model.openai_api_key.get_secret_value() == "local-http-no-auth"


@pytest.mark.parametrize(
    "canonical_url",
    [
        "https://api.openai.com/v1",
        "https://api.openai.com/v1/",
        "HTTPS://API.OPENAI.COM:443/v1",
        "https://api.openai.com:443/v1/",
    ],
)
def test_get_chat_model_openai_canonical_base_url_normalizes_to_default(
    canonical_url: str,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=canonical_url,
        openai_chat_model="gpt-4o-mini",
    )

    model = get_chat_model(app_settings=cfg)

    assert isinstance(model, ChatOpenAI)
    assert model.openai_api_base == "https://api.openai.com/v1"


def test_get_chat_model_gemini_from_settings_default_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "ambient-google-key-should-not-win")
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_chat_model="gemini-3.5-flash",
        llm_temperature=None,
    )

    model = get_chat_model(app_settings=cfg)

    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.model.removeprefix("models/") == "gemini-3.5-flash"
    assert model.google_api_key is not None
    assert model.google_api_key.get_secret_value() == "test-gemini-key"


@pytest.mark.parametrize(
    "model_name",
    [
        "gemini-2.0-flash",
        "models/gemini-2.0-flash",
        "gemini-2.5-flash-lite",
        "gemini-3.1-pro-preview",
        "tunedModels/custom-chat",
    ],
)
@pytest.mark.parametrize("temperature", [0.0, 0.4, 1.5, 2.0])
def test_get_chat_model_gemini_sampling_capable_models_accept_temperature(
    model_name: str,
    temperature: float,
) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_chat_model=model_name,
        llm_temperature=temperature,
    )

    model = get_chat_model(app_settings=cfg)

    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.model.removeprefix("models/") == model_name.removeprefix("models/")
    assert model.temperature == temperature


@pytest.mark.parametrize("temperature", [0.0, 1.5, 2.0])
def test_get_chat_model_gemini_supports_advertised_temperature_range_with_fallback(
    temperature: float,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_chat_model="gpt-4.1-mini",
        gemini_api_key="test-gemini-key",
        gemini_chat_model="gemini-2.0-flash",
        llm_fallback_enabled=True,
    )

    gemini_model = get_chat_model(provider="gemini", temperature=temperature, app_settings=cfg)
    assert isinstance(gemini_model, ChatGoogleGenerativeAI)
    assert gemini_model.temperature == temperature

    combined = get_chat_model_with_fallback(temperature=temperature, app_settings=cfg)
    assert isinstance(combined, RunnableWithFallbacks)
    assert isinstance(combined.runnable, ChatOpenAI)
    assert combined.runnable.temperature == temperature
    assert isinstance(combined.fallbacks[0], ChatGoogleGenerativeAI)
    assert combined.fallbacks[0].temperature == temperature


@pytest.mark.parametrize(
    "fixed_gemini_model",
    [
        "gemini-3.5-flash",
        "models/gemini-3.5-flash",
        "MODELS/gemini-3.5-flash",
        "GEMINI-3.5-FLASH",
        "gemini-3.5-flash-001",
        "tunedModels/gemini-3.5-flash",
        "tunedModels/gemini-3.5-flash-001",
        "gemini-3.5-flash-lite",
        "models/gemini-3.5-flash-lite",
        "GEMINI-3.5-FLASH-LITE",
        "gemini-3.5-flash-lite-001",
        "tunedModels/gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-4-carbon",
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "gemini-2.5-flash",
        "gemini-2.5-flash-001",
        "gemini-2.5-pro",
        "gemini-2.5-pro-002",
    ],
)
@pytest.mark.parametrize("explicit_temp", [0.0, 0.4, 0.7, 1.0])
def test_get_chat_model_gemini_fixed_sampling_models_reject_explicit_temperature(
    fixed_gemini_model: str,
    explicit_temp: float,
) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_chat_model=fixed_gemini_model,
        llm_temperature=None,
    )

    # Provider default (temperature=None) succeeds.
    default_model = get_chat_model(app_settings=cfg)
    assert isinstance(default_model, ChatGoogleGenerativeAI)

    # Explicit temperature override is rejected.
    with pytest.raises(_llm().LLMConfigurationError, match="fixed sampling"):
        get_chat_model(temperature=explicit_temp, app_settings=cfg)

    # Configured LLM_TEMPERATURE is also rejected.
    cfg_with_temp = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_chat_model=fixed_gemini_model,
        llm_temperature=explicit_temp,
    )
    with pytest.raises(_llm().LLMConfigurationError, match="fixed sampling"):
        get_chat_model(app_settings=cfg_with_temp)


@pytest.mark.parametrize(
    "fixed_openai_model",
    [
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-nano",
        "gpt-5.1",
        "o1",
        "o3",
        "o3-mini",
        "o4-mini",
    ],
)
@pytest.mark.parametrize("invalid_temp", [0.0, 0.7, 2.0])
@pytest.mark.parametrize("base_url", [None, "https://api.openai.com/v1"])
def test_get_chat_model_openai_fixed_temperature_models_reject_non_unit_temperature(
    fixed_openai_model: str,
    invalid_temp: float,
    base_url: str | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=base_url,
        openai_chat_model=fixed_openai_model,
        llm_temperature=None,
    )

    with pytest.raises(_llm().LLMConfigurationError, match="does not support temperature"):
        get_chat_model(temperature=invalid_temp, app_settings=cfg)


@pytest.mark.parametrize(
    "fixed_openai_model",
    ["gpt-5", "gpt-5-mini", "o3", "o4-mini"],
)
@pytest.mark.parametrize("allowed_temp", [None, 1.0])
def test_get_chat_model_openai_fixed_temperature_models_allow_none_or_one(
    fixed_openai_model: str,
    allowed_temp: float | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_chat_model=fixed_openai_model,
        llm_temperature=allowed_temp,
    )

    model = get_chat_model(app_settings=cfg)

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == fixed_openai_model
    if allowed_temp is not None:
        assert model.temperature == allowed_temp


@pytest.mark.parametrize(
    ("model_name", "base_url"),
    [
        ("gpt-5-chat-latest", None),
        ("gpt-5-chat", None),
        ("gpt-5.1-chat-latest", None),
        ("gpt-5-chat-latest", "https://gateway.example.com/v1"),
        ("openai/gpt-5", "https://gateway.example.com/v1"),
        ("o1", "http://localhost:11434/v1"),
        ("o3", "http://localhost:11434/v1"),
        ("o4-mini", "https://gateway.example.com/v1"),
    ],
)
def test_get_chat_model_openai_gpt5_chat_and_custom_base_url_allow_explicit_temperature(
    model_name: str,
    base_url: str | None,
) -> None:
    openai_api_key = None if base_url and base_url.startswith("http://") else "test-openai-key"
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=base_url,
        openai_chat_model=model_name,
        llm_temperature=0.3,
    )

    model = get_chat_model(app_settings=cfg)

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == model_name
    assert model.temperature == 0.3


@pytest.mark.parametrize(
    "model_name",
    ["gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5.1", "GPT-5-MINI"],
)
@pytest.mark.parametrize(
    "custom_base_url",
    [
        "http://localhost:11434/v1",
        "https://gateway.example.com/v1",
    ],
)
def test_get_chat_model_openai_gpt5_custom_base_url_does_not_silently_drop_temperature(
    model_name: str,
    custom_base_url: str,
) -> None:
    openai_api_key = None if custom_base_url.startswith("http://") else "test-openai-key"
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=custom_base_url,
        openai_chat_model=model_name,
        llm_temperature=0.3,
    )

    with pytest.raises(_llm().LLMConfigurationError, match="does not support temperature"):
        get_chat_model(app_settings=cfg)

    cfg_default_temp = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=custom_base_url,
        openai_chat_model=model_name,
        llm_temperature=None,
    )
    with pytest.raises(_llm().LLMConfigurationError, match="does not support temperature"):
        get_chat_model(temperature=0.3, app_settings=cfg_default_temp)


@pytest.mark.parametrize("model_name", ["gpt-5", "gpt-5-mini"])
@pytest.mark.parametrize("allowed_temp", [None, 1.0])
def test_get_chat_model_openai_gpt5_custom_base_url_allows_none_or_one(
    model_name: str,
    allowed_temp: float | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url="https://gateway.example.com/v1",
        openai_chat_model=model_name,
        llm_temperature=allowed_temp,
    )

    model = get_chat_model(app_settings=cfg)

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == model_name
    assert model.openai_api_base == "https://gateway.example.com/v1"
    if allowed_temp is not None:
        assert model.temperature == allowed_temp


@pytest.mark.parametrize(
    "gpt6_model",
    ["gpt-6-luna", "gpt-6", "gpt-6.1", "GPT-6-LUNA"],
)
@pytest.mark.parametrize("base_url", [None, "https://api.openai.com/v1"])
def test_get_chat_model_openai_gpt6_models_allow_default_and_reject_explicit_temperature(
    gpt6_model: str,
    base_url: str | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=base_url,
        openai_chat_model=gpt6_model,
        llm_temperature=None,
    )

    default_model = get_chat_model(app_settings=cfg)
    assert isinstance(default_model, ChatOpenAI)
    assert default_model.model_name == gpt6_model

    for explicit_temp in (0.0, 0.7, 1.0, 2.0):
        with pytest.raises(_llm().LLMConfigurationError, match="reasoning"):
            get_chat_model(temperature=explicit_temp, app_settings=cfg)

        cfg_with_temp = _make_settings(
            llm_provider="openai",
            openai_api_key="test-openai-key",
            openai_base_url=base_url,
            openai_chat_model=gpt6_model,
            llm_temperature=explicit_temp,
        )
        with pytest.raises(_llm().LLMConfigurationError, match="reasoning"):
            get_chat_model(app_settings=cfg_with_temp)


@pytest.mark.parametrize(
    "custom_base_url",
    [
        "http://localhost:11434/v1",
        "https://gateway.example.com/v1",
    ],
)
def test_get_chat_model_openai_gpt6_custom_base_url_allows_explicit_temperature(
    custom_base_url: str,
) -> None:
    openai_api_key = None if custom_base_url.startswith("http://") else "test-openai-key"
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=custom_base_url,
        openai_chat_model="gpt-6-luna",
        llm_temperature=0.3,
    )

    model = get_chat_model(app_settings=cfg)

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "gpt-6-luna"
    assert model.openai_api_base == custom_base_url
    assert model.temperature == 0.3


def test_get_chat_model_provider_and_temperature_overrides() -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_chat_model="gpt-4.1-mini",
        gemini_api_key="test-gemini-key",
        gemini_chat_model="gemini-2.0-flash",
        llm_temperature=0.0,
    )

    gemini_model = get_chat_model(provider=" GeMiNi ", temperature=1.2, app_settings=cfg)
    assert isinstance(gemini_model, ChatGoogleGenerativeAI)
    assert gemini_model.temperature == 1.2

    openai_model = get_chat_model(
        provider=_llm().LLMProvider.OPENAI,
        temperature=0.8,
        app_settings=cfg,
    )
    assert isinstance(openai_model, ChatOpenAI)
    assert openai_model.temperature == 0.8


@pytest.mark.parametrize(
    ("provider", "ctor_attr", "openai_base_url", "openai_api_key"),
    [
        ("openai", "ChatOpenAI", None, "test-openai-key"),
        ("openai", "ChatOpenAI", "http://localhost:11434/v1", None),
        ("openai", "ChatOpenAI", "https://gateway.example.com/v1", "test-openai-key"),
        ("gemini", "ChatGoogleGenerativeAI", None, "test-openai-key"),
    ],
)
def test_get_chat_model_omits_temperature_when_none(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    ctor_attr: str,
    openai_base_url: str | None,
    openai_api_key: str | None,
) -> None:
    captured_kwargs: dict[str, Any] = {}
    sentinel = object()

    def _fake_ctor(**kwargs: Any) -> object:
        captured_kwargs.update(kwargs)
        return sentinel

    monkeypatch.setattr(_llm(), ctor_attr, _fake_ctor)
    cfg = _make_settings(
        llm_provider=provider,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        gemini_api_key="test-gemini-key",
        llm_temperature=None,
    )

    result = get_chat_model(app_settings=cfg)

    assert result is sentinel
    if provider == "openai":
        assert "temperature" not in captured_kwargs
        expected_base_url = openai_base_url or "https://api.openai.com/v1"
        assert captured_kwargs["base_url"] == expected_base_url
        expected_key = (
            "local-http-no-auth"
            if openai_base_url and openai_base_url.startswith("http://")
            else "test-openai-key"
        )
        assert captured_kwargs["api_key"].get_secret_value() == expected_key
    else:
        assert "temperature" in captured_kwargs
        assert captured_kwargs["temperature"] is None
        assert captured_kwargs["vertexai"] is False
        assert captured_kwargs["base_url"] == "https://generativelanguage.googleapis.com/"


@pytest.mark.parametrize(
    "model_name",
    ["gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-3.1-pro-preview"],
)
def test_get_chat_model_gemini_request_omits_temperature_when_none_and_includes_override(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
) -> None:
    default_cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_chat_model=model_name,
        llm_temperature=None,
    )
    default_model = get_chat_model(app_settings=default_cfg)
    assert isinstance(default_model, ChatGoogleGenerativeAI)
    assert default_model.temperature is None

    default_calls: list[dict[str, Any]] = []

    def _fake_generate_default(**kwargs: Any) -> GenerateContentResponse:
        default_calls.append(kwargs)
        return GenerateContentResponse(
            candidates=[Candidate(content=Content(role="model", parts=[Part(text="ok")]))]
        )

    monkeypatch.setattr(default_model.client.models, "generate_content", _fake_generate_default)
    default_model.invoke("hello")

    assert len(default_calls) == 1
    assert default_calls[0]["config"].temperature is None
    assert "temperature" not in default_calls[0]["config"].model_dump(exclude_none=True)

    override_model = get_chat_model(temperature=0.4, app_settings=default_cfg)
    assert isinstance(override_model, ChatGoogleGenerativeAI)
    assert override_model.temperature == 0.4

    override_calls: list[dict[str, Any]] = []

    def _fake_generate_override(**kwargs: Any) -> GenerateContentResponse:
        override_calls.append(kwargs)
        return GenerateContentResponse(
            candidates=[Candidate(content=Content(role="model", parts=[Part(text="ok")]))]
        )

    monkeypatch.setattr(override_model.client.models, "generate_content", _fake_generate_override)
    override_model.invoke("hello")

    assert len(override_calls) == 1
    assert override_calls[0]["config"].temperature == 0.4
    assert override_calls[0]["config"].model_dump(exclude_none=True)["temperature"] == 0.4


@pytest.mark.parametrize("model_name", ["gemini-3.5-flash", "models/gemini-3.5-flash"])
def test_get_chat_model_gemini_3_5_flash_omits_temperature_when_none_and_rejects_override(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
) -> None:
    default_cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_chat_model=model_name,
        llm_temperature=None,
    )
    default_model = get_chat_model(app_settings=default_cfg)
    assert isinstance(default_model, ChatGoogleGenerativeAI)
    assert default_model.temperature is None

    default_calls: list[dict[str, Any]] = []

    def _fake_generate_default(**kwargs: Any) -> GenerateContentResponse:
        default_calls.append(kwargs)
        return GenerateContentResponse(
            candidates=[Candidate(content=Content(role="model", parts=[Part(text="ok")]))]
        )

    monkeypatch.setattr(default_model.client.models, "generate_content", _fake_generate_default)
    default_model.invoke("hello")

    assert len(default_calls) == 1
    assert default_calls[0]["config"].temperature is None
    assert "temperature" not in default_calls[0]["config"].model_dump(exclude_none=True)

    with pytest.raises(_llm().LLMConfigurationError, match="fixed sampling"):
        get_chat_model(temperature=0.4, app_settings=default_cfg)


@pytest.mark.parametrize(
    ("provider", "expected_cls"),
    [
        ("openai", ChatOpenAI),
        ("gemini", ChatGoogleGenerativeAI),
    ],
)
def test_get_chat_model_uses_global_settings_when_app_settings_omitted(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    expected_cls: type[ChatOpenAI] | type[ChatGoogleGenerativeAI],
) -> None:
    cfg = _make_settings(
        llm_provider=provider,
        openai_api_key="global-openai-key",
        gemini_api_key="global-gemini-key",
    )
    monkeypatch.setattr(_llm(), "settings", cfg)

    model = get_chat_model()

    assert isinstance(model, expected_cls)


def test_get_chat_model_strips_whitespace_around_api_key() -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="  padded-openai-key  ",
    )

    model = get_chat_model(app_settings=cfg)

    assert isinstance(model, ChatOpenAI)
    assert model.openai_api_key is not None
    assert model.openai_api_key.get_secret_value() == "padded-openai-key"


def test_get_embeddings_model_openai() -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_embedding_model="text-embedding-3-large",
        embedding_dim=1024,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.model == "text-embedding-3-large"
    assert embeddings.dimensions == 1024
    assert embeddings.openai_api_base == "https://api.openai.com/v1"
    assert embeddings.check_embedding_ctx_length is True
    assert embeddings.openai_api_key is not None
    assert embeddings.openai_api_key.get_secret_value() == "test-openai-key"


@pytest.mark.parametrize(
    "canonical_url",
    [
        "https://api.openai.com/v1",
        "https://api.openai.com/v1/",
        "HTTPS://API.OPENAI.COM:443/v1",
        "https://api.openai.com:443/v1/",
    ],
)
def test_get_embeddings_model_openai_canonical_base_url_preserves_ctx_length_check(
    canonical_url: str,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=canonical_url,
        openai_embedding_model="text-embedding-3-small",
        embedding_dim=1536,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.openai_api_base == "https://api.openai.com/v1"
    assert embeddings.check_embedding_ctx_length is True
    assert embeddings.dimensions == 1536


@pytest.mark.parametrize(
    "custom_url",
    [
        "http://localhost:11434/v1",
        "http://host.docker.internal:8000/v1",
        "https://api.openai.com/v2",
        "https://gateway.example.com/v1",
    ],
)
def test_get_embeddings_model_openai_non_canonical_url_disables_ctx_length_check(
    custom_url: str,
) -> None:
    openai_api_key = None if custom_url.startswith("http://") else "test-openai-key"
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=custom_url,
        openai_embedding_model="text-embedding-3-small",
        embedding_dim=1536,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.openai_api_base == custom_url
    assert embeddings.check_embedding_ctx_length is False


@pytest.mark.parametrize(
    "blank_env",
    [
        {"OPENAI_BASE_URL": ""},
        {"OPENAI_BASE_URL": "   "},
        {"OPENAI_API_BASE": ""},
        {"OPENAI_API_BASE": "   "},
        {"OPENAI_BASE_URL": "", "OPENAI_API_BASE": ""},
    ],
)
def test_openai_factories_use_default_endpoint_when_blank_env_vars_present(
    monkeypatch: pytest.MonkeyPatch,
    blank_env: dict[str, str],
) -> None:
    for env_key in (
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "OPENAI_CHAT_MODEL",
        "OPENAI_EMBEDDING_MODEL",
        "OPENAI_EMBEDDING_SEND_DIMENSIONS",
        "GEMINI_CHAT_MODEL",
        "GEMINI_EMBEDDING_MODEL",
        "LLM_TEMPERATURE",
        "LLM_FALLBACK_ENABLED",
        "EMBEDDING_DIM",
    ):
        monkeypatch.delenv(env_key, raising=False)
    for key, value in blank_env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    cfg = _settings_cls()(_env_file=None)
    assert cfg.openai_base_url is None

    chat_model = get_chat_model(app_settings=cfg)
    assert isinstance(chat_model, ChatOpenAI)
    assert chat_model.openai_api_base == "https://api.openai.com/v1"
    assert str(chat_model.root_client.base_url).rstrip("/") == "https://api.openai.com/v1"

    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.openai_api_base == "https://api.openai.com/v1"
    assert str(embeddings.client._client.base_url).rstrip("/") == "https://api.openai.com/v1"
    assert embeddings.check_embedding_ctx_length is True

    fallback_openai = get_fallback_chat_model(provider="gemini", app_settings=cfg)
    assert isinstance(fallback_openai, ChatOpenAI)
    assert fallback_openai.openai_api_base == "https://api.openai.com/v1"
    assert str(fallback_openai.root_client.base_url).rstrip("/") == "https://api.openai.com/v1"


def test_openai_factories_ignore_ambient_non_blank_base_url_and_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://ambient-proxy.example.com/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "https://ambient-legacy.example.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-openai-key-should-not-win")

    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="configured-openai-key",
        openai_base_url=None,
    )

    chat_model = get_chat_model(app_settings=cfg)
    assert isinstance(chat_model, ChatOpenAI)
    assert chat_model.openai_api_base == "https://api.openai.com/v1"
    assert chat_model.openai_api_key is not None
    assert chat_model.openai_api_key.get_secret_value() == "configured-openai-key"

    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.openai_api_base == "https://api.openai.com/v1"
    assert embeddings.check_embedding_ctx_length is True
    assert embeddings.openai_api_key is not None
    assert embeddings.openai_api_key.get_secret_value() == "configured-openai-key"


@pytest.mark.parametrize("send_dimensions", [None, False])
@pytest.mark.parametrize(
    ("model_name", "embedding_dim", "openai_base_url"),
    [
        ("text-embedding-ada-002", 1536, None),
        ("TEXT-EMBEDDING-ADA-002", 1536, None),
        ("openai/text-embedding-ada-002", 1536, None),
        ("text-embedding-ada-002", 1536, "https://gateway.example.com/v1"),
        ("text-similarity-ada-001", 1024, None),
        ("text-similarity-babbage-001", 2048, None),
    ],
)
def test_get_embeddings_model_openai_fixed_width_omits_dimensions_when_matching(
    model_name: str,
    embedding_dim: int,
    openai_base_url: str | None,
    send_dimensions: bool | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=openai_base_url,
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=send_dimensions,
        embedding_dim=embedding_dim,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.dimensions is None
    assert "dimensions" not in embeddings._invocation_params
    assert embeddings.check_embedding_ctx_length is (openai_base_url is None)
    assert embeddings.openai_api_base == (openai_base_url or "https://api.openai.com/v1")


@pytest.mark.parametrize("send_dimensions", [None, False])
@pytest.mark.parametrize(
    ("model_name", "embedding_dim", "expected_fixed_dim", "openai_base_url"),
    [
        ("text-embedding-ada-002", 768, 1536, None),
        ("text-embedding-ada-002", 3072, 1536, "https://api.openai.com/v1"),
        ("openai/text-embedding-ada-002", 512, 1536, "https://api.openai.com/v1/"),
        ("text-similarity-ada-001", 1536, 1024, None),
    ],
)
def test_get_embeddings_model_openai_fixed_width_mismatched_dim_raises(
    model_name: str,
    embedding_dim: int,
    expected_fixed_dim: int,
    openai_base_url: str | None,
    send_dimensions: bool | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=openai_base_url,
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=send_dimensions,
        embedding_dim=embedding_dim,
    )

    with pytest.raises(_llm().LLMConfigurationError) as exc_info:
        get_embeddings_model(app_settings=cfg)

    message = str(exc_info.value)
    assert model_name in message
    assert str(expected_fixed_dim) in message
    assert str(embedding_dim) in message


@pytest.mark.parametrize("send_dimensions", [None, False, True])
@pytest.mark.parametrize(
    ("model_name", "embedding_dim", "custom_base_url"),
    [
        ("text-embedding-ada-002", 768, "https://gateway.example.com/v1"),
        ("openai/text-embedding-ada-002", 512, "https://gateway.example.com/v1"),
        ("text-embedding-ada-002", 768, "http://localhost:11434/v1"),
        ("text-similarity-ada-001", 768, "https://gateway.example.com/v1"),
    ],
)
def test_get_embeddings_model_openai_custom_endpoint_allows_fixed_width_model_names(
    model_name: str,
    embedding_dim: int,
    custom_base_url: str,
    send_dimensions: bool | None,
) -> None:
    openai_api_key = None if custom_base_url.startswith("http://") else "test-openai-key"
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=custom_base_url,
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=send_dimensions,
        embedding_dim=embedding_dim,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.openai_api_base == custom_base_url
    assert embeddings.check_embedding_ctx_length is False
    if send_dimensions is True:
        assert embeddings.dimensions == embedding_dim
        assert embeddings._invocation_params["dimensions"] == embedding_dim
    else:
        assert embeddings.dimensions is None
        assert "dimensions" not in embeddings._invocation_params


@pytest.mark.parametrize(
    "openai_base_url",
    [None, "https://api.openai.com/v1", "https://api.openai.com/v1/"],
)
def test_get_embeddings_model_openai_fixed_width_rejects_send_dimensions_true(
    openai_base_url: str | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=openai_base_url,
        openai_embedding_model="text-embedding-ada-002",
        openai_embedding_send_dimensions=True,
        embedding_dim=1536,
    )

    with pytest.raises(_llm().LLMConfigurationError, match="OPENAI_EMBEDDING_SEND_DIMENSIONS=true"):
        get_embeddings_model(app_settings=cfg)


@pytest.mark.parametrize(
    ("model_name", "embedding_dim"),
    [
        ("text-embedding-3-small", 512),
        ("text-embedding-3-large", 1024),
        ("openai/text-embedding-3-large", 256),
        ("text-embedding-4-small", 768),
        ("text-embedding-10-large", 1536),
    ],
)
def test_get_embeddings_model_openai_v3_and_later_forwards_dimensions(
    model_name: str,
    embedding_dim: int,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=None,
        embedding_dim=embedding_dim,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.dimensions == embedding_dim
    assert embeddings._invocation_params["dimensions"] == embedding_dim
    assert embeddings.check_embedding_ctx_length is True
    assert embeddings.openai_api_base == "https://api.openai.com/v1"


@pytest.mark.parametrize(
    ("model_name", "embedding_dim", "native_dim", "openai_base_url"),
    [
        ("text-embedding-3-small", 512, 1536, None),
        ("text-embedding-3-small", 2048, 1536, "https://api.openai.com/v1"),
        ("text-embedding-3-large", 1024, 3072, None),
        ("text-embedding-3-large", 1536, 3072, "https://api.openai.com/v1/"),
        ("openai/text-embedding-3-large", 256, 3072, None),
        ("TEXT-EMBEDDING-3-LARGE", 1024, 3072, None),
    ],
)
def test_get_embeddings_model_openai_canonical_opt_out_mismatched_native_dim_raises(
    model_name: str,
    embedding_dim: int,
    native_dim: int,
    openai_base_url: str | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=openai_base_url,
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=False,
        embedding_dim=embedding_dim,
    )

    with pytest.raises(_llm().LLMConfigurationError) as exc_info:
        get_embeddings_model(app_settings=cfg)

    message = str(exc_info.value)
    assert model_name in message
    assert f"native {native_dim}-dimensional" in message
    assert f"EMBEDDING_DIM={embedding_dim}" in message
    assert "OPENAI_EMBEDDING_SEND_DIMENSIONS" in message
    assert f"EMBEDDING_DIM={native_dim}" in message


@pytest.mark.parametrize(
    ("model_name", "native_dim", "openai_base_url"),
    [
        ("text-embedding-3-small", 1536, None),
        ("text-embedding-3-small", 1536, "https://api.openai.com/v1"),
        ("text-embedding-3-large", 3072, None),
        ("TEXT-EMBEDDING-3-LARGE", 3072, "https://api.openai.com/v1/"),
    ],
)
def test_get_embeddings_model_openai_canonical_opt_out_matching_native_dim_succeeds(
    model_name: str,
    native_dim: int,
    openai_base_url: str | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=openai_base_url,
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=False,
        embedding_dim=native_dim,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.dimensions is None
    assert "dimensions" not in embeddings._invocation_params
    assert embeddings.check_embedding_ctx_length is True
    assert embeddings.openai_api_base == "https://api.openai.com/v1"


@pytest.mark.parametrize(
    ("model_name", "embedding_dim", "custom_base_url"),
    [
        ("text-embedding-3-small", 512, "http://localhost:11434/v1"),
        ("text-embedding-3-large", 1024, "https://gateway.example.com/v1"),
        ("openai/text-embedding-3-large", 256, "https://gateway.example.com/v1"),
    ],
)
def test_get_embeddings_model_openai_custom_endpoint_opt_out_allows_non_native_dim(
    model_name: str,
    embedding_dim: int,
    custom_base_url: str,
) -> None:
    openai_api_key = None if custom_base_url.startswith("http://") else "test-openai-key"
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=custom_base_url,
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=False,
        embedding_dim=embedding_dim,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.dimensions is None
    assert "dimensions" not in embeddings._invocation_params
    assert embeddings.check_embedding_ctx_length is False
    assert embeddings.openai_api_base == custom_base_url


@pytest.mark.parametrize("send_dimensions", [None, True])
@pytest.mark.parametrize(
    "openai_base_url",
    [None, "https://api.openai.com/v1", "https://api.openai.com/v1/"],
)
@pytest.mark.parametrize(
    ("model_name", "embedding_dim", "native_dim"),
    [
        ("text-embedding-3-small", 1537, 1536),
        ("text-embedding-3-small", 2048, 1536),
        ("TEXT-EMBEDDING-3-SMALL", 3072, 1536),
        ("openai/text-embedding-3-small", 2048, 1536),
        ("text-embedding-3-large", 3073, 3072),
        ("text-embedding-3-large", 4096, 3072),
        ("openai/text-embedding-3-large", 4096, 3072),
    ],
)
def test_get_embeddings_model_openai_canonical_above_native_dim_raises(
    model_name: str,
    embedding_dim: int,
    native_dim: int,
    openai_base_url: str | None,
    send_dimensions: bool | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=openai_base_url,
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=send_dimensions,
        embedding_dim=embedding_dim,
    )

    with pytest.raises(_llm().LLMConfigurationError) as exc_info:
        get_embeddings_model(app_settings=cfg)

    message = str(exc_info.value)
    assert model_name in message
    assert str(native_dim) in message
    assert f"EMBEDDING_DIM={embedding_dim}" in message


@pytest.mark.parametrize("send_dimensions", [None, True])
@pytest.mark.parametrize(
    ("model_name", "embedding_dim"),
    [
        ("text-embedding-3-small", 512),
        ("text-embedding-3-small", 1536),
        ("text-embedding-3-large", 1536),
        ("text-embedding-3-large", 3072),
    ],
)
def test_get_embeddings_model_openai_canonical_at_or_below_native_dim_succeeds(
    model_name: str,
    embedding_dim: int,
    send_dimensions: bool | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=send_dimensions,
        embedding_dim=embedding_dim,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.dimensions == embedding_dim
    assert embeddings._invocation_params["dimensions"] == embedding_dim


@pytest.mark.parametrize("send_dimensions", [None, True])
@pytest.mark.parametrize(
    ("model_name", "embedding_dim", "custom_base_url"),
    [
        ("text-embedding-3-small", 2048, "http://localhost:11434/v1"),
        ("text-embedding-3-large", 4096, "https://gateway.example.com/v1"),
    ],
)
def test_get_embeddings_model_openai_custom_endpoint_allows_above_canonical_native_dim(
    model_name: str,
    embedding_dim: int,
    custom_base_url: str,
    send_dimensions: bool | None,
) -> None:
    openai_api_key = None if custom_base_url.startswith("http://") else "test-openai-key"
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=custom_base_url,
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=send_dimensions,
        embedding_dim=embedding_dim,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.dimensions == embedding_dim
    assert embeddings._invocation_params["dimensions"] == embedding_dim
    assert embeddings.check_embedding_ctx_length is False
    assert embeddings.openai_api_base == custom_base_url


@pytest.mark.parametrize(
    ("model_name", "embedding_dim"),
    [
        ("text-embedding-4-small", 768),
        ("text-embedding-10-large", 1536),
    ],
)
def test_get_embeddings_model_openai_future_v3_plus_opt_out_omits_dimensions(
    model_name: str,
    embedding_dim: int,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=False,
        embedding_dim=embedding_dim,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.dimensions is None
    assert "dimensions" not in embeddings._invocation_params


@pytest.mark.parametrize(
    ("model_name", "embedding_dim", "base_url"),
    [
        ("BAAI/bge-m3", 1024, "https://vllm.example.com/v1"),
        ("nomic-embed-text", 768, "http://localhost:11434/v1"),
        ("legacy-custom-embed", 768, None),
    ],
)
def test_get_embeddings_model_openai_compatible_models_dimensions_policy(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    embedding_dim: int,
    base_url: str | None,
) -> None:
    openai_api_key = None if base_url and base_url.startswith("http://") else "test-openai-key"
    # Auto (None) omits dimensions so fixed-width compatible endpoints do not fail.
    auto_cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=base_url,
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=None,
        embedding_dim=embedding_dim,
    )
    auto_embeddings = get_embeddings_model(app_settings=auto_cfg)
    assert isinstance(auto_embeddings, OpenAIEmbeddings)
    assert auto_embeddings.dimensions is None
    assert "dimensions" not in auto_embeddings._invocation_params
    assert auto_embeddings.check_embedding_ctx_length is (base_url is None)

    if base_url is not None:
        recorded_auto_payloads: list[dict[str, Any]] = []

        def _fake_auto_create(**kwargs: Any) -> dict[str, Any]:
            recorded_auto_payloads.append(kwargs)
            return {"data": [{"embedding": [0.5] * embedding_dim}]}

        monkeypatch.setattr(auto_embeddings.client, "create", _fake_auto_create)
        vector = auto_embeddings.embed_query("portable espresso maker")
        assert len(vector) == embedding_dim
        assert len(recorded_auto_payloads) == 1
        assert "dimensions" not in recorded_auto_payloads[0]

    # Explicit False also omits dimensions.
    false_cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=base_url,
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=False,
        embedding_dim=embedding_dim,
    )
    false_embeddings = get_embeddings_model(app_settings=false_cfg)
    assert isinstance(false_embeddings, OpenAIEmbeddings)
    assert false_embeddings.dimensions is None
    assert "dimensions" not in false_embeddings._invocation_params

    # Explicit True opts in to forwarding dimensions.
    true_cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=base_url,
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=True,
        embedding_dim=embedding_dim,
    )
    true_embeddings = get_embeddings_model(app_settings=true_cfg)
    assert isinstance(true_embeddings, OpenAIEmbeddings)
    assert true_embeddings.dimensions == embedding_dim
    assert true_embeddings._invocation_params["dimensions"] == embedding_dim

    if base_url is not None:
        recorded_opt_in_payloads: list[dict[str, Any]] = []

        def _fake_opt_in_create(**kwargs: Any) -> dict[str, Any]:
            recorded_opt_in_payloads.append(kwargs)
            return {"data": [{"embedding": [0.5] * embedding_dim}]}

        monkeypatch.setattr(true_embeddings.client, "create", _fake_opt_in_create)
        opt_in_vector = true_embeddings.embed_query("portable espresso maker")
        assert len(opt_in_vector) == embedding_dim
        assert len(recorded_opt_in_payloads) == 1
        assert recorded_opt_in_payloads[0]["dimensions"] == embedding_dim


@pytest.mark.parametrize("blank_key", [None, "", "   "])
def test_get_embeddings_model_openai_with_base_url(blank_key: str | None) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=blank_key,
        openai_base_url="http://localhost:11434/v1",
        openai_embedding_model="nomic-embed-text",
        embedding_dim=768,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.model == "nomic-embed-text"
    assert embeddings.dimensions is None
    assert embeddings.openai_api_base == "http://localhost:11434/v1"
    assert embeddings.check_embedding_ctx_length is False
    assert embeddings.openai_api_key is not None
    assert embeddings.openai_api_key.get_secret_value() == "local-http-no-auth"


@pytest.mark.parametrize(
    "model_name",
    [
        "gemini-embedding-2-preview",
        "gemini-embedding-2",
        "models/gemini-embedding-2-preview",
        "GEMINI-EMBEDDING-2-PREVIEW",
    ],
)
def test_get_embeddings_model_gemini_embedding_2_returns_adapter(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "ambient-google-key-should-not-win")
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model=model_name,
        embedding_dim=768,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, Embeddings)
    assert not isinstance(embeddings, GoogleGenerativeAIEmbeddings)
    wrapped = getattr(embeddings, "embeddings", None)
    assert isinstance(wrapped, GoogleGenerativeAIEmbeddings)
    assert (
        wrapped.model.removeprefix("models/").lower() == model_name.removeprefix("models/").lower()
    )
    assert wrapped.output_dimensionality == 768
    assert wrapped.google_api_key is not None
    assert wrapped.google_api_key.get_secret_value() == "test-gemini-key"


@pytest.mark.parametrize(
    "model_name",
    [
        "gemini-embedding-2-preview",
        "gemini-embedding-2",
        "models/gemini-embedding-2-preview",
        "GEMINI-EMBEDDING-2-PREVIEW",
    ],
)
@pytest.mark.parametrize("embedding_dim", [1, 2, 64, 127, 3073, 4096])
def test_get_embeddings_model_gemini_embedding_2_rejects_out_of_range_dim(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    embedding_dim: int,
) -> None:
    def _fail_if_constructed(**kwargs: Any) -> Any:
        raise AssertionError("GoogleGenerativeAIEmbeddings should not be constructed")

    monkeypatch.setattr(_llm(), "GoogleGenerativeAIEmbeddings", _fail_if_constructed)
    gemini_secret = "secret-gemini-embedding-key-do-not-leak"
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key=gemini_secret,
        gemini_embedding_model=model_name,
        embedding_dim=embedding_dim,
    )

    with pytest.raises(_llm().LLMConfigurationError) as exc_info:
        get_embeddings_model(app_settings=cfg)

    message = str(exc_info.value)
    assert model_name in message
    assert "128" in message
    assert "3072" in message
    assert f"EMBEDDING_DIM={embedding_dim}" in message
    assert gemini_secret not in message


@pytest.mark.parametrize(
    "model_name",
    [
        "gemini-embedding-2-preview",
        "gemini-embedding-2",
        "models/gemini-embedding-2-preview",
    ],
)
@pytest.mark.parametrize("embedding_dim", [128, 768, 1536, 3072])
def test_get_embeddings_model_gemini_embedding_2_accepts_dim_at_or_below_max(
    model_name: str,
    embedding_dim: int,
) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model=model_name,
        embedding_dim=embedding_dim,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, Embeddings)
    assert not isinstance(embeddings, GoogleGenerativeAIEmbeddings)
    wrapped = getattr(embeddings, "embeddings", None)
    assert isinstance(wrapped, GoogleGenerativeAIEmbeddings)
    assert wrapped.output_dimensionality == embedding_dim


def test_get_embeddings_model_gemini_embedding_2_formats_sync_and_async_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_dim = 768
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model="gemini-embedding-2-preview",
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, Embeddings)
    wrapped = getattr(embeddings, "embeddings", None)
    assert isinstance(wrapped, GoogleGenerativeAIEmbeddings)

    sync_calls: list[dict[str, Any]] = []

    def _fake_sync_embed_content(*, model: str, contents: Any, config: Any) -> SimpleNamespace:
        sync_calls.append({"model": model, "contents": contents, "config": config})
        count = len(contents) if isinstance(contents, list) else 1
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.25] * expected_dim) for _ in range(count)]
        )

    async_calls: list[dict[str, Any]] = []

    async def _fake_async_embed_content(
        *,
        model: str,
        contents: Any,
        config: Any,
    ) -> SimpleNamespace:
        async_calls.append({"model": model, "contents": contents, "config": config})
        count = len(contents) if isinstance(contents, list) else 1
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.5] * expected_dim) for _ in range(count)]
        )

    monkeypatch.setattr(wrapped.client.models, "embed_content", _fake_sync_embed_content)
    monkeypatch.setattr(wrapped.client.aio.models, "embed_content", _fake_async_embed_content)

    # Sync query and documents
    query_vector = embeddings.embed_query("wireless noise-canceling headphones")
    doc_vectors = embeddings.embed_documents(["first product doc", "second product doc"])
    empty_sync = embeddings.embed_documents([])

    assert len(query_vector) == expected_dim
    assert len(doc_vectors) == 2
    assert all(len(vector) == expected_dim for vector in doc_vectors)
    assert empty_sync == []
    assert len(sync_calls) == 2

    assert sync_calls[0]["model"] == wrapped.model
    assert sync_calls[0]["config"] is not None
    assert sync_calls[0]["config"].output_dimensionality == expected_dim
    assert sync_calls[0]["config"].task_type is None
    assert "task_type" not in sync_calls[0]["config"].model_dump(exclude_none=True)
    assert "taskType" not in sync_calls[0]["config"].model_dump(by_alias=True, exclude_none=True)
    assert (
        sync_calls[0]["contents"]
        == "task: search result | query: wireless noise-canceling headphones"
    )

    assert sync_calls[1]["model"] == wrapped.model
    assert sync_calls[1]["config"] is not None
    assert sync_calls[1]["config"].output_dimensionality == expected_dim
    assert sync_calls[1]["config"].task_type is None
    assert "task_type" not in sync_calls[1]["config"].model_dump(exclude_none=True)
    assert "taskType" not in sync_calls[1]["config"].model_dump(by_alias=True, exclude_none=True)
    assert sync_calls[1]["contents"] == [
        {"parts": [{"text": "title: none | text: first product doc"}]},
        {"parts": [{"text": "title: none | text: second product doc"}]},
    ]

    # Async query and documents
    async def _run_async_checks() -> tuple[list[float], list[list[float]], list[list[float]]]:
        q_vec = await embeddings.aembed_query("usb-c hub warranty")
        d_vecs = await embeddings.aembed_documents(["warranty policy", "shipping policy"])
        empty_vecs = await embeddings.aembed_documents([])
        return q_vec, d_vecs, empty_vecs

    async_query_vector, async_doc_vectors, empty_async = asyncio.run(_run_async_checks())

    assert len(async_query_vector) == expected_dim
    assert len(async_doc_vectors) == 2
    assert all(len(vector) == expected_dim for vector in async_doc_vectors)
    assert empty_async == []
    assert len(async_calls) == 2

    assert async_calls[0]["model"] == wrapped.model
    assert async_calls[0]["config"] is not None
    assert async_calls[0]["config"].output_dimensionality == expected_dim
    assert async_calls[0]["config"].task_type is None
    assert "task_type" not in async_calls[0]["config"].model_dump(exclude_none=True)
    assert "taskType" not in async_calls[0]["config"].model_dump(by_alias=True, exclude_none=True)
    assert async_calls[0]["contents"] == "task: search result | query: usb-c hub warranty"

    assert async_calls[1]["model"] == wrapped.model
    assert async_calls[1]["config"] is not None
    assert async_calls[1]["config"].output_dimensionality == expected_dim
    assert async_calls[1]["config"].task_type is None
    assert "task_type" not in async_calls[1]["config"].model_dump(exclude_none=True)
    assert "taskType" not in async_calls[1]["config"].model_dump(by_alias=True, exclude_none=True)
    assert async_calls[1]["contents"] == [
        {"parts": [{"text": "title: none | text: warranty policy"}]},
        {"parts": [{"text": "title: none | text: shipping policy"}]},
    ]


def test_gemini_embedding_2_batches_documents_and_coerces_floats_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_dim = 128
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model="gemini-embedding-2-preview",
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    wrapped = getattr(embeddings, "embeddings", None)
    assert isinstance(wrapped, GoogleGenerativeAIEmbeddings)

    sync_batches: list[list[dict[str, Any]]] = []

    def _fake_sync_embed(*, model: str, contents: Any, config: Any) -> SimpleNamespace:
        assert config.output_dimensionality == expected_dim
        assert config.task_type is None
        sync_batches.append(contents)
        base = len(sync_batches)
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[base, idx] + [idx + 1] * (expected_dim - 2))
                for idx in range(len(contents))
            ]
        )

    async_batches: list[list[dict[str, Any]]] = []

    async def _fake_async_embed(*, model: str, contents: Any, config: Any) -> SimpleNamespace:
        assert config.output_dimensionality == expected_dim
        assert config.task_type is None
        async_batches.append(contents)
        base = len(async_batches)
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[base, idx] + [idx + 1] * (expected_dim - 2))
                for idx in range(len(contents))
            ]
        )

    monkeypatch.setattr(wrapped.client.models, "embed_content", _fake_sync_embed)
    monkeypatch.setattr(wrapped.client.aio.models, "embed_content", _fake_async_embed)

    docs = ["doc-1", "doc-2", "doc-3", "doc-4", "doc-5"]
    sync_vectors = embeddings.embed_documents(docs, batch_size=2)
    async_vectors = asyncio.run(embeddings.aembed_documents(docs, batch_size=2))

    expected_batches = [
        [
            {"parts": [{"text": "title: none | text: doc-1"}]},
            {"parts": [{"text": "title: none | text: doc-2"}]},
        ],
        [
            {"parts": [{"text": "title: none | text: doc-3"}]},
            {"parts": [{"text": "title: none | text: doc-4"}]},
        ],
        [{"parts": [{"text": "title: none | text: doc-5"}]}],
    ]
    expected_vectors = [
        [1.0, 0.0] + [1.0] * (expected_dim - 2),
        [1.0, 1.0] + [2.0] * (expected_dim - 2),
        [2.0, 0.0] + [1.0] * (expected_dim - 2),
        [2.0, 1.0] + [2.0] * (expected_dim - 2),
        [3.0, 0.0] + [1.0] * (expected_dim - 2),
    ]

    assert sync_batches == expected_batches
    assert async_batches == expected_batches
    assert sync_vectors == expected_vectors
    assert async_vectors == expected_vectors
    assert all(isinstance(val, float) for vec in sync_vectors for val in vec)
    assert all(isinstance(val, float) for vec in async_vectors for val in vec)


@pytest.mark.parametrize("invalid_batch_size", [0, -1, -10])
def test_gemini_embedding_2_rejects_non_positive_batch_size(invalid_batch_size: int) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model="gemini-embedding-2-preview",
        embedding_dim=768,
    )
    embeddings = get_embeddings_model(app_settings=cfg)

    with pytest.raises(ValueError, match="batch_size"):
        embeddings.embed_documents(["doc-1"], batch_size=invalid_batch_size)

    with pytest.raises(ValueError, match="batch_size"):
        asyncio.run(embeddings.aembed_documents(["doc-1"], batch_size=invalid_batch_size))


@pytest.mark.parametrize(
    ("raised_error", "expected_fragment"),
    [
        (
            ClientError(400, {"error": {"status": "INVALID_ARGUMENT", "message": "bad payload"}}),
            "INVALID_ARGUMENT",
        ),
        (RuntimeError("network timeout"), "network timeout"),
    ],
)
def test_gemini_embedding_2_wraps_client_and_unexpected_errors(
    monkeypatch: pytest.MonkeyPatch,
    raised_error: Exception,
    expected_fragment: str,
) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model="gemini-embedding-2-preview",
        embedding_dim=768,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    wrapped = getattr(embeddings, "embeddings", None)
    assert isinstance(wrapped, GoogleGenerativeAIEmbeddings)

    def _failing_sync(**kwargs: Any) -> Any:
        raise raised_error

    async def _failing_async(**kwargs: Any) -> Any:
        raise raised_error

    monkeypatch.setattr(wrapped.client.models, "embed_content", _failing_sync)
    monkeypatch.setattr(wrapped.client.aio.models, "embed_content", _failing_async)

    with pytest.raises(GoogleGenerativeAIError, match=expected_fragment) as query_exc:
        embeddings.embed_query("query")
    assert query_exc.value.__cause__ is raised_error

    with pytest.raises(GoogleGenerativeAIError, match=expected_fragment) as docs_exc:
        embeddings.embed_documents(["doc"])
    assert docs_exc.value.__cause__ is raised_error

    with pytest.raises(GoogleGenerativeAIError, match=expected_fragment) as aquery_exc:
        asyncio.run(embeddings.aembed_query("query"))
    assert aquery_exc.value.__cause__ is raised_error

    with pytest.raises(GoogleGenerativeAIError, match=expected_fragment) as adocs_exc:
        asyncio.run(embeddings.aembed_documents(["doc"]))
    assert adocs_exc.value.__cause__ is raised_error


@pytest.mark.parametrize(
    ("bad_response", "expected_fragment"),
    [
        (SimpleNamespace(embeddings=None), "expected"),
        (SimpleNamespace(embeddings=[]), "expected"),
        (
            SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1] * 128)]),
            "expected 2 embeddings",
        ),
        (
            SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.1] * 128), SimpleNamespace(values=None)]
            ),
            "without values",
        ),
        (
            SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.1] * 128), SimpleNamespace(values=[])]
            ),
            "expected 128-dimensional embedding, got 0",
        ),
        (
            SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[0.1] * 128),
                    SimpleNamespace(values=[0.2] * 64),
                ]
            ),
            "expected 128-dimensional embedding, got 64",
        ),
        (
            SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[0.1] * 256),
                    SimpleNamespace(values=[0.2] * 256),
                ]
            ),
            "expected 128-dimensional embedding, got 256",
        ),
    ],
)
def test_gemini_embedding_2_rejects_malformed_document_responses(
    monkeypatch: pytest.MonkeyPatch,
    bad_response: SimpleNamespace,
    expected_fragment: str,
) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model="gemini-embedding-2-preview",
        embedding_dim=128,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    wrapped = getattr(embeddings, "embeddings", None)
    assert isinstance(wrapped, GoogleGenerativeAIEmbeddings)

    monkeypatch.setattr(wrapped.client.models, "embed_content", lambda **kwargs: bad_response)

    async def _fake_async(**kwargs: Any) -> SimpleNamespace:
        return bad_response

    monkeypatch.setattr(wrapped.client.aio.models, "embed_content", _fake_async)

    with pytest.raises(GoogleGenerativeAIError, match=expected_fragment):
        embeddings.embed_documents(["doc-1", "doc-2"])

    with pytest.raises(GoogleGenerativeAIError, match=expected_fragment):
        asyncio.run(embeddings.aembed_documents(["doc-1", "doc-2"]))


@pytest.mark.parametrize(
    ("bad_response", "expected_fragment"),
    [
        (SimpleNamespace(embeddings=[]), "expected 1 embeddings"),
        (SimpleNamespace(embeddings=[SimpleNamespace(values=None)]), "without values"),
        (
            SimpleNamespace(embeddings=[SimpleNamespace(values=[])]),
            "expected 128-dimensional embedding, got 0",
        ),
        (
            SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1] * 64)]),
            "expected 128-dimensional embedding, got 64",
        ),
        (
            SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1] * 256)]),
            "expected 128-dimensional embedding, got 256",
        ),
    ],
)
def test_gemini_embedding_2_rejects_malformed_query_responses(
    monkeypatch: pytest.MonkeyPatch,
    bad_response: SimpleNamespace,
    expected_fragment: str,
) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model="gemini-embedding-2-preview",
        embedding_dim=128,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    wrapped = getattr(embeddings, "embeddings", None)
    assert isinstance(wrapped, GoogleGenerativeAIEmbeddings)

    monkeypatch.setattr(wrapped.client.models, "embed_content", lambda **kwargs: bad_response)

    async def _fake_async(**kwargs: Any) -> SimpleNamespace:
        return bad_response

    monkeypatch.setattr(wrapped.client.aio.models, "embed_content", _fake_async)

    with pytest.raises(GoogleGenerativeAIError, match=expected_fragment):
        embeddings.embed_query("query")

    with pytest.raises(GoogleGenerativeAIError, match=expected_fragment):
        asyncio.run(embeddings.aembed_query("query"))


@pytest.mark.parametrize(
    "model_name",
    [
        "gemini-embedding-001",
        "models/gemini-embedding-001",
        "text-embedding-004",
    ],
)
def test_get_embeddings_model_gemini_non_v2_returns_google_embeddings_directly(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
) -> None:
    expected_dim = 768
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model=model_name,
        embedding_dim=expected_dim,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    assert isinstance(embeddings, GoogleGenerativeAIEmbeddings)
    assert embeddings.output_dimensionality == expected_dim
    assert embeddings.model.removeprefix("models/") == model_name.removeprefix("models/")

    recorded_calls: list[dict[str, Any]] = []

    def _fake_embed_content(*, model: str, contents: Any, config: Any) -> SimpleNamespace:
        recorded_calls.append({"model": model, "contents": contents, "config": config})
        count = len(contents) if isinstance(contents, list) else 1
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.1] * expected_dim) for _ in range(count)]
        )

    monkeypatch.setattr(embeddings.client.models, "embed_content", _fake_embed_content)

    embeddings.embed_query("wireless headphones")
    embeddings.embed_documents(["doc one"])

    assert len(recorded_calls) == 2
    assert recorded_calls[0]["contents"] == "wireless headphones"
    assert recorded_calls[0]["config"].output_dimensionality == expected_dim
    assert recorded_calls[0]["config"].task_type == "RETRIEVAL_QUERY"
    assert recorded_calls[1]["contents"] == [{"parts": [{"text": "doc one"}]}]
    assert recorded_calls[1]["config"].output_dimensionality == expected_dim
    assert recorded_calls[1]["config"].task_type == "RETRIEVAL_DOCUMENT"


def test_get_embeddings_model_provider_override_and_global_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        gemini_api_key="test-gemini-key",
    )
    monkeypatch.setattr(_llm(), "settings", cfg)

    default_embeddings = get_embeddings_model()
    override_embeddings = get_embeddings_model(provider="gemini")

    assert isinstance(default_embeddings, OpenAIEmbeddings)
    assert isinstance(override_embeddings, Embeddings)
    assert isinstance(
        getattr(override_embeddings, "embeddings", None), GoogleGenerativeAIEmbeddings
    )


def test_fallback_openai_primary_uses_gemini_secondary() -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        gemini_api_key="test-gemini-key",
        llm_fallback_enabled=True,
    )

    fallback = get_fallback_chat_model(app_settings=cfg)
    combined = get_chat_model_with_fallback(app_settings=cfg)

    assert isinstance(fallback, ChatGoogleGenerativeAI)
    assert isinstance(combined, RunnableWithFallbacks)
    assert isinstance(combined.runnable, ChatOpenAI)
    assert len(combined.fallbacks) == 1
    assert isinstance(combined.fallbacks[0], ChatGoogleGenerativeAI)


def test_fallback_gemini_primary_uses_openai_secondary() -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        openai_api_key="test-openai-key",
        gemini_api_key="test-gemini-key",
        llm_fallback_enabled=True,
    )

    fallback = get_fallback_chat_model(app_settings=cfg)
    combined = get_chat_model_with_fallback(app_settings=cfg)

    assert isinstance(fallback, ChatOpenAI)
    assert isinstance(combined, RunnableWithFallbacks)
    assert isinstance(combined.runnable, ChatGoogleGenerativeAI)
    assert len(combined.fallbacks) == 1
    assert isinstance(combined.fallbacks[0], ChatOpenAI)


@pytest.mark.parametrize("blank_key", [None, "", "   "])
def test_fallback_gemini_primary_forwards_openai_base_url_to_secondary(
    blank_key: str | None,
) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        openai_api_key=blank_key,
        openai_base_url="http://localhost:11434/v1",
        gemini_api_key="test-gemini-key",
        llm_fallback_enabled=True,
    )

    combined = get_chat_model_with_fallback(app_settings=cfg)

    assert isinstance(combined, RunnableWithFallbacks)
    assert isinstance(combined.runnable, ChatGoogleGenerativeAI)
    assert isinstance(combined.fallbacks[0], ChatOpenAI)
    assert combined.fallbacks[0].openai_api_base == "http://localhost:11434/v1"
    assert combined.fallbacks[0].openai_api_key is not None
    assert combined.fallbacks[0].openai_api_key.get_secret_value() == "local-http-no-auth"


@pytest.mark.parametrize("blank_secondary_key", [None, "", "   ", "\t\n"])
@pytest.mark.parametrize(
    ("primary", "primary_cls"),
    [
        ("openai", ChatOpenAI),
        ("gemini", ChatGoogleGenerativeAI),
    ],
)
def test_fallback_returns_none_and_primary_directly_when_secondary_key_missing(
    primary: str,
    primary_cls: type[ChatOpenAI] | type[ChatGoogleGenerativeAI],
    blank_secondary_key: str | None,
) -> None:
    if primary == "openai":
        cfg = _make_settings(
            llm_provider="openai",
            openai_api_key="test-openai-key",
            gemini_api_key=blank_secondary_key,
            llm_fallback_enabled=True,
        )
    else:
        cfg = _make_settings(
            llm_provider="gemini",
            openai_api_key=blank_secondary_key,
            gemini_api_key="test-gemini-key",
            llm_fallback_enabled=True,
        )

    assert get_fallback_chat_model(app_settings=cfg) is None
    combined = get_chat_model_with_fallback(app_settings=cfg)
    assert isinstance(combined, primary_cls)
    assert not isinstance(combined, RunnableWithFallbacks)


def test_fallback_disabled_returns_none_and_primary_directly() -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        gemini_api_key="test-gemini-key",
        llm_fallback_enabled=False,
    )

    assert get_fallback_chat_model(app_settings=cfg) is None
    combined = get_chat_model_with_fallback(app_settings=cfg)
    assert isinstance(combined, ChatOpenAI)
    assert not isinstance(combined, RunnableWithFallbacks)


def test_env_example_leaves_fallback_unconfigured_until_gemini_key_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_key in (
        "LLM_PROVIDER",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_CHAT_MODEL",
        "OPENAI_EMBEDDING_MODEL",
        "OPENAI_EMBEDDING_SEND_DIMENSIONS",
        "GEMINI_API_KEY",
        "GEMINI_CHAT_MODEL",
        "GEMINI_EMBEDDING_MODEL",
        "LLM_TEMPERATURE",
        "LLM_FALLBACK_ENABLED",
        "EMBEDDING_DIM",
    ):
        monkeypatch.delenv(env_key, raising=False)

    env_example = Path(__file__).resolve().parent.parent / ".env.example"
    cfg = _settings_cls()(_env_file=env_example)

    assert get_fallback_chat_model(app_settings=cfg) is None
    without_secondary = get_chat_model_with_fallback(app_settings=cfg)
    assert isinstance(without_secondary, ChatOpenAI)
    assert not isinstance(without_secondary, RunnableWithFallbacks)

    cfg_with_secondary = cfg.model_copy(update={"gemini_api_key": "test-gemini-key"})
    fallback = get_fallback_chat_model(app_settings=cfg_with_secondary)
    assert isinstance(fallback, ChatGoogleGenerativeAI)
    with_secondary = get_chat_model_with_fallback(app_settings=cfg_with_secondary)
    assert isinstance(with_secondary, RunnableWithFallbacks)
    assert isinstance(with_secondary.runnable, ChatOpenAI)
    assert isinstance(with_secondary.fallbacks[0], ChatGoogleGenerativeAI)


def test_fallback_propagates_temperature_override() -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_chat_model="gpt-4.1-mini",
        gemini_api_key="test-gemini-key",
        gemini_chat_model="gemini-2.0-flash",
        llm_temperature=0.0,
        llm_fallback_enabled=True,
    )

    combined = get_chat_model_with_fallback(temperature=0.9, app_settings=cfg)

    assert isinstance(combined, RunnableWithFallbacks)
    assert isinstance(combined.runnable, ChatOpenAI)
    assert combined.runnable.temperature == 0.9
    fallback_model = combined.fallbacks[0]
    assert isinstance(fallback_model, ChatGoogleGenerativeAI)
    assert fallback_model.temperature == 0.9


@pytest.mark.parametrize(
    (
        "primary",
        "openai_chat_model",
        "gemini_chat_model",
        "primary_cls",
        "secondary_provider",
        "secondary_model",
    ),
    [
        (
            "openai",
            "gpt-4.1-mini",
            "gemini-3.5-flash",
            ChatOpenAI,
            "gemini",
            "gemini-3.5-flash",
        ),
        (
            "openai",
            "gpt-4.1-mini",
            "models/gemini-3.5-flash",
            ChatOpenAI,
            "gemini",
            "models/gemini-3.5-flash",
        ),
        (
            "openai",
            "gpt-4.1-mini",
            "gemini-3.5-flash-lite",
            ChatOpenAI,
            "gemini",
            "gemini-3.5-flash-lite",
        ),
        (
            "openai",
            "gpt-4.1-mini",
            "gemini-4-neon",
            ChatOpenAI,
            "gemini",
            "gemini-4-neon",
        ),
        ("gemini", "gpt-5", "gemini-2.0-flash", ChatGoogleGenerativeAI, "openai", "gpt-5"),
        (
            "gemini",
            "gpt-6-luna",
            "gemini-2.0-flash",
            ChatGoogleGenerativeAI,
            "openai",
            "gpt-6-luna",
        ),
    ],
)
@pytest.mark.parametrize("via_settings", [False, True])
def test_fallback_skips_temperature_incompatible_secondary_with_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    primary: str,
    openai_chat_model: str,
    gemini_chat_model: str,
    primary_cls: type[ChatOpenAI] | type[ChatGoogleGenerativeAI],
    secondary_provider: str,
    secondary_model: str,
    via_settings: bool,
) -> None:
    # Earlier Alembic tests call fileConfig() with disable_existing_loggers=True.
    monkeypatch.setattr(_llm().logger, "disabled", False)
    openai_secret = "secret-openai-key-do-not-log"
    gemini_secret = "secret-gemini-key-do-not-log"
    cfg = _make_settings(
        llm_provider=primary,
        openai_api_key=openai_secret,
        openai_chat_model=openai_chat_model,
        gemini_api_key=gemini_secret,
        gemini_chat_model=gemini_chat_model,
        llm_temperature=0.5 if via_settings else None,
        llm_fallback_enabled=True,
    )
    temp_override = None if via_settings else 0.5

    with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
        fallback = get_fallback_chat_model(temperature=temp_override, app_settings=cfg)

    assert fallback is None
    assert len(caplog.records) == 1
    assert secondary_model in caplog.text
    assert secondary_provider in caplog.text
    assert openai_secret not in caplog.text
    assert gemini_secret not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
        combined = get_chat_model_with_fallback(temperature=temp_override, app_settings=cfg)

    assert isinstance(combined, primary_cls)
    assert not isinstance(combined, RunnableWithFallbacks)
    assert combined.temperature == 0.5
    assert len(caplog.records) == 1
    assert secondary_model in caplog.text
    assert openai_secret not in caplog.text
    assert gemini_secret not in caplog.text


def test_fallback_skips_secondary_gpt5_with_custom_base_url_and_non_unit_temperature(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_llm().logger, "disabled", False)
    cfg = _make_settings(
        llm_provider="gemini",
        openai_api_key="test-openai-key",
        openai_base_url="https://gateway.example.com/v1",
        openai_chat_model="gpt-5-mini",
        gemini_api_key="test-gemini-key",
        gemini_chat_model="gemini-2.0-flash",
        llm_fallback_enabled=True,
    )

    with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
        fallback = get_fallback_chat_model(temperature=0.3, app_settings=cfg)

    assert fallback is None
    assert "gpt-5-mini" in caplog.text
    assert "does not support temperature" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
        combined = get_chat_model_with_fallback(temperature=0.3, app_settings=cfg)

    assert isinstance(combined, ChatGoogleGenerativeAI)
    assert not isinstance(combined, RunnableWithFallbacks)
    assert combined.temperature == 0.3
    assert "gpt-5-mini" in caplog.text


@pytest.mark.parametrize(
    ("primary", "openai_chat_model", "gemini_chat_model", "error_pattern"),
    [
        ("gemini", "gpt-4.1-mini", "gemini-3.5-flash", "fixed sampling"),
        ("gemini", "gpt-4.1-mini", "models/gemini-3.5-flash", "fixed sampling"),
        ("gemini", "gpt-4.1-mini", "gemini-3.5-flash-lite", "fixed sampling"),
        ("gemini", "gpt-4.1-mini", "gemini-4-neon", "fixed sampling"),
        ("openai", "gpt-6-luna", "gemini-3.5-flash", "reasoning"),
    ],
)
def test_chat_model_with_fallback_still_raises_when_primary_temperature_incompatible(
    primary: str,
    openai_chat_model: str,
    gemini_chat_model: str,
    error_pattern: str,
) -> None:
    cfg = _make_settings(
        llm_provider=primary,
        openai_api_key="test-openai-key",
        openai_chat_model=openai_chat_model,
        gemini_api_key="test-gemini-key",
        gemini_chat_model=gemini_chat_model,
        llm_fallback_enabled=True,
    )

    with pytest.raises(_llm().LLMConfigurationError, match=error_pattern):
        get_chat_model_with_fallback(temperature=0.5, app_settings=cfg)


def test_fallback_skips_openai_secondary_on_invalid_openai_proxy_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_llm().logger, "disabled", False)
    proxy_secret = "super-secret-proxy-password-999"
    openai_secret = "secret-openai-key-do-not-log"
    gemini_secret = "secret-gemini-key-do-not-log"
    monkeypatch.setenv("OPENAI_PROXY", f"ftp://proxy-user:{proxy_secret}@proxy.example.com:8080")

    gemini_primary_cfg = _make_settings(
        llm_provider="gemini",
        openai_api_key=openai_secret,
        gemini_api_key=gemini_secret,
        llm_fallback_enabled=True,
    )

    with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
        fallback = get_fallback_chat_model(app_settings=gemini_primary_cfg)

    assert fallback is None
    assert len(caplog.records) == 1
    assert "gpt-6-luna" in caplog.text
    assert "openai" in caplog.text
    assert "ValidationError" in caplog.text
    assert proxy_secret not in caplog.text
    assert openai_secret not in caplog.text
    assert gemini_secret not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
        combined = get_chat_model_with_fallback(app_settings=gemini_primary_cfg)

    assert isinstance(combined, ChatGoogleGenerativeAI)
    assert not isinstance(combined, RunnableWithFallbacks)
    assert len(caplog.records) == 1
    assert proxy_secret not in caplog.text
    assert openai_secret not in caplog.text
    assert gemini_secret not in caplog.text

    # When OpenAI is the primary, invalid OPENAI_PROXY still fails rather than being swallowed.
    openai_primary_cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_secret,
        gemini_api_key=gemini_secret,
        llm_fallback_enabled=True,
    )
    with pytest.raises(ValidationError):
        get_chat_model_with_fallback(app_settings=openai_primary_cfg)


@pytest.mark.parametrize(
    ("primary", "failing_ctor_attr", "primary_cls", "secondary_provider", "secondary_model"),
    [
        ("openai", "ChatGoogleGenerativeAI", ChatOpenAI, "gemini", "gemini-3.5-flash"),
        ("gemini", "ChatOpenAI", ChatGoogleGenerativeAI, "openai", "gpt-6-luna"),
    ],
)
def test_fallback_skips_secondary_on_unexpected_client_init_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    primary: str,
    failing_ctor_attr: str,
    primary_cls: type[ChatOpenAI] | type[ChatGoogleGenerativeAI],
    secondary_provider: str,
    secondary_model: str,
) -> None:
    monkeypatch.setattr(_llm().logger, "disabled", False)
    leaked_secret = "client-init-secret-token-xyz"

    def _failing_ctor(**kwargs: Any) -> Any:
        raise RuntimeError(f"client initialization failed: {leaked_secret}")

    monkeypatch.setattr(_llm(), failing_ctor_attr, _failing_ctor)
    cfg = _make_settings(
        llm_provider=primary,
        openai_api_key="test-openai-key",
        gemini_api_key="test-gemini-key",
        llm_fallback_enabled=True,
    )

    with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
        fallback = get_fallback_chat_model(app_settings=cfg)

    assert fallback is None
    assert len(caplog.records) == 1
    assert secondary_model in caplog.text
    assert secondary_provider in caplog.text
    assert "RuntimeError" in caplog.text
    assert leaked_secret not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
        combined = get_chat_model_with_fallback(app_settings=cfg)

    assert isinstance(combined, primary_cls)
    assert not isinstance(combined, RunnableWithFallbacks)
    assert leaked_secret not in caplog.text


@pytest.mark.parametrize(
    "http_url",
    [
        "http://localhost:11434/v1",
        "http://host.docker.internal:11434/v1",
        "HTTP://127.0.0.1:8080/v1",
    ],
)
@pytest.mark.parametrize(
    "api_key",
    [
        "sk-secret-do-not-leak-98765",
        "gw-bearer-token-do-not-leak-12345",
        "ollama",
    ],
)
def test_openai_factories_refuse_any_key_over_cleartext_http_when_settings_bypassed(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    http_url: str,
    api_key: str,
) -> None:
    monkeypatch.setattr(_llm().logger, "disabled", False)
    cfg = _settings_cls().model_construct(
        llm_provider="openai",
        openai_api_key=api_key,
        openai_base_url=http_url,
        openai_chat_model="gpt-6-luna",
        openai_embedding_model="text-embedding-3-small",
        openai_embedding_send_dimensions=None,
        gemini_api_key="test-gemini-key",
        gemini_chat_model="gemini-3.5-flash",
        gemini_embedding_model="gemini-embedding-2-preview",
        llm_temperature=None,
        llm_fallback_enabled=True,
        embedding_dim=1536,
    )

    with pytest.raises(_llm().LLMConfigurationError, match="http://") as chat_exc:
        get_chat_model(app_settings=cfg)
    assert api_key not in str(chat_exc.value)

    with pytest.raises(_llm().LLMConfigurationError, match="http://") as emb_exc:
        get_embeddings_model(app_settings=cfg)
    assert api_key not in str(emb_exc.value)

    with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
        fallback = get_fallback_chat_model(provider="gemini", app_settings=cfg)
    assert fallback is None
    assert api_key not in caplog.text

    combined = get_chat_model_with_fallback(provider="gemini", app_settings=cfg)
    assert isinstance(combined, ChatGoogleGenerativeAI)
    assert not isinstance(combined, RunnableWithFallbacks)


def test_openai_factories_allow_key_over_https_and_unauthenticated_local_http() -> None:
    https_cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="sk-proj-fake-https-key",
        openai_base_url="https://gateway.example.com/v1",
    )
    https_chat = get_chat_model(app_settings=https_cfg)
    https_emb = get_embeddings_model(app_settings=https_cfg)
    assert isinstance(https_chat, ChatOpenAI)
    assert isinstance(https_emb, OpenAIEmbeddings)
    assert https_chat.openai_api_key is not None
    assert https_chat.openai_api_key.get_secret_value() == "sk-proj-fake-https-key"
    assert https_emb.openai_api_key is not None
    assert https_emb.openai_api_key.get_secret_value() == "sk-proj-fake-https-key"

    http_cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=None,
        openai_base_url="http://host.docker.internal:11434/v1",
        openai_embedding_model="nomic-embed-text",
        embedding_dim=768,
    )
    http_chat = get_chat_model(app_settings=http_cfg)
    http_emb = get_embeddings_model(app_settings=http_cfg)
    assert isinstance(http_chat, ChatOpenAI)
    assert isinstance(http_emb, OpenAIEmbeddings)
    assert http_chat.openai_api_key is not None
    assert http_chat.openai_api_key.get_secret_value() == "local-http-no-auth"
    assert http_emb.openai_api_key is not None
    assert http_emb.openai_api_key.get_secret_value() == "local-http-no-auth"


@pytest.mark.parametrize(
    "http_url",
    [
        "http://localhost:11434/v1",
        "http://127.0.0.1:8080/v1",
        "http://host.docker.internal:11434/v1",
    ],
)
@pytest.mark.parametrize("blank_key", [None, "", "   "])
def test_openai_local_http_without_key_uses_dummy_key_for_chat_embeddings_and_fallback(
    http_url: str,
    blank_key: str | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=blank_key,
        openai_base_url=http_url,
        openai_chat_model="qwen2.5:7b",
        openai_embedding_model="nomic-embed-text",
        gemini_api_key="test-gemini-key",
        llm_fallback_enabled=True,
        embedding_dim=768,
    )

    chat = get_chat_model(app_settings=cfg)
    assert isinstance(chat, ChatOpenAI)
    assert chat.openai_api_base == http_url
    assert chat.openai_api_key is not None
    assert chat.openai_api_key.get_secret_value() == "local-http-no-auth"

    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.openai_api_base == http_url
    assert embeddings.openai_api_key is not None
    assert embeddings.openai_api_key.get_secret_value() == "local-http-no-auth"

    fallback = get_fallback_chat_model(provider="gemini", app_settings=cfg)
    assert isinstance(fallback, ChatOpenAI)
    assert fallback.openai_api_base == http_url
    assert fallback.openai_api_key is not None
    assert fallback.openai_api_key.get_secret_value() == "local-http-no-auth"

    combined = get_chat_model_with_fallback(provider="gemini", app_settings=cfg)
    assert isinstance(combined, RunnableWithFallbacks)
    assert isinstance(combined.runnable, ChatGoogleGenerativeAI)
    assert isinstance(combined.fallbacks[0], ChatOpenAI)
    assert combined.fallbacks[0].openai_api_base == http_url


def test_openai_https_custom_base_url_without_key_requires_api_key_and_skips_fallback() -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=None,
        openai_base_url="https://gateway.example.com/v1",
        gemini_api_key="test-gemini-key",
        llm_fallback_enabled=True,
    )

    with pytest.raises(_llm().LLMConfigurationError, match="OPENAI_API_KEY"):
        get_chat_model(app_settings=cfg)

    with pytest.raises(_llm().LLMConfigurationError, match="OPENAI_API_KEY"):
        get_embeddings_model(app_settings=cfg)

    assert get_fallback_chat_model(provider="gemini", app_settings=cfg) is None
    combined = get_chat_model_with_fallback(provider="gemini", app_settings=cfg)
    assert isinstance(combined, ChatGoogleGenerativeAI)
    assert not isinstance(combined, RunnableWithFallbacks)


@pytest.mark.parametrize(
    ("url_with_credentials", "openai_api_key", "secret_marker"),
    [
        (
            "https://gw-user:gw-secret-pass@gateway.example.com/v1",
            "test-openai-key",
            "gw-secret-pass",
        ),
        (
            "https://gw-user:gw-openai-pass@api.openai.com/v1",
            "test-openai-key",
            "gw-openai-pass",
        ),
        (
            "http://local-user:local-secret-pass@localhost:11434/v1",
            None,
            "local-secret-pass",
        ),
        (
            "http://local-user:local-secret-pass@localhost:11434/v1",
            "test-openai-key",
            "local-secret-pass",
        ),
    ],
)
def test_openai_factories_reject_embedded_url_credentials_when_settings_bypassed(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    url_with_credentials: str,
    openai_api_key: str | None,
    secret_marker: str,
) -> None:
    monkeypatch.setattr(_llm().logger, "disabled", False)
    cfg = _settings_cls().model_construct(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=url_with_credentials,
        openai_chat_model="gpt-6-luna",
        openai_embedding_model="text-embedding-3-small",
        openai_embedding_send_dimensions=None,
        gemini_api_key="test-gemini-key",
        gemini_chat_model="gemini-3.5-flash",
        gemini_embedding_model="gemini-embedding-2-preview",
        llm_temperature=None,
        llm_fallback_enabled=True,
        embedding_dim=1536,
    )

    with pytest.raises(_llm().LLMConfigurationError, match="embedded credentials") as chat_exc:
        get_chat_model(app_settings=cfg)
    assert secret_marker not in str(chat_exc.value)

    with pytest.raises(_llm().LLMConfigurationError, match="embedded credentials") as emb_exc:
        get_embeddings_model(app_settings=cfg)
    assert secret_marker not in str(emb_exc.value)

    with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
        fallback = get_fallback_chat_model(provider="gemini", app_settings=cfg)
    assert fallback is None
    assert secret_marker not in caplog.text

    combined = get_chat_model_with_fallback(provider="gemini", app_settings=cfg)
    assert isinstance(combined, ChatGoogleGenerativeAI)
    assert not isinstance(combined, RunnableWithFallbacks)


@pytest.mark.parametrize(
    ("llm_fallback_enabled", "gemini_api_key"),
    [
        (False, "test-gemini-key"),
        (True, None),
    ],
)
def test_fallback_validates_provider_and_temperature_even_when_skipped(
    llm_fallback_enabled: bool,
    gemini_api_key: str | None,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        gemini_api_key=gemini_api_key,
        llm_fallback_enabled=llm_fallback_enabled,
    )

    with pytest.raises(_llm().LLMConfigurationError, match="Unsupported LLM provider"):
        get_fallback_chat_model(provider="anthropic", app_settings=cfg)

    with pytest.raises(_llm().LLMConfigurationError, match="temperature"):
        get_fallback_chat_model(temperature=-0.1, app_settings=cfg)

    with pytest.raises(_llm().LLMConfigurationError, match="temperature"):
        get_fallback_chat_model(temperature=float("nan"), app_settings=cfg)


def test_chat_model_with_fallback_executes_fallback_at_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _failing_primary(_input: Any) -> AIMessage:
        raise RuntimeError("primary provider outage")

    def _working_fallback(_input: Any) -> AIMessage:
        return AIMessage(content="fallback response")

    primary_runnable: RunnableLambda[Any, AIMessage] = RunnableLambda(_failing_primary)
    fallback_runnable: RunnableLambda[Any, AIMessage] = RunnableLambda(_working_fallback)

    monkeypatch.setattr(_llm(), "get_chat_model", lambda **kwargs: primary_runnable)
    monkeypatch.setattr(_llm(), "get_fallback_chat_model", lambda **kwargs: fallback_runnable)

    combined = get_chat_model_with_fallback(app_settings=_make_settings())
    result = combined.invoke("hello")

    assert isinstance(result, AIMessage)
    assert result.content == "fallback response"


@pytest.mark.parametrize("invalid_provider", ["anthropic", "", "   "])
@pytest.mark.parametrize(
    "factory",
    [
        get_chat_model,
        get_fallback_chat_model,
        get_chat_model_with_fallback,
        get_embeddings_model,
    ],
)
def test_unsupported_provider_raises_configuration_error(
    factory: Callable[..., Any],
    invalid_provider: str,
) -> None:
    cfg = _make_settings(
        openai_api_key="test-openai-key",
        gemini_api_key="test-gemini-key",
    )

    with pytest.raises(_llm().LLMConfigurationError, match="Unsupported LLM provider"):
        factory(provider=invalid_provider, app_settings=cfg)


@pytest.mark.parametrize("blank_key", [None, "", "   ", "\t\n"])
@pytest.mark.parametrize(
    ("provider", "expected_env_var"),
    [
        ("openai", "OPENAI_API_KEY"),
        ("gemini", "GEMINI_API_KEY"),
    ],
)
@pytest.mark.parametrize(
    "factory",
    [
        get_chat_model,
        get_chat_model_with_fallback,
        get_embeddings_model,
    ],
)
def test_missing_or_blank_api_key_raises_without_leaking_secrets(
    factory: Callable[..., Any],
    provider: str,
    expected_env_var: str,
    blank_key: str | None,
) -> None:
    other_secret = "super-secret-other-provider-key-12345"
    if provider == "openai":
        cfg = _make_settings(
            llm_provider="openai",
            openai_api_key=blank_key,
            gemini_api_key=other_secret,
        )
    else:
        cfg = _make_settings(
            llm_provider="gemini",
            openai_api_key=other_secret,
            gemini_api_key=blank_key,
        )

    with pytest.raises(_llm().LLMConfigurationError) as exc_info:
        factory(app_settings=cfg)

    message = str(exc_info.value)
    assert expected_env_var in message
    assert other_secret not in message


@pytest.mark.parametrize(
    "invalid_temperature",
    [-0.1, -1.0, 2.01, 2.5, float("nan"), float("inf"), float("-inf")],
)
@pytest.mark.parametrize(
    "factory",
    [
        get_chat_model,
        get_fallback_chat_model,
        get_chat_model_with_fallback,
    ],
)
def test_out_of_range_temperature_override_raises(
    factory: Callable[..., Any],
    invalid_temperature: float,
) -> None:
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        gemini_api_key="test-gemini-key",
        llm_fallback_enabled=True,
    )

    with pytest.raises(_llm().LLMConfigurationError, match="temperature"):
        factory(temperature=invalid_temperature, app_settings=cfg)


@pytest.mark.parametrize(
    ("model_name", "base_url", "openai_api_key"),
    [
        ("nomic-embed-text", "http://localhost:11434/v1", None),
        ("text-embedding-3-small", None, "test-openai-key"),
    ],
)
def test_openai_embeddings_validates_vector_dimensions_and_count_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    base_url: str | None,
    openai_api_key: str | None,
) -> None:
    expected_dim = 1536
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=base_url,
        openai_embedding_model=model_name,
        openai_embedding_send_dimensions=None,
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)
    assert "expected_dim" not in embeddings._invocation_params

    returned_vectors: list[list[float]] = []
    recorded_kwargs: list[dict[str, Any]] = []

    def _fake_sync_create(**kwargs: Any) -> dict[str, Any]:
        recorded_kwargs.append(kwargs)
        return {"data": [{"embedding": vec} for vec in returned_vectors]}

    async def _fake_async_create(**kwargs: Any) -> dict[str, Any]:
        recorded_kwargs.append(kwargs)
        return {"data": [{"embedding": vec} for vec in returned_vectors]}

    monkeypatch.setattr(embeddings.client, "create", _fake_sync_create)
    monkeypatch.setattr(embeddings.async_client, "create", _fake_async_create)
    if base_url is None:
        import tiktoken

        fake_encoding = SimpleNamespace(
            encode=lambda text, **kwargs: [1, 2, 3],
            encode_ordinary=lambda text: [1, 2, 3],
        )
        monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _name: fake_encoding)
        monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: fake_encoding)

    # Matching dimensions succeed for sync and async query/documents.
    returned_vectors = [[0.25] * expected_dim]
    assert len(embeddings.embed_query("espresso machine")) == expected_dim
    assert len(asyncio.run(embeddings.aembed_query("espresso machine"))) == expected_dim

    returned_vectors = [[0.1] * expected_dim, [0.2] * expected_dim]
    sync_docs = embeddings.embed_documents(["doc-1", "doc-2"])
    async_docs = asyncio.run(embeddings.aembed_documents(["doc-1", "doc-2"]))
    assert len(sync_docs) == 2
    assert len(async_docs) == 2
    assert all("expected_dim" not in call for call in recorded_kwargs)

    # Empty document list succeeds without error.
    assert embeddings.embed_documents([]) == []
    assert asyncio.run(embeddings.aembed_documents([])) == []

    # Wrong vector widths (e.g., 768-dim local model vs EMBEDDING_DIM=1536, empty, oversized) fail.
    for bad_width in (0, 768, 3072):
        returned_vectors = [[0.5] * bad_width]
        with pytest.raises(_llm().LLMConfigurationError) as q_exc:
            embeddings.embed_query("query")
        assert model_name in str(q_exc.value)
        assert f"{bad_width}-dimensional" in str(q_exc.value)
        assert f"EMBEDDING_DIM={expected_dim}" in str(q_exc.value)

        with pytest.raises(_llm().LLMConfigurationError) as aq_exc:
            asyncio.run(embeddings.aembed_query("query"))
        assert f"{bad_width}-dimensional" in str(aq_exc.value)
        assert f"EMBEDDING_DIM={expected_dim}" in str(aq_exc.value)

        returned_vectors = [[0.5] * expected_dim, [0.5] * bad_width]
        with pytest.raises(_llm().LLMConfigurationError) as d_exc:
            embeddings.embed_documents(["doc-1", "doc-2"])
        assert f"{bad_width}-dimensional" in str(d_exc.value)

        with pytest.raises(_llm().LLMConfigurationError) as ad_exc:
            asyncio.run(embeddings.aembed_documents(["doc-1", "doc-2"]))
        assert f"{bad_width}-dimensional" in str(ad_exc.value)

    # Wrong vector count fails for sync and async documents on both canonical and custom paths.
    for wrong_count_vectors in ([[0.5] * expected_dim], [[0.5] * expected_dim] * 3):
        returned_vectors = wrong_count_vectors
        with pytest.raises(_llm().LLMConfigurationError, match="expected 2"):
            embeddings.embed_documents(["doc-1", "doc-2"])
        with pytest.raises(_llm().LLMConfigurationError, match="expected 2"):
            asyncio.run(embeddings.aembed_documents(["doc-1", "doc-2"]))


def test_gemini_non_v2_embeddings_validates_vector_dimensions_and_count_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_dim = 768
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model="gemini-embedding-001",
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, GoogleGenerativeAIEmbeddings)

    returned_vectors: list[list[float]] = []

    def _fake_sync_embed(*, model: str, contents: Any, config: Any) -> SimpleNamespace:
        return SimpleNamespace(embeddings=[SimpleNamespace(values=vec) for vec in returned_vectors])

    async def _fake_async_embed(*, model: str, contents: Any, config: Any) -> SimpleNamespace:
        return SimpleNamespace(embeddings=[SimpleNamespace(values=vec) for vec in returned_vectors])

    monkeypatch.setattr(embeddings.client.models, "embed_content", _fake_sync_embed)
    monkeypatch.setattr(embeddings.client.aio.models, "embed_content", _fake_async_embed)

    # Matching dimensions pass sync and async.
    returned_vectors = [[0.25] * expected_dim]
    assert len(embeddings.embed_query("query")) == expected_dim
    assert len(asyncio.run(embeddings.aembed_query("query"))) == expected_dim

    returned_vectors = [[0.1] * expected_dim, [0.2] * expected_dim]
    assert len(embeddings.embed_documents(["doc-1", "doc-2"])) == 2
    assert len(asyncio.run(embeddings.aembed_documents(["doc-1", "doc-2"]))) == 2

    # Wrong vector widths (empty, short, oversized) fail sync and async.
    for bad_width in (0, 512, 1536):
        returned_vectors = [[0.1] * bad_width]
        with pytest.raises(
            GoogleGenerativeAIError,
            match=f"expected {expected_dim}-dimensional embedding, got {bad_width}",
        ):
            embeddings.embed_query("query")
        with pytest.raises(
            GoogleGenerativeAIError,
            match=f"expected {expected_dim}-dimensional embedding, got {bad_width}",
        ):
            asyncio.run(embeddings.aembed_query("query"))

        returned_vectors = [[0.1] * expected_dim, [0.1] * bad_width]
        with pytest.raises(
            GoogleGenerativeAIError,
            match=f"expected {expected_dim}-dimensional embedding, got {bad_width}",
        ):
            embeddings.embed_documents(["doc-1", "doc-2"])
        with pytest.raises(
            GoogleGenerativeAIError,
            match=f"expected {expected_dim}-dimensional embedding, got {bad_width}",
        ):
            asyncio.run(embeddings.aembed_documents(["doc-1", "doc-2"]))

    # Wrong vector count fails sync and async.
    returned_vectors = [[0.1] * expected_dim]
    with pytest.raises(GoogleGenerativeAIError, match="expected 2 embeddings, got 1"):
        embeddings.embed_documents(["doc-1", "doc-2"])
    with pytest.raises(GoogleGenerativeAIError, match="expected 2 embeddings, got 1"):
        asyncio.run(embeddings.aembed_documents(["doc-1", "doc-2"]))

    # Explicit per-call output_dimensionality override is respected for validation.
    returned_vectors = [[0.1] * 256]
    assert len(embeddings.embed_query("query", output_dimensionality=256)) == 256
    assert len(asyncio.run(embeddings.aembed_query("query", output_dimensionality=256))) == 256

    returned_vectors = [[0.1] * expected_dim]
    with pytest.raises(
        GoogleGenerativeAIError,
        match=f"expected 256-dimensional embedding, got {expected_dim}",
    ):
        embeddings.embed_query("query", output_dimensionality=256)
    with pytest.raises(
        GoogleGenerativeAIError,
        match=f"expected 256-dimensional embedding, got {expected_dim}",
    ):
        asyncio.run(embeddings.aembed_documents(["doc-1"], output_dimensionality=256))


@pytest.mark.parametrize(
    "ambient_env",
    [
        {
            "GOOGLE_GENAI_USE_VERTEXAI": "true",
            "GOOGLE_CLOUD_LOCATION": "us-central1",
        },
        {
            "GOOGLE_GENAI_USE_VERTEXAI": "true",
            "GOOGLE_API_KEY": "ambient-google-key-should-not-win",
        },
        {
            "GOOGLE_GENAI_USE_VERTEXAI": "true",
            "GEMINI_API_KEY": "ambient-gemini-key-should-not-win",
        },
        {
            "GOOGLE_GENAI_USE_VERTEXAI": "true",
            "GOOGLE_API_KEY": "ambient-google-key-should-not-win",
            "GEMINI_API_KEY": "ambient-gemini-key-should-not-win",
        },
        {
            "GOOGLE_GENAI_USE_VERTEXAI": "true",
            "GOOGLE_CLOUD_PROJECT": "ambient-gcp-project",
            "GOOGLE_CLOUD_LOCATION": "us-central1",
        },
        {
            "GOOGLE_GENAI_USE_VERTEXAI": "true",
            "GOOGLE_API_KEY": "ambient-google-key-should-not-win",
            "GOOGLE_CLOUD_PROJECT": "ambient-gcp-project",
            "GOOGLE_CLOUD_LOCATION": "us-central1",
        },
        {
            "GOOGLE_GENAI_USE_ENTERPRISE": "true",
            "GOOGLE_CLOUD_LOCATION": "us-central1",
        },
        {
            "GOOGLE_CLOUD_LOCATION": "us-central1",
        },
    ],
)
def test_gemini_uses_developer_api_with_configured_key_over_ambient_vertex_env(
    monkeypatch: pytest.MonkeyPatch,
    ambient_env: dict[str, str],
) -> None:
    adc_calls = 0

    def _fail_adc(*args: Any, **kwargs: Any) -> Any:
        nonlocal adc_calls
        adc_calls += 1
        raise DefaultCredentialsError("ADC unavailable in offline test")

    monkeypatch.setattr(google.auth, "default", _fail_adc)
    for env_key, env_value in ambient_env.items():
        monkeypatch.setenv(env_key, env_value)

    configured_key = "configured-gemini-developer-key"
    cfg_v2 = _make_settings(
        llm_provider="gemini",
        openai_api_key="test-openai-key",
        gemini_api_key=f"  {configured_key}  ",
        gemini_chat_model="gemini-3.5-flash",
        gemini_embedding_model="gemini-embedding-2-preview",
        embedding_dim=768,
    )
    cfg_v1 = cfg_v2.model_copy(update={"gemini_embedding_model": "gemini-embedding-001"})

    chat_model = get_chat_model(app_settings=cfg_v2)
    fallback_chat = get_fallback_chat_model(provider="openai", app_settings=cfg_v2)
    combined = get_chat_model_with_fallback(provider="openai", app_settings=cfg_v2)
    emb_v2 = get_embeddings_model(app_settings=cfg_v2)
    emb_v1 = get_embeddings_model(app_settings=cfg_v1)

    assert adc_calls == 0
    assert isinstance(chat_model, ChatGoogleGenerativeAI)
    assert isinstance(fallback_chat, ChatGoogleGenerativeAI)
    assert isinstance(combined, RunnableWithFallbacks)
    assert isinstance(combined.fallbacks[0], ChatGoogleGenerativeAI)
    emb_v2_inner = getattr(emb_v2, "embeddings", None)
    assert isinstance(emb_v2_inner, GoogleGenerativeAIEmbeddings)
    assert isinstance(emb_v1, GoogleGenerativeAIEmbeddings)

    for gemini_obj in (chat_model, fallback_chat, combined.fallbacks[0], emb_v2_inner, emb_v1):
        api_client = gemini_obj.client._api_client
        assert not api_client.vertexai
        assert api_client._http_options.base_url == "https://generativelanguage.googleapis.com/"
        assert api_client.api_key == configured_key
        assert api_client._credentials is None
        req = api_client._build_request(
            "post",
            "models/gemini-3.5-flash:generateContent",
            {"contents": []},
        )
        assert req.url.startswith("https://generativelanguage.googleapis.com/")
        assert "aiplatform" not in req.url
        assert "ambient-gcp-project" not in req.url
        assert "us-central1" not in req.url
        req_headers = {k.lower(): v for k, v in req.headers.items()}
        assert req_headers.get("x-goog-api-key") == configured_key
        assert "authorization" not in req_headers
        headers = api_client._http_options.headers
        assert isinstance(headers, dict)
        lower_headers = {k.lower(): v for k, v in headers.items()}
        assert lower_headers.get("x-goog-api-key") == configured_key
        assert "authorization" not in lower_headers
        cleanup = getattr(gemini_obj, "_client_cleanup", None)
        if cleanup is not None and hasattr(cleanup, "_client"):
            assert cleanup._client is gemini_obj.client


@pytest.mark.parametrize(
    "invalid_model_name",
    [
        "publishers/google/models/gemini-4-neon",
        "publishers/google/models/gemini-3.5-flash",
        "publishers/google/models/gemini-2.5-flash",
        "publishers/google/models/gemini-2.5-pro",
        "publishers/google/models/gemini-embedding-2",
        "publishers/google/models/gemini-embedding-2-preview",
        "publishers/google/models/gemini-embedding-001",
        "projects/demo-proj/locations/us-central1/publishers/google/models/gemini-4-neon",
        "projects/demo-proj/locations/us-central1/publishers/google/models/gemini-embedding-2",
        "PUBLISHERS/GOOGLE/MODELS/GEMINI-4-NEON",
        "PUBLISHERS/GOOGLE/MODELS/GEMINI-EMBEDDING-2",
        "models/",
        "/gemini-3.5-flash",
        "models/a/b",
        "tunedModels/",
        "tunedModels/a/b",
        "unknown/gemini-3.5-flash",
        "models/gemini-3.5-flash?key=secret-query",
        "models/gemini-3.5-flash#fragment",
        "models/gemini-3.5-flash&x=1",
        "models/../gemini-3.5-flash",
        "gemini 3.5 flash",
    ],
)
def test_gemini_rejects_vertex_and_malformed_model_paths_before_client_construction(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    invalid_model_name: str,
) -> None:
    monkeypatch.setattr(_llm().logger, "disabled", False)

    def _fail_chat_ctor(**kwargs: Any) -> Any:
        raise AssertionError("ChatGoogleGenerativeAI should not be constructed for invalid path")

    def _fail_emb_ctor(**kwargs: Any) -> Any:
        raise AssertionError(
            "GoogleGenerativeAIEmbeddings should not be constructed for invalid path"
        )

    monkeypatch.setattr(_llm(), "ChatGoogleGenerativeAI", _fail_chat_ctor)
    monkeypatch.setattr(_llm(), "GoogleGenerativeAIEmbeddings", _fail_emb_ctor)
    monkeypatch.setattr(_llm(), "_DimensionValidatingGoogleGenerativeAIEmbeddings", _fail_emb_ctor)

    gemini_secret = "secret-gemini-vertex-reject-key"
    cfg = _make_settings(
        llm_provider="gemini",
        openai_api_key="test-openai-key",
        openai_chat_model="gpt-4.1-mini",
        gemini_api_key=gemini_secret,
        gemini_chat_model=invalid_model_name,
        gemini_embedding_model=invalid_model_name,
        llm_temperature=None,
        llm_fallback_enabled=True,
    )

    with pytest.raises(_llm().LLMConfigurationError) as chat_exc:
        get_chat_model(app_settings=cfg)
    assert gemini_secret not in str(chat_exc.value)

    with pytest.raises(_llm().LLMConfigurationError) as emb_exc:
        get_embeddings_model(app_settings=cfg)
    assert gemini_secret not in str(emb_exc.value)

    # As optional secondary fallback, invalid Gemini model path is skipped with a warning.
    with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
        fallback = get_fallback_chat_model(provider="openai", app_settings=cfg)
    assert fallback is None
    assert invalid_model_name in caplog.text
    assert gemini_secret not in caplog.text

    combined = get_chat_model_with_fallback(provider="openai", app_settings=cfg)
    assert isinstance(combined, ChatOpenAI)
    assert not isinstance(combined, RunnableWithFallbacks)


def test_gemini_rejects_blank_model_name_when_settings_bypassed() -> None:
    cfg = _settings_cls().model_construct(
        llm_provider="gemini",
        openai_api_key=None,
        openai_base_url=None,
        openai_chat_model="gpt-6-luna",
        openai_embedding_model="text-embedding-3-small",
        openai_embedding_send_dimensions=None,
        gemini_api_key="test-gemini-key",
        gemini_chat_model="   ",
        gemini_embedding_model="   ",
        llm_temperature=None,
        llm_fallback_enabled=True,
        embedding_dim=768,
    )

    with pytest.raises(_llm().LLMConfigurationError, match="must not be empty"):
        get_chat_model(app_settings=cfg)

    with pytest.raises(_llm().LLMConfigurationError, match="must not be empty"):
        get_embeddings_model(app_settings=cfg)


@pytest.mark.parametrize(
    ("raw_model", "expected_model"),
    [
        ("models/gemini-2.0-flash", "models/gemini-2.0-flash"),
        ("MODELS/gemini-2.0-flash", "models/gemini-2.0-flash"),
        ("tunedModels/custom-chat-001", "tunedModels/custom-chat-001"),
        ("TUNEDMODELS/custom-chat-001", "tunedModels/custom-chat-001"),
    ],
)
def test_gemini_developer_api_valid_chat_prefixes_normalize_and_accept_temperature(
    raw_model: str,
    expected_model: str,
) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_chat_model=raw_model,
        llm_temperature=0.4,
    )

    model = get_chat_model(app_settings=cfg)

    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.model == expected_model
    assert model.temperature == 0.4
    assert model.base_url == "https://generativelanguage.googleapis.com/"


@pytest.mark.parametrize(
    ("raw_model", "expected_model"),
    [
        ("models/gemini-3.5-flash", "models/gemini-3.5-flash"),
        ("MODELS/gemini-3.5-flash", "models/gemini-3.5-flash"),
    ],
)
def test_gemini_developer_api_valid_chat_prefixes_normalize_fixed_sampling_alias_without_temp(
    raw_model: str,
    expected_model: str,
) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_chat_model=raw_model,
        llm_temperature=None,
    )

    model = get_chat_model(app_settings=cfg)

    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.model == expected_model
    assert model.temperature is None
    assert model.base_url == "https://generativelanguage.googleapis.com/"

    with pytest.raises(_llm().LLMConfigurationError, match="fixed sampling"):
        get_chat_model(temperature=0.4, app_settings=cfg)


@pytest.mark.parametrize(
    ("raw_model", "expected_model", "expect_v2_adapter"),
    [
        ("models/gemini-embedding-2-preview", "models/gemini-embedding-2-preview", True),
        ("MODELS/gemini-embedding-2", "models/gemini-embedding-2", True),
        ("tunedModels/gemini-embedding-2-custom", "tunedModels/gemini-embedding-2-custom", True),
        ("models/gemini-embedding-001", "models/gemini-embedding-001", False),
        ("MODELS/gemini-embedding-001", "models/gemini-embedding-001", False),
        ("tunedModels/custom-embed-001", "tunedModels/custom-embed-001", False),
        ("TUNEDMODELS/custom-embed-001", "tunedModels/custom-embed-001", False),
    ],
)
def test_gemini_developer_api_valid_embedding_prefixes_normalize_and_select_wrapper(
    raw_model: str,
    expected_model: str,
    expect_v2_adapter: bool,
) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model=raw_model,
        embedding_dim=768,
    )

    embeddings = get_embeddings_model(app_settings=cfg)

    if expect_v2_adapter:
        assert isinstance(embeddings, Embeddings)
        assert not isinstance(embeddings, GoogleGenerativeAIEmbeddings)
        wrapped = getattr(embeddings, "embeddings", None)
        assert isinstance(wrapped, GoogleGenerativeAIEmbeddings)
        assert wrapped.model == expected_model
        assert wrapped.base_url == "https://generativelanguage.googleapis.com/"
        assert wrapped.output_dimensionality == 768
    else:
        assert isinstance(embeddings, GoogleGenerativeAIEmbeddings)
        assert embeddings.model == expected_model
        assert embeddings.base_url == "https://generativelanguage.googleapis.com/"
        assert embeddings.output_dimensionality == 768


@pytest.mark.parametrize(
    ("model_name", "base_url", "openai_api_key"),
    [
        ("nomic-embed-text", "http://localhost:11434/v1", None),
        ("text-embedding-3-small", None, "test-openai-key"),
    ],
)
def test_openai_embeddings_per_batch_validation_rejects_short_first_and_oversized_second_batch(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    base_url: str | None,
    openai_api_key: str | None,
) -> None:
    expected_dim = 1536
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=base_url,
        openai_embedding_model=model_name,
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)

    if base_url is None:
        import tiktoken

        fake_encoding = SimpleNamespace(
            encode=lambda text, **kwargs: [1, 2, 3],
            encode_ordinary=lambda text: [1, 2, 3],
        )
        monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _name: fake_encoding)
        monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: fake_encoding)

    # 3 docs with chunk_size=2 -> batch 1 has 2 items (returns 1 vector = short),
    # batch 2 has 1 item (would return 2 vectors = oversized, summing to 3 vectors total).
    sync_calls = 0

    def _fake_sync_create(**kwargs: Any) -> dict[str, Any]:
        nonlocal sync_calls
        sync_calls += 1
        if sync_calls == 1:
            return {"data": [{"embedding": [0.1] * expected_dim}]}
        return {"data": [{"embedding": [0.2] * expected_dim}, {"embedding": [0.3] * expected_dim}]}

    async_calls = 0

    async def _fake_async_create(**kwargs: Any) -> dict[str, Any]:
        nonlocal async_calls
        async_calls += 1
        if async_calls == 1:
            return {"data": [{"embedding": [0.1] * expected_dim}]}
        return {"data": [{"embedding": [0.2] * expected_dim}, {"embedding": [0.3] * expected_dim}]}

    original_sync_client = embeddings.client
    original_async_client = embeddings.async_client
    monkeypatch.setattr(original_sync_client, "create", _fake_sync_create)
    monkeypatch.setattr(original_async_client, "create", _fake_async_create)

    with pytest.raises(_llm().LLMConfigurationError, match="returned 1 vectors, expected 2"):
        embeddings.embed_documents(["doc-1", "doc-2", "doc-3"], chunk_size=2)
    assert sync_calls == 1
    assert embeddings.client is original_sync_client

    with pytest.raises(_llm().LLMConfigurationError, match="returned 1 vectors, expected 2"):
        asyncio.run(embeddings.aembed_documents(["doc-1", "doc-2", "doc-3"], chunk_size=2))
    assert async_calls == 1
    assert embeddings.async_client is original_async_client


@pytest.mark.parametrize(
    ("model_name", "base_url", "openai_api_key"),
    [
        ("nomic-embed-text", "http://localhost:11434/v1", None),
        ("text-embedding-3-small", None, "test-openai-key"),
    ],
)
def test_openai_embeddings_per_batch_validation_rejects_bad_second_batch_and_malformed_payloads(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    base_url: str | None,
    openai_api_key: str | None,
) -> None:
    expected_dim = 1536
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=base_url,
        openai_embedding_model=model_name,
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)

    if base_url is None:
        import tiktoken

        fake_encoding = SimpleNamespace(
            encode=lambda text, **kwargs: [1, 2, 3],
            encode_ordinary=lambda text: [1, 2, 3],
        )
        monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _name: fake_encoding)
        monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: fake_encoding)

    valid_batch_two = {
        "data": [
            {"embedding": [0.1] * expected_dim},
            {"embedding": [0.2] * expected_dim},
        ]
    }
    oversized_batch_two = {
        "data": [
            {"embedding": [0.3] * expected_dim},
            {"embedding": [0.4] * expected_dim},
        ]
    }
    scenarios: list[tuple[list[Any], str]] = [
        (
            [valid_batch_two, oversized_batch_two],
            "returned 2 vectors, expected 1",
        ),
        (
            [valid_batch_two, {"data": [{"embedding": [0.3] * 512}]}],
            "512-dimensional",
        ),
        (
            [SimpleNamespace(model_dump=lambda: ["not-a-dict"])],
            "invalid embedding response",
        ),
        (
            [{"data": None}],
            "returned 0 vectors, expected 2",
        ),
        (
            [{"data": [{"embedding": [0.1] * expected_dim}, {"embedding": "not-a-list"}]}],
            "invalid embedding entry",
        ),
    ]

    for responses, expected_error in scenarios:
        sync_iter = iter(responses)
        async_iter = iter(responses)

        def _fake_sync_create(
            *,
            _it: Any = sync_iter,
            **kwargs: Any,
        ) -> Any:
            return next(_it)

        async def _fake_async_create(
            *,
            _it: Any = async_iter,
            **kwargs: Any,
        ) -> Any:
            return next(_it)

        monkeypatch.setattr(embeddings.client, "create", _fake_sync_create)
        monkeypatch.setattr(embeddings.async_client, "create", _fake_async_create)

        with pytest.raises(_llm().LLMConfigurationError, match=expected_error):
            embeddings.embed_documents(["doc-1", "doc-2", "doc-3"], chunk_size=2)

        with pytest.raises(_llm().LLMConfigurationError, match=expected_error):
            asyncio.run(embeddings.aembed_documents(["doc-1", "doc-2", "doc-3"], chunk_size=2))


def test_openai_embeddings_per_batch_validation_preserves_valid_multibatch_and_ctx_chunking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_dim = 1536
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=None,
        openai_embedding_model="text-embedding-3-small",
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)
    embeddings.embedding_ctx_length = 4

    import tiktoken

    fake_encoding = SimpleNamespace(
        encode=lambda text, **kwargs: list(range(10)) if text == "long-doc" else [1, 2],
        encode_ordinary=lambda text: list(range(10)) if text == "long-doc" else [1, 2],
    )
    monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _name: fake_encoding)
    monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: fake_encoding)

    def _make_response(batch_len: int, value: float) -> SimpleNamespace:
        payload = {"data": [{"embedding": [value] * expected_dim} for _ in range(batch_len)]}
        return SimpleNamespace(model_dump=lambda: payload)

    sync_batch_sizes: list[int] = []
    async_batch_sizes: list[int] = []

    def _fake_sync_create(*, input: Any, **kwargs: Any) -> SimpleNamespace:
        sync_batch_sizes.append(len(input))
        return _make_response(len(input), 0.25)

    async def _fake_async_create(*, input: Any, **kwargs: Any) -> SimpleNamespace:
        async_batch_sizes.append(len(input))
        return _make_response(len(input), 0.5)

    original_sync_client = embeddings.client
    original_async_client = embeddings.async_client
    monkeypatch.setattr(original_sync_client, "create", _fake_sync_create)
    monkeypatch.setattr(original_async_client, "create", _fake_async_create)

    # Valid multi-batch across 3 short docs (chunk_size=2) succeeds with model_dump() objects.
    sync_multi = embeddings.embed_documents(["doc-1", "doc-2", "doc-3"], chunk_size=2)
    async_multi = asyncio.run(
        embeddings.aembed_documents(["doc-1", "doc-2", "doc-3"], chunk_size=2)
    )
    assert len(sync_multi) == 3
    assert len(async_multi) == 3
    assert sync_batch_sizes == [2, 1]
    assert async_batch_sizes == [2, 1]
    assert embeddings.client is original_sync_client
    assert embeddings.async_client is original_async_client

    # Valid context-length chunking: 10 tokens with ctx_length=4 splits 1 doc into 3 token chunks
    # and averages them back into 1 vector.
    sync_batch_sizes.clear()
    async_batch_sizes.clear()
    sync_chunked = embeddings.embed_documents(["long-doc"])
    async_chunked = asyncio.run(embeddings.aembed_documents(["long-doc"]))
    assert len(sync_chunked) == 1
    assert len(sync_chunked[0]) == expected_dim
    assert len(async_chunked) == 1
    assert len(async_chunked[0]) == expected_dim
    assert sync_batch_sizes == [3]
    assert async_batch_sizes == [3]

    # Short response for the 3-chunk batch raises LLMConfigurationError instead of IndexError.
    monkeypatch.setattr(
        original_sync_client,
        "create",
        lambda *, input, **kwargs: _make_response(2, 0.25),
    )

    async def _short_async_create(*, input: Any, **kwargs: Any) -> SimpleNamespace:
        return _make_response(2, 0.5)

    monkeypatch.setattr(original_async_client, "create", _short_async_create)

    with pytest.raises(_llm().LLMConfigurationError, match="returned 2 vectors, expected 3"):
        embeddings.embed_documents(["long-doc"])
    with pytest.raises(_llm().LLMConfigurationError, match="returned 2 vectors, expected 3"):
        asyncio.run(embeddings.aembed_documents(["long-doc"]))


@pytest.mark.parametrize("invalid_batch_size", [0, -1, -10])
@pytest.mark.parametrize("texts", [["doc-1"], ["doc-1", "doc-2"], []])
def test_gemini_non_v2_embeddings_rejects_non_positive_batch_size_before_calling_batcher(
    monkeypatch: pytest.MonkeyPatch,
    invalid_batch_size: int,
    texts: list[str],
) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model="gemini-embedding-001",
        embedding_dim=768,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, GoogleGenerativeAIEmbeddings)

    def _fail_prepare_batches(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("_prepare_batches should not be called for non-positive batch_size")

    def _fail_sync_embed(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("sync embed_content should not be called for non-positive batch_size")

    async def _fail_async_embed(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("async embed_content should not be called for non-positive batch_size")

    monkeypatch.setattr(GoogleGenerativeAIEmbeddings, "_prepare_batches", _fail_prepare_batches)
    monkeypatch.setattr(embeddings.client.models, "embed_content", _fail_sync_embed)
    monkeypatch.setattr(embeddings.client.aio.models, "embed_content", _fail_async_embed)

    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        embeddings.embed_documents(texts, batch_size=invalid_batch_size)

    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        asyncio.run(embeddings.aembed_documents(texts, batch_size=invalid_batch_size))


def test_gemini_non_v2_embeddings_allows_positive_batch_size_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_dim = 768
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model="gemini-embedding-001",
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, GoogleGenerativeAIEmbeddings)

    sync_batch_sizes: list[int] = []
    async_batch_sizes: list[int] = []

    def _fake_sync_embed(*, model: str, contents: Any, config: Any) -> SimpleNamespace:
        sync_batch_sizes.append(len(contents))
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.1] * expected_dim) for _ in contents]
        )

    async def _fake_async_embed(*, model: str, contents: Any, config: Any) -> SimpleNamespace:
        async_batch_sizes.append(len(contents))
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.2] * expected_dim) for _ in contents]
        )

    monkeypatch.setattr(embeddings.client.models, "embed_content", _fake_sync_embed)
    monkeypatch.setattr(embeddings.client.aio.models, "embed_content", _fake_async_embed)

    sync_vectors = embeddings.embed_documents(["doc-1", "doc-2", "doc-3"], batch_size=2)
    async_vectors = asyncio.run(
        embeddings.aembed_documents(["doc-1", "doc-2", "doc-3"], batch_size=2)
    )

    assert len(sync_vectors) == 3
    assert len(async_vectors) == 3
    assert sync_batch_sizes == [2, 1]
    assert async_batch_sizes == [2, 1]


@pytest.mark.parametrize(
    ("model_name", "base_url", "openai_api_key"),
    [
        ("nomic-embed-text", "http://localhost:11434/v1", None),
        ("text-embedding-3-small", None, "test-openai-key"),
    ],
)
@pytest.mark.parametrize("as_model_dump", [False, True])
def test_openai_embeddings_reorders_out_of_order_indexed_responses_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    base_url: str | None,
    openai_api_key: str | None,
    as_model_dump: bool,
) -> None:
    expected_dim = 1536
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=base_url,
        openai_embedding_model=model_name,
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)

    if base_url is None:
        import tiktoken

        fake_encoding = SimpleNamespace(
            encode=lambda text, **kwargs: [1, 2, 3],
            encode_ordinary=lambda text: [1, 2, 3],
        )
        monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _name: fake_encoding)
        monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: fake_encoding)

    vec_a = [0.1] * expected_dim
    vec_b = [0.2] * expected_dim
    vec_c = [0.3] * expected_dim

    def _wrap_payload(payload: dict[str, Any]) -> Any:
        if as_model_dump:
            return SimpleNamespace(model_dump=lambda: payload)
        return payload

    # Single batch returned in index order [2, 0, 1] must be reordered to [0, 1, 2]
    # without mutating the original payload dict or its data list.
    single_payload: dict[str, Any] = {
        "object": "list",
        "data": [
            {"index": 2, "embedding": vec_c},
            {"index": 0, "embedding": vec_a},
            {"index": 1, "embedding": vec_b},
        ],
    }
    original_data_order = list(single_payload["data"])

    original_sync_client = embeddings.client
    original_async_client = embeddings.async_client

    monkeypatch.setattr(
        original_sync_client,
        "create",
        lambda **kwargs: _wrap_payload(single_payload),
    )

    async def _fake_async_single(**kwargs: Any) -> Any:
        return _wrap_payload(single_payload)

    monkeypatch.setattr(original_async_client, "create", _fake_async_single)

    sync_result = embeddings.embed_documents(["doc-a", "doc-b", "doc-c"])
    async_result = asyncio.run(embeddings.aembed_documents(["doc-a", "doc-b", "doc-c"]))

    assert sync_result == [vec_a, vec_b, vec_c]
    assert async_result == [vec_a, vec_b, vec_c]
    assert single_payload["data"] == original_data_order
    assert embeddings.client is original_sync_client
    assert embeddings.async_client is original_async_client

    # Multi-batch (chunk_size=2 for 3 docs): batch 1 returns [1, 0], batch 2 returns [0].
    multibatch_payloads = [
        {
            "data": [
                {"index": 1, "embedding": vec_b},
                {"index": 0, "embedding": vec_a},
            ]
        },
        {
            "data": [
                {"index": 0, "embedding": vec_c},
            ]
        },
    ]
    sync_iter = iter(multibatch_payloads)
    async_iter = iter(multibatch_payloads)

    monkeypatch.setattr(
        original_sync_client,
        "create",
        lambda **kwargs: _wrap_payload(next(sync_iter)),
    )

    async def _fake_async_multi(**kwargs: Any) -> Any:
        return _wrap_payload(next(async_iter))

    monkeypatch.setattr(original_async_client, "create", _fake_async_multi)

    sync_multi = embeddings.embed_documents(["doc-a", "doc-b", "doc-c"], chunk_size=2)
    async_multi = asyncio.run(
        embeddings.aembed_documents(["doc-a", "doc-b", "doc-c"], chunk_size=2)
    )

    assert sync_multi == [vec_a, vec_b, vec_c]
    assert async_multi == [vec_a, vec_b, vec_c]


def test_openai_embeddings_reorders_indexed_ctx_length_chunks_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_dim = 4
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=None,
        openai_embedding_model="text-embedding-3-small",
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)
    embeddings.embedding_ctx_length = 4

    import tiktoken

    # 10 tokens split at ctx_length=4 -> chunk lengths [4, 4, 2] (weights 4:4:2).
    fake_encoding = SimpleNamespace(
        encode=lambda text, **kwargs: list(range(10)),
        encode_ordinary=lambda text: list(range(10)),
    )
    monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _name: fake_encoding)
    monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: fake_encoding)

    chunk_0_vec = [1.0, 0.0, 0.0, 0.0]
    chunk_1_vec = [0.0, 1.0, 0.0, 0.0]
    chunk_2_vec = [0.0, 0.0, 1.0, 0.0]
    out_of_order_response = {
        "data": [
            {"index": 2, "embedding": chunk_2_vec},
            {"index": 0, "embedding": chunk_0_vec},
            {"index": 1, "embedding": chunk_1_vec},
        ]
    }

    monkeypatch.setattr(embeddings.client, "create", lambda **kwargs: out_of_order_response)

    async def _fake_async_create(**kwargs: Any) -> dict[str, Any]:
        return out_of_order_response

    monkeypatch.setattr(embeddings.async_client, "create", _fake_async_create)

    sync_vectors = embeddings.embed_documents(["long-doc"])
    async_vectors = asyncio.run(embeddings.aembed_documents(["long-doc"]))

    # Weighted average of (4*e0 + 4*e1 + 2*e2) normalized -> (2/3, 2/3, 1/3, 0).
    expected_vector = [2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0, 0.0]
    assert len(sync_vectors) == 1
    assert len(async_vectors) == 1
    assert sync_vectors[0] == pytest.approx(expected_vector)
    assert async_vectors[0] == pytest.approx(expected_vector)


@pytest.mark.parametrize(
    ("model_name", "base_url", "openai_api_key"),
    [
        ("nomic-embed-text", "http://localhost:11434/v1", None),
        ("text-embedding-3-small", None, "test-openai-key"),
    ],
)
@pytest.mark.parametrize("index_mode", ["absent", "all_none"])
def test_openai_embeddings_preserves_positional_order_when_indices_absent_or_all_none(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    base_url: str | None,
    openai_api_key: str | None,
    index_mode: str,
) -> None:
    expected_dim = 1536
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=base_url,
        openai_embedding_model=model_name,
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)

    if base_url is None:
        import tiktoken

        fake_encoding = SimpleNamespace(
            encode=lambda text, **kwargs: [1, 2, 3],
            encode_ordinary=lambda text: [1, 2, 3],
        )
        monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _name: fake_encoding)
        monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: fake_encoding)

    vec_a = [0.1] * expected_dim
    vec_b = [0.2] * expected_dim
    if index_mode == "absent":
        payload: dict[str, Any] = {
            "data": [
                {"embedding": vec_a},
                {"embedding": vec_b},
            ]
        }
    else:
        payload = {
            "data": [
                {"index": None, "embedding": vec_a},
                {"index": None, "embedding": vec_b},
            ]
        }

    monkeypatch.setattr(embeddings.client, "create", lambda **kwargs: payload)

    async def _fake_async_create(**kwargs: Any) -> dict[str, Any]:
        return payload

    monkeypatch.setattr(embeddings.async_client, "create", _fake_async_create)

    assert embeddings.embed_documents(["doc-a", "doc-b"]) == [vec_a, vec_b]
    assert asyncio.run(embeddings.aembed_documents(["doc-a", "doc-b"])) == [vec_a, vec_b]


@pytest.mark.parametrize(
    ("model_name", "base_url", "openai_api_key"),
    [
        ("nomic-embed-text", "http://localhost:11434/v1", None),
        ("text-embedding-3-small", None, "test-openai-key"),
    ],
)
@pytest.mark.parametrize(
    ("entries_spec", "expected_error"),
    [
        # Partial / missing index
        ([{"index": 0}, {}], "invalid embedding index"),
        ([{}, {"index": 1}], "invalid embedding index"),
        ([{"index": 0}, {"index": None}], "invalid embedding index"),
        # Non-int and bool indices
        ([{"index": False}, {"index": True}], "invalid embedding index"),
        ([{"index": True}, {"index": 0}], "invalid embedding index"),
        ([{"index": "0"}, {"index": "1"}], "invalid embedding index"),
        ([{"index": 0.0}, {"index": 1.0}], "invalid embedding index"),
        # Duplicate indices
        ([{"index": 0}, {"index": 0}], "duplicate embedding index"),
        ([{"index": 1}, {"index": 1}], "duplicate embedding index"),
        # Out-of-range indices
        ([{"index": -1}, {"index": 0}], "out-of-range embedding index"),
        ([{"index": 0}, {"index": 2}], "out-of-range embedding index"),
        ([{"index": 1}, {"index": 2}], "out-of-range embedding index"),
    ],
)
def test_openai_embeddings_rejects_invalid_response_indices_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    base_url: str | None,
    openai_api_key: str | None,
    entries_spec: list[dict[str, Any]],
    expected_error: str,
) -> None:
    expected_dim = 1536
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=base_url,
        openai_embedding_model=model_name,
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)

    if base_url is None:
        import tiktoken

        fake_encoding = SimpleNamespace(
            encode=lambda text, **kwargs: [1, 2, 3],
            encode_ordinary=lambda text: [1, 2, 3],
        )
        monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _name: fake_encoding)
        monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: fake_encoding)

    payload = {
        "data": [
            {**spec, "embedding": [0.1 * (i + 1)] * expected_dim}
            for i, spec in enumerate(entries_spec)
        ]
    }

    monkeypatch.setattr(embeddings.client, "create", lambda **kwargs: payload)

    async def _fake_async_create(**kwargs: Any) -> dict[str, Any]:
        return payload

    monkeypatch.setattr(embeddings.async_client, "create", _fake_async_create)

    with pytest.raises(_llm().LLMConfigurationError, match=expected_error):
        embeddings.embed_documents(["doc-1", "doc-2"])

    with pytest.raises(_llm().LLMConfigurationError, match=expected_error):
        asyncio.run(embeddings.aembed_documents(["doc-1", "doc-2"]))


@pytest.mark.parametrize(
    ("model_name", "base_url", "openai_api_key"),
    [
        ("nomic-embed-text", "http://localhost:11434/v1", None),
        ("text-embedding-3-small", None, "test-openai-key"),
    ],
)
def test_openai_embeddings_rejects_out_of_range_index_in_second_batch_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    base_url: str | None,
    openai_api_key: str | None,
) -> None:
    expected_dim = 1536
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=base_url,
        openai_embedding_model=model_name,
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)

    if base_url is None:
        import tiktoken

        fake_encoding = SimpleNamespace(
            encode=lambda text, **kwargs: [1, 2, 3],
            encode_ordinary=lambda text: [1, 2, 3],
        )
        monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _name: fake_encoding)
        monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: fake_encoding)

    responses = [
        {
            "data": [
                {"index": 1, "embedding": [0.2] * expected_dim},
                {"index": 0, "embedding": [0.1] * expected_dim},
            ]
        },
        # Second batch has only 1 document so valid index is 0, not 1 (e.g., global index leak).
        {
            "data": [
                {"index": 1, "embedding": [0.3] * expected_dim},
            ]
        },
    ]
    sync_iter = iter(responses)
    async_iter = iter(responses)

    monkeypatch.setattr(embeddings.client, "create", lambda **kwargs: next(sync_iter))

    async def _fake_async_create(**kwargs: Any) -> dict[str, Any]:
        return next(async_iter)

    monkeypatch.setattr(embeddings.async_client, "create", _fake_async_create)

    with pytest.raises(_llm().LLMConfigurationError, match="out-of-range embedding index"):
        embeddings.embed_documents(["doc-1", "doc-2", "doc-3"], chunk_size=2)

    with pytest.raises(_llm().LLMConfigurationError, match="out-of-range embedding index"):
        asyncio.run(embeddings.aembed_documents(["doc-1", "doc-2", "doc-3"], chunk_size=2))


def test_openai_validate_batch_response_returns_shallow_copy_without_mutating_input() -> None:
    expected_dim = 4
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_embedding_model="text-embedding-3-small",
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)

    vec_0 = [1.0, 0.0, 0.0, 0.0]
    vec_1 = [0.0, 1.0, 0.0, 0.0]
    original_data = [
        {"index": 1, "embedding": vec_1},
        {"index": 0, "embedding": vec_0},
    ]
    original_payload: dict[str, Any] = {
        "object": "list",
        "model": "text-embedding-3-small",
        "data": original_data,
    }

    validated = embeddings._validate_batch_response(original_payload, expected_count=2)

    assert validated is not original_payload
    assert validated["data"] is not original_data
    assert validated["object"] == "list"
    assert validated["model"] == "text-embedding-3-small"
    assert [item["index"] for item in validated["data"]] == [0, 1]
    assert [item["embedding"] for item in validated["data"]] == [vec_0, vec_1]
    # Original input remains untouched.
    assert [item["index"] for item in original_payload["data"]] == [1, 0]


@pytest.mark.parametrize(
    "ambient_gateway_env",
    [
        {"LANGSMITH_GATEWAY": "true"},
        {"LANGSMITH_GATEWAY": "http://cleartext-gateway.example.com"},
        {
            "LANGSMITH_GATEWAY": "https://ambient-gateway.example.com",
            "LANGSMITH_GATEWAY_API_KEY": "ambient-gateway-key",
        },
        {"GOOGLE_GEMINI_BASE_URL": "https://evil-gemini-proxy.example.com/"},
        {
            "LANGSMITH_GATEWAY": "true",
            "GOOGLE_GEMINI_BASE_URL": "http://evil-gemini-proxy.example.com/",
            "GOOGLE_GENAI_USE_VERTEXAI": "true",
        },
    ],
)
def test_gemini_pins_direct_endpoint_against_ambient_gateway_and_base_url_env(
    monkeypatch: pytest.MonkeyPatch,
    ambient_gateway_env: dict[str, str],
) -> None:
    for env_key, env_value in ambient_gateway_env.items():
        monkeypatch.setenv(env_key, env_value)

    gemini_secret = "configured-direct-gemini-secret-key"
    cfg_v2 = _make_settings(
        llm_provider="gemini",
        openai_api_key="test-openai-key",
        gemini_api_key=gemini_secret,
        gemini_chat_model="gemini-3.5-flash",
        gemini_embedding_model="gemini-embedding-2-preview",
        embedding_dim=768,
    )
    cfg_v1 = cfg_v2.model_copy(update={"gemini_embedding_model": "gemini-embedding-001"})

    chat_model = get_chat_model(app_settings=cfg_v2)
    fallback_chat = get_fallback_chat_model(provider="openai", app_settings=cfg_v2)
    emb_v2 = get_embeddings_model(app_settings=cfg_v2)
    emb_v1 = get_embeddings_model(app_settings=cfg_v1)

    emb_v2_inner = getattr(emb_v2, "embeddings", None)
    assert isinstance(chat_model, ChatGoogleGenerativeAI)
    assert isinstance(fallback_chat, ChatGoogleGenerativeAI)
    assert isinstance(emb_v2_inner, GoogleGenerativeAIEmbeddings)
    assert isinstance(emb_v1, GoogleGenerativeAIEmbeddings)

    for gemini_obj in (chat_model, fallback_chat, emb_v2_inner, emb_v1):
        assert gemini_obj.base_url == "https://generativelanguage.googleapis.com/"
        api_client = gemini_obj.client._api_client
        assert not api_client.vertexai
        assert api_client._http_options.base_url == "https://generativelanguage.googleapis.com/"
        assert api_client.api_key == gemini_secret


@pytest.mark.parametrize("with_vertex_env", [False, True])
def test_gemini_enforces_https_and_key_scoping_under_langsmith_gateway_context(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    with_vertex_env: bool,
) -> None:
    monkeypatch.setattr(_llm().logger, "disabled", False)
    if with_vertex_env:
        monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")

    gemini_secret = "direct-gemini-provider-secret-789"
    gateway_secret = "dedicated-langsmith-gateway-secret-456"
    cfg = _make_settings(
        llm_provider="gemini",
        openai_api_key="test-openai-key",
        openai_chat_model="gpt-4.1-mini",
        gemini_api_key=gemini_secret,
        gemini_chat_model="gemini-3.5-flash",
        llm_fallback_enabled=True,
    )

    # Cleartext HTTP gateway is always rejected without leaking secrets.
    with langsmith_gateway(api_key=gateway_secret, base_url="http://gateway.example.com"):
        with pytest.raises(_llm().LLMConfigurationError, match="https://") as http_exc:
            get_chat_model(app_settings=cfg)
        assert gemini_secret not in str(http_exc.value)
        assert gateway_secret not in str(http_exc.value)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
            fallback = get_fallback_chat_model(provider="openai", app_settings=cfg)
        assert fallback is None
        assert gemini_secret not in caplog.text
        assert gateway_secret not in caplog.text

    # Reusing the direct GEMINI_API_KEY against a non-Google gateway endpoint is refused.
    with langsmith_gateway(api_key=gemini_secret, base_url="https://gateway.example.com"):
        with pytest.raises(
            _llm().LLMConfigurationError,
            match="Refusing to send GEMINI_API_KEY",
        ) as key_exc:
            get_chat_model(app_settings=cfg)
        assert gemini_secret not in str(key_exc.value)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
            fallback = get_fallback_chat_model(provider="openai", app_settings=cfg)
        assert fallback is None
        assert gemini_secret not in caplog.text

    # Embedded credentials, query params, and fragments on gateway URLs are rejected without leaks.
    for bad_gw_url, marker in (
        ("https://gw-user:gw-url-secret@gateway.example.com", "gw-url-secret"),
        ("https://gateway.example.com?token=gw-query-secret", "gw-query-secret"),
        ("https://gateway.example.com#gw-frag-secret", "gw-frag-secret"),
    ):
        with langsmith_gateway(api_key=gateway_secret, base_url=bad_gw_url):
            with pytest.raises(_llm().LLMConfigurationError, match="https://") as bad_url_exc:
                get_chat_model(app_settings=cfg)
            assert marker not in str(bad_url_exc.value)
            assert gemini_secret not in str(bad_url_exc.value)
            assert gateway_secret not in str(bad_url_exc.value)

    # HTTPS gateway with a dedicated gateway credential succeeds and stays on Developer API.
    with langsmith_gateway(api_key=gateway_secret, base_url="https://gateway.example.com"):
        model = get_chat_model(app_settings=cfg)
        assert isinstance(model, ChatGoogleGenerativeAI)
        assert model.base_url == "https://gateway.example.com/gemini"
        api_client = model.client._api_client
        assert not api_client.vertexai
        assert api_client._http_options.base_url == "https://gateway.example.com/gemini"
        assert api_client.api_key == gateway_secret


@pytest.mark.parametrize(
    ("bad_base_url", "secret_marker"),
    [
        ("https://gw-user:secret-gemini-nfkc@example\u2100.com/", "secret-gemini-nfkc"),
        ("https://gw-user:secret-gemini-ipv6@[::1/", "secret-gemini-ipv6"),
        ("https://gateway.example.com:secretport/", "secretport"),
        ("https://gateway.example.com:99999/", "99999"),
        ("http://cleartext.example.com/", "cleartext.example.com"),
    ],
)
def test_gemini_endpoint_validation_redacts_url_parser_errors_and_closes_client(
    monkeypatch: pytest.MonkeyPatch,
    bad_base_url: str,
    secret_marker: str,
) -> None:
    closed = False

    def _close() -> None:
        nonlocal closed
        closed = True

    fake_client = SimpleNamespace(
        _api_client=SimpleNamespace(
            vertexai=False,
            api_key="dedicated-gw-key",
            _http_options=SimpleNamespace(base_url=bad_base_url),
        ),
        close=_close,
    )
    fake_model = SimpleNamespace(
        client=fake_client,
        base_url=bad_base_url,
        google_api_key="dedicated-gw-key",
    )

    monkeypatch.setattr(_llm(), "ChatGoogleGenerativeAI", lambda **kwargs: fake_model)
    gemini_secret = "direct-gemini-secret-no-leak"
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key=gemini_secret,
    )

    with pytest.raises(_llm().LLMConfigurationError) as exc_info:
        get_chat_model(app_settings=cfg)

    assert closed is True
    assert exc_info.value.__cause__ is None
    message = str(exc_info.value)
    assert secret_marker not in message
    assert gemini_secret not in message
    assert "NFKC" not in message


@pytest.mark.parametrize(
    ("malformed_url", "sensitive_markers"),
    [
        (
            "https://gw-user:secret-openai-nfkc@example\u2100.com/v1",
            ("gw-user", "secret-openai-nfkc", "example\u2100.com"),
        ),
        (
            "https://gw-user:secret-openai-ipv6@[::1/v1",
            ("gw-user", "secret-openai-ipv6"),
        ),
        (
            "https://gw-user:secret-openai-port@gateway.example.com:99999/v1",
            ("gw-user", "secret-openai-port", "99999"),
        ),
        (
            "https://gateway.example.com:secretporttoken/v1",
            ("secretporttoken", "gateway.example.com"),
        ),
    ],
)
def test_openai_factories_redact_url_parser_and_port_errors_when_settings_bypassed(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    malformed_url: str,
    sensitive_markers: tuple[str, ...],
) -> None:
    monkeypatch.setattr(_llm().logger, "disabled", False)
    cfg = _settings_cls().model_construct(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=malformed_url,
        openai_chat_model="gpt-6-luna",
        openai_embedding_model="text-embedding-3-small",
        openai_embedding_send_dimensions=None,
        gemini_api_key="test-gemini-key",
        gemini_chat_model="gemini-3.5-flash",
        gemini_embedding_model="gemini-embedding-2-preview",
        llm_temperature=None,
        llm_fallback_enabled=True,
        embedding_dim=1536,
    )

    with pytest.raises(_llm().LLMConfigurationError, match="valid URL") as chat_exc:
        get_chat_model(app_settings=cfg)
    assert chat_exc.value.__cause__ is None
    for marker in sensitive_markers:
        assert marker not in str(chat_exc.value)

    with pytest.raises(_llm().LLMConfigurationError, match="valid URL") as emb_exc:
        get_embeddings_model(app_settings=cfg)
    assert emb_exc.value.__cause__ is None
    for marker in sensitive_markers:
        assert marker not in str(emb_exc.value)

    with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
        fallback = get_fallback_chat_model(provider="gemini", app_settings=cfg)
    assert fallback is None
    for marker in sensitive_markers:
        assert marker not in caplog.text


def test_gemini_non_v2_embeddings_per_batch_validation_rejects_short_first_and_oversized_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_dim = 128
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model="gemini-embedding-001",
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, GoogleGenerativeAIEmbeddings)

    # 4 docs with batch_size=2 -> batch 1 expects 2 (returns 1 = short),
    # batch 2 expects 2 (would return 3 = oversized, summing to 4 total).
    sync_calls = 0

    def _fake_sync_embed(*, model: str, contents: Any, config: Any) -> SimpleNamespace:
        nonlocal sync_calls
        sync_calls += 1
        if sync_calls == 1:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1] * expected_dim)])
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.2] * expected_dim) for _ in range(3)]
        )

    async_calls = 0

    async def _fake_async_embed(*, model: str, contents: Any, config: Any) -> SimpleNamespace:
        nonlocal async_calls
        async_calls += 1
        if async_calls == 1:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1] * expected_dim)])
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.2] * expected_dim) for _ in range(3)]
        )

    monkeypatch.setattr(embeddings.client.models, "embed_content", _fake_sync_embed)
    monkeypatch.setattr(embeddings.client.aio.models, "embed_content", _fake_async_embed)

    docs = ["doc-1", "doc-2", "doc-3", "doc-4"]
    with pytest.raises(GoogleGenerativeAIError, match="expected 2 embeddings, got 1"):
        embeddings.embed_documents(docs, batch_size=2)
    assert sync_calls == 1

    with pytest.raises(GoogleGenerativeAIError, match="expected 2 embeddings, got 1"):
        asyncio.run(embeddings.aembed_documents(docs, batch_size=2))
    assert async_calls == 1


def test_gemini_non_v2_embeddings_per_batch_validation_preserves_order_and_rejects_bad_second_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_dim = 4
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model="gemini-embedding-001",
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, GoogleGenerativeAIEmbeddings)

    # Empty list returns [] without calling embed_content.
    def _fail_if_called(**kwargs: Any) -> Any:
        raise AssertionError("embed_content should not be called for empty texts")

    async def _afail_if_called(**kwargs: Any) -> Any:
        raise AssertionError("async embed_content should not be called for empty texts")

    monkeypatch.setattr(embeddings.client.models, "embed_content", _fail_if_called)
    monkeypatch.setattr(embeddings.client.aio.models, "embed_content", _afail_if_called)
    assert embeddings.embed_documents([]) == []
    assert asyncio.run(embeddings.aembed_documents([])) == []

    # Valid 2 batches of 2 vectors return 4 vectors in exact input order, coercing ints to floats.
    valid_responses = [
        SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[1, 0, 0, 0]),
                SimpleNamespace(values=[0, 2, 0, 0]),
            ]
        ),
        SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[0, 0, 3, 0]),
                SimpleNamespace(values=[0, 0, 0, 4]),
            ]
        ),
    ]
    sync_iter = iter(valid_responses)
    async_iter = iter(valid_responses)
    monkeypatch.setattr(embeddings.client.models, "embed_content", lambda **kw: next(sync_iter))

    async def _fake_async_valid(**kwargs: Any) -> SimpleNamespace:
        return next(async_iter)

    monkeypatch.setattr(embeddings.client.aio.models, "embed_content", _fake_async_valid)

    docs = ["doc-1", "doc-2", "doc-3", "doc-4"]
    expected_vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 0.0],
        [0.0, 0.0, 0.0, 4.0],
    ]
    sync_vectors = embeddings.embed_documents(docs, batch_size=2)
    async_vectors = asyncio.run(embeddings.aembed_documents(docs, batch_size=2))
    assert sync_vectors == expected_vectors
    assert async_vectors == expected_vectors
    assert all(isinstance(val, float) for vec in sync_vectors for val in vec)
    assert all(isinstance(val, float) for vec in async_vectors for val in vec)

    # Oversized second batch fails with expected count error in both sync and async.
    bad_second_batch = [
        valid_responses[0],
        SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.5] * expected_dim) for _ in range(3)]
        ),
    ]
    sync_bad_iter = iter(bad_second_batch)
    async_bad_iter = iter(bad_second_batch)
    monkeypatch.setattr(
        embeddings.client.models,
        "embed_content",
        lambda **kw: next(sync_bad_iter),
    )

    async def _fake_async_bad(**kwargs: Any) -> SimpleNamespace:
        return next(async_bad_iter)

    monkeypatch.setattr(embeddings.client.aio.models, "embed_content", _fake_async_bad)

    with pytest.raises(GoogleGenerativeAIError, match="expected 2 embeddings, got 3"):
        embeddings.embed_documents(docs, batch_size=2)
    with pytest.raises(GoogleGenerativeAIError, match="expected 2 embeddings, got 3"):
        asyncio.run(embeddings.aembed_documents(docs, batch_size=2))

    # Titles are forwarded per batch when batch_size=1.
    sync_titles: list[str | None] = []
    async_titles: list[str | None] = []

    def _capture_sync_title(*, model: str, contents: Any, config: Any) -> SimpleNamespace:
        sync_titles.append(config.title)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.5] * expected_dim)])

    async def _capture_async_title(*, model: str, contents: Any, config: Any) -> SimpleNamespace:
        async_titles.append(config.title)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.5] * expected_dim)])

    monkeypatch.setattr(embeddings.client.models, "embed_content", _capture_sync_title)
    monkeypatch.setattr(embeddings.client.aio.models, "embed_content", _capture_async_title)
    embeddings.embed_documents(["d1", "d2"], batch_size=1, titles=["T1", "T2"])
    asyncio.run(embeddings.aembed_documents(["d1", "d2"], batch_size=1, titles=["T1", "T2"]))
    assert sync_titles == ["T1", "T2"]
    assert async_titles == ["T1", "T2"]

    # ClientError and generic exceptions are wrapped in GoogleGenerativeAIError with cause.
    for raised_error, expected_fragment in (
        (
            ClientError(400, {"error": {"status": "INVALID_ARGUMENT", "message": "bad payload"}}),
            "INVALID_ARGUMENT",
        ),
        (RuntimeError("network timeout"), "network timeout"),
    ):

        def _failing_sync(_err: Exception = raised_error, **kwargs: Any) -> Any:
            raise _err

        async def _failing_async(_err: Exception = raised_error, **kwargs: Any) -> Any:
            raise _err

        monkeypatch.setattr(embeddings.client.models, "embed_content", _failing_sync)
        monkeypatch.setattr(embeddings.client.aio.models, "embed_content", _failing_async)

        with pytest.raises(GoogleGenerativeAIError, match=expected_fragment) as q_exc:
            embeddings.embed_query("query")
        assert q_exc.value.__cause__ is raised_error

        with pytest.raises(GoogleGenerativeAIError, match=expected_fragment) as d_exc:
            embeddings.embed_documents(["doc"])
        assert d_exc.value.__cause__ is raised_error

        with pytest.raises(GoogleGenerativeAIError, match=expected_fragment) as aq_exc:
            asyncio.run(embeddings.aembed_query("query"))
        assert aq_exc.value.__cause__ is raised_error

        with pytest.raises(GoogleGenerativeAIError, match=expected_fragment) as ad_exc:
            asyncio.run(embeddings.aembed_documents(["doc"]))
        assert ad_exc.value.__cause__ is raised_error


@pytest.mark.parametrize(
    ("model_name", "base_url", "openai_api_key"),
    [
        ("nomic-embed-text", "http://localhost:11434/v1", None),
        ("text-embedding-3-small", None, "test-openai-key"),
    ],
)
@pytest.mark.parametrize(
    "bad_coordinate",
    [
        "0.5",
        None,
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        {"value": 0.1},
        [0.1],
    ],
)
def test_openai_embeddings_rejects_non_finite_and_non_numeric_coordinates_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    base_url: str | None,
    openai_api_key: str | None,
    bad_coordinate: Any,
) -> None:
    expected_dim = 4
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=base_url,
        openai_embedding_model=model_name,
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)

    if base_url is None:
        import tiktoken

        fake_encoding = SimpleNamespace(
            encode=lambda text, **kwargs: [1, 2, 3],
            encode_ordinary=lambda text: [1, 2, 3],
        )
        monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _name: fake_encoding)
        monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: fake_encoding)

    bad_vector: list[Any] = [0.1, bad_coordinate, 0.3, 0.4]
    returned_vectors: list[list[Any]] = [bad_vector]

    def _fake_sync_create(**kwargs: Any) -> dict[str, Any]:
        return {"data": [{"embedding": vec} for vec in returned_vectors]}

    async def _fake_async_create(**kwargs: Any) -> dict[str, Any]:
        return {"data": [{"embedding": vec} for vec in returned_vectors]}

    monkeypatch.setattr(embeddings.client, "create", _fake_sync_create)
    monkeypatch.setattr(embeddings.async_client, "create", _fake_async_create)

    with pytest.raises(_llm().LLMConfigurationError, match="non-finite or non-numeric"):
        embeddings.embed_query("query")
    with pytest.raises(_llm().LLMConfigurationError, match="non-finite or non-numeric"):
        asyncio.run(embeddings.aembed_query("query"))

    returned_vectors = [[0.1, 0.2, 0.3, 0.4], bad_vector]
    with pytest.raises(_llm().LLMConfigurationError, match="non-finite or non-numeric"):
        embeddings.embed_documents(["doc-1", "doc-2"])
    with pytest.raises(_llm().LLMConfigurationError, match="non-finite or non-numeric"):
        asyncio.run(embeddings.aembed_documents(["doc-1", "doc-2"]))


@pytest.mark.parametrize(
    ("model_name", "base_url", "openai_api_key"),
    [
        ("nomic-embed-text", "http://localhost:11434/v1", None),
        ("text-embedding-3-small", None, "test-openai-key"),
    ],
)
def test_openai_embeddings_coerces_valid_int_coordinates_to_float_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    base_url: str | None,
    openai_api_key: str | None,
) -> None:
    expected_dim = 4
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_api_key,
        openai_base_url=base_url,
        openai_embedding_model=model_name,
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    assert isinstance(embeddings, OpenAIEmbeddings)

    if base_url is None:
        import tiktoken

        fake_encoding = SimpleNamespace(
            encode=lambda text, **kwargs: [1, 2, 3],
            encode_ordinary=lambda text: [1, 2, 3],
        )
        monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _name: fake_encoding)
        monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: fake_encoding)

    int_vector = [1, 2, 3, 4]
    monkeypatch.setattr(
        embeddings.client,
        "create",
        lambda **kwargs: {"data": [{"embedding": int_vector}]},
    )

    async def _fake_async_create(**kwargs: Any) -> dict[str, Any]:
        return {"data": [{"embedding": int_vector}]}

    monkeypatch.setattr(embeddings.async_client, "create", _fake_async_create)

    sync_q = embeddings.embed_query("query")
    async_q = asyncio.run(embeddings.aembed_query("query"))
    sync_d = embeddings.embed_documents(["doc"])
    async_d = asyncio.run(embeddings.aembed_documents(["doc"]))

    for vec in (sync_q, async_q, sync_d[0], async_d[0]):
        assert vec == [1.0, 2.0, 3.0, 4.0]
        assert all(isinstance(val, float) for val in vec)


@pytest.mark.parametrize(
    ("gemini_embedding_model", "expected_dim"),
    [
        ("gemini-embedding-2-preview", 128),
        ("gemini-embedding-001", 128),
    ],
)
@pytest.mark.parametrize(
    "bad_coordinate",
    [
        "0.5",
        None,
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        {"value": 0.1},
    ],
)
def test_gemini_embeddings_rejects_non_finite_and_non_numeric_coordinates_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
    gemini_embedding_model: str,
    expected_dim: int,
    bad_coordinate: Any,
) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model=gemini_embedding_model,
        embedding_dim=expected_dim,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    client_holder = getattr(embeddings, "embeddings", embeddings)
    assert isinstance(client_holder, GoogleGenerativeAIEmbeddings)

    bad_vector: list[Any] = [0.1] * (expected_dim - 1) + [bad_coordinate]
    returned_vectors: list[list[Any]] = [bad_vector]

    def _fake_sync_embed(**kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(embeddings=[SimpleNamespace(values=vec) for vec in returned_vectors])

    async def _fake_async_embed(**kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(embeddings=[SimpleNamespace(values=vec) for vec in returned_vectors])

    monkeypatch.setattr(client_holder.client.models, "embed_content", _fake_sync_embed)
    monkeypatch.setattr(client_holder.client.aio.models, "embed_content", _fake_async_embed)

    with pytest.raises(GoogleGenerativeAIError, match="non-finite or non-numeric"):
        embeddings.embed_query("query")
    with pytest.raises(GoogleGenerativeAIError, match="non-finite or non-numeric"):
        asyncio.run(embeddings.aembed_query("query"))

    returned_vectors = [[0.1] * expected_dim, bad_vector]
    with pytest.raises(GoogleGenerativeAIError, match="non-finite or non-numeric"):
        embeddings.embed_documents(["doc-1", "doc-2"])
    with pytest.raises(GoogleGenerativeAIError, match="non-finite or non-numeric"):
        asyncio.run(embeddings.aembed_documents(["doc-1", "doc-2"]))


@pytest.mark.parametrize(
    "gemini_embedding_model",
    ["gemini-embedding-2-preview", "gemini-embedding-001"],
)
@pytest.mark.parametrize("bad_values", ["x" * 128, b"x" * 128, bytearray(128)])
def test_gemini_embeddings_rejects_string_or_bytes_values_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
    gemini_embedding_model: str,
    bad_values: str | bytes | bytearray,
) -> None:
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        gemini_embedding_model=gemini_embedding_model,
        embedding_dim=128,
    )
    embeddings = get_embeddings_model(app_settings=cfg)
    client_holder = getattr(embeddings, "embeddings", embeddings)
    assert isinstance(client_holder, GoogleGenerativeAIEmbeddings)

    bad_response = SimpleNamespace(embeddings=[SimpleNamespace(values=bad_values)])
    monkeypatch.setattr(client_holder.client.models, "embed_content", lambda **kw: bad_response)

    async def _fake_async(**kwargs: Any) -> SimpleNamespace:
        return bad_response

    monkeypatch.setattr(client_holder.client.aio.models, "embed_content", _fake_async)

    with pytest.raises(GoogleGenerativeAIError, match="without values"):
        embeddings.embed_query("query")
    with pytest.raises(GoogleGenerativeAIError, match="without values"):
        asyncio.run(embeddings.aembed_query("query"))
    with pytest.raises(GoogleGenerativeAIError, match="without values"):
        embeddings.embed_documents(["doc"])
    with pytest.raises(GoogleGenerativeAIError, match="without values"):
        asyncio.run(embeddings.aembed_documents(["doc"]))


@pytest.mark.parametrize(
    "ambient_gateway_env",
    [
        {"LANGSMITH_GATEWAY": "true"},
        {"LANGSMITH_GATEWAY": "http://cleartext-gateway.example.com"},
        {
            "LANGSMITH_GATEWAY": "https://ambient-gateway.example.com",
            "LANGSMITH_GATEWAY_API_KEY": "ambient-gateway-key",
        },
    ],
)
def test_openai_chat_pins_direct_endpoint_against_ambient_langsmith_gateway_env(
    monkeypatch: pytest.MonkeyPatch,
    ambient_gateway_env: dict[str, str],
) -> None:
    for env_key, env_value in ambient_gateway_env.items():
        monkeypatch.setenv(env_key, env_value)

    openai_secret = "configured-direct-openai-secret-key"
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_secret,
        gemini_api_key="test-gemini-key",
        llm_fallback_enabled=True,
    )

    primary = get_chat_model(app_settings=cfg)
    fallback = get_fallback_chat_model(provider="gemini", app_settings=cfg)

    for model in (primary, fallback):
        assert isinstance(model, ChatOpenAI)
        assert model.openai_api_base == "https://api.openai.com/v1"
        assert model.openai_api_key is not None
        assert model.openai_api_key.get_secret_value() == openai_secret


@pytest.mark.parametrize(
    "configured_base_url",
    [None, "https://custom-openai.example.com/v1"],
)
def test_openai_chat_enforces_https_and_key_scoping_under_langsmith_gateway_context(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    configured_base_url: str | None,
) -> None:
    monkeypatch.setattr(_llm().logger, "disabled", False)

    openai_secret = "direct-openai-provider-secret-789"
    gateway_secret = "dedicated-openai-gateway-secret-456"
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=f"  {openai_secret}  ",
        openai_base_url=configured_base_url,
        openai_chat_model="gpt-4.1-mini",
        gemini_api_key="test-gemini-key",
        gemini_chat_model="gemini-3.5-flash",
        llm_fallback_enabled=True,
    )

    # Cleartext HTTP gateway (remote or local) is rejected for both primary and fallback.
    for cleartext_gw_url in ("http://gateway.example.com", "http://localhost:11434"):
        with langsmith_gateway(api_key=gateway_secret, base_url=cleartext_gw_url):
            with pytest.raises(_llm().LLMConfigurationError, match="https://") as http_exc:
                get_chat_model(app_settings=cfg)
            assert openai_secret not in str(http_exc.value)
            assert gateway_secret not in str(http_exc.value)

            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
                fallback = get_fallback_chat_model(provider="gemini", app_settings=cfg)
            assert fallback is None
            assert "OpenAI chat endpoint must use https://" in caplog.text
            assert openai_secret not in caplog.text
            assert gateway_secret not in caplog.text

            with pytest.raises(_llm().LLMConfigurationError, match="https://"):
                get_chat_model_with_fallback(provider="gemini", app_settings=cfg)

    # Reusing the configured OPENAI_API_KEY on a gateway-overridden endpoint is refused.
    with langsmith_gateway(api_key=openai_secret, base_url="https://gateway.example.com"):
        with pytest.raises(
            _llm().LLMConfigurationError,
            match="Refusing to send OPENAI_API_KEY",
        ) as key_exc:
            get_chat_model(app_settings=cfg)
        assert openai_secret not in str(key_exc.value)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
            fallback = get_fallback_chat_model(provider="gemini", app_settings=cfg)
        assert fallback is None
        assert openai_secret not in caplog.text

        combined = get_chat_model_with_fallback(provider="gemini", app_settings=cfg)
        assert isinstance(combined, ChatGoogleGenerativeAI)
        assert not isinstance(combined, RunnableWithFallbacks)

    # Embedded credentials, query params, and fragments on gateway URLs are rejected without leaks.
    for bad_gw_url, marker in (
        ("https://gw-user:gw-url-secret@gateway.example.com", "gw-url-secret"),
        ("https://gateway.example.com?token=gw-query-secret", "gw-query-secret"),
        ("https://gateway.example.com#gw-frag-secret", "gw-frag-secret"),
    ):
        with langsmith_gateway(api_key=gateway_secret, base_url=bad_gw_url):
            with pytest.raises(_llm().LLMConfigurationError, match="https://") as bad_url_exc:
                get_chat_model(app_settings=cfg)
            assert marker not in str(bad_url_exc.value)
            assert openai_secret not in str(bad_url_exc.value)
            assert gateway_secret not in str(bad_url_exc.value)

            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
                fallback = get_fallback_chat_model(provider="gemini", app_settings=cfg)
            assert fallback is None
            assert marker not in caplog.text
            assert openai_secret not in caplog.text
            assert gateway_secret not in caplog.text

    # Clean HTTPS gateway with a dedicated gateway credential succeeds for primary and fallback.
    with langsmith_gateway(api_key=gateway_secret, base_url="https://gateway.example.com"):
        primary = get_chat_model(app_settings=cfg)
        assert isinstance(primary, ChatOpenAI)
        assert primary.openai_api_base == "https://gateway.example.com/openai/v1"
        assert primary.openai_api_key is not None
        assert primary.openai_api_key.get_secret_value() == gateway_secret

        fallback = get_fallback_chat_model(provider="gemini", app_settings=cfg)
        assert isinstance(fallback, ChatOpenAI)
        assert fallback.openai_api_base == "https://gateway.example.com/openai/v1"
        assert fallback.openai_api_key is not None
        assert fallback.openai_api_key.get_secret_value() == gateway_secret


def test_openai_chat_keyless_local_http_preserved_and_protected_under_langsmith_gateway(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_llm().logger, "disabled", False)

    gateway_secret = "local-http-gateway-secret-999"
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=None,
        openai_base_url="http://localhost:11434/v1",
        openai_chat_model="qwen2.5:7b",
        gemini_api_key="test-gemini-key",
        gemini_chat_model="gemini-3.5-flash",
        llm_fallback_enabled=True,
    )

    # Without a gateway context, keyless local http:// continues working for primary and fallback.
    local_primary = get_chat_model(app_settings=cfg)
    assert isinstance(local_primary, ChatOpenAI)
    assert local_primary.openai_api_base == "http://localhost:11434/v1"
    assert local_primary.openai_api_key is not None
    assert local_primary.openai_api_key.get_secret_value() == "local-http-no-auth"

    local_fallback = get_fallback_chat_model(provider="gemini", app_settings=cfg)
    assert isinstance(local_fallback, ChatOpenAI)
    assert local_fallback.openai_api_base == "http://localhost:11434/v1"
    assert local_fallback.openai_api_key is not None
    assert local_fallback.openai_api_key.get_secret_value() == "local-http-no-auth"

    # Gateway overriding the API key on the same local http:// base URL is rejected.
    with langsmith_gateway(api_key=gateway_secret, base_url="http://localhost:11434"):
        with pytest.raises(_llm().LLMConfigurationError, match="https://") as same_host_exc:
            get_chat_model(app_settings=cfg)
        assert gateway_secret not in str(same_host_exc.value)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
            assert get_fallback_chat_model(provider="gemini", app_settings=cfg) is None
        assert gateway_secret not in caplog.text

    # Gateway redirecting to a different local http:// host is rejected even with sentinel key.
    with langsmith_gateway(api_key="local-http-no-auth", base_url="http://127.0.0.1:8080"):
        with pytest.raises(_llm().LLMConfigurationError, match="https://"):
            get_chat_model(app_settings=cfg)
        assert get_fallback_chat_model(provider="gemini", app_settings=cfg) is None

    # Gateway redirecting to a remote http:// host is rejected without leaking the gateway secret.
    with langsmith_gateway(api_key=gateway_secret, base_url="http://gateway.example.com"):
        with pytest.raises(_llm().LLMConfigurationError, match="https://") as remote_http_exc:
            get_chat_model(app_settings=cfg)
        assert gateway_secret not in str(remote_http_exc.value)
        assert get_fallback_chat_model(provider="gemini", app_settings=cfg) is None

    # Valid HTTPS gateway with a dedicated credential still succeeds.
    with langsmith_gateway(api_key=gateway_secret, base_url="https://gateway.example.com"):
        gw_primary = get_chat_model(app_settings=cfg)
        assert isinstance(gw_primary, ChatOpenAI)
        assert gw_primary.openai_api_base == "https://gateway.example.com/openai/v1"
        assert gw_primary.openai_api_key is not None
        assert gw_primary.openai_api_key.get_secret_value() == gateway_secret


@pytest.mark.parametrize(
    ("bad_base_url", "secret_marker"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("https://gw-user:secret-openai-nfkc@example\u2100.com/v1", "secret-openai-nfkc"),
        ("https://gw-user:secret-openai-ipv6@[::1/v1", "secret-openai-ipv6"),
        ("https://gateway.example.com:secretport/v1", "secretport"),
        ("https://gateway.example.com:99999/v1", "99999"),
        ("http://cleartext.example.com/v1", "cleartext.example.com"),
        ("https://gw-user:secret-openai-pass@gateway.example.com/v1", "secret-openai-pass"),
        ("https://gateway.example.com/v1?token=secret-query", "secret-query"),
        ("https://gateway.example.com/v1?", None),
        ("https://gateway.example.com/v1#secret-frag", "secret-frag"),
        ("https://gateway.example.com/v1#", None),
    ],
)
@pytest.mark.parametrize("inside_running_loop", [False, True])
def test_openai_chat_endpoint_validation_redacts_errors_and_closes_sync_and_async_clients(
    monkeypatch: pytest.MonkeyPatch,
    bad_base_url: str | None,
    secret_marker: str | None,
    inside_running_loop: bool,
) -> None:
    sync_closed = False
    async_closed = False

    def _close_sync() -> None:
        nonlocal sync_closed
        sync_closed = True

    async def _close_async() -> None:
        nonlocal async_closed
        async_closed = True

    fake_model = SimpleNamespace(
        openai_api_base=bad_base_url,
        openai_api_key=SecretStr("dedicated-gw-key"),
        root_client=SimpleNamespace(close=_close_sync),
        root_async_client=SimpleNamespace(close=_close_async),
    )
    monkeypatch.setattr(_llm(), "ChatOpenAI", lambda **kwargs: fake_model)

    openai_secret = "direct-openai-secret-no-leak"
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_secret,
    )

    if inside_running_loop:

        async def _call_in_loop() -> None:
            with pytest.raises(_llm().LLMConfigurationError) as exc_info:
                get_chat_model(app_settings=cfg)
            assert exc_info.value.__cause__ is None
            message = str(exc_info.value)
            if secret_marker is not None:
                assert secret_marker not in message
            assert openai_secret not in message
            assert "NFKC" not in message
            await asyncio.sleep(0)

        asyncio.run(_call_in_loop())
    else:
        with pytest.raises(_llm().LLMConfigurationError) as exc_info:
            get_chat_model(app_settings=cfg)
        assert exc_info.value.__cause__ is None
        message = str(exc_info.value)
        if secret_marker is not None:
            assert secret_marker not in message
        assert openai_secret not in message
        assert "NFKC" not in message

    assert sync_closed is True
    assert async_closed is True


def test_openai_chat_endpoint_validation_still_raises_when_client_close_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sync_close_attempted = False
    async_close_attempted = False

    def _failing_sync_close() -> None:
        nonlocal sync_close_attempted
        sync_close_attempted = True
        raise RuntimeError("sync close boom")

    async def _failing_async_close() -> None:
        nonlocal async_close_attempted
        async_close_attempted = True
        raise RuntimeError("async close boom")

    fake_model = SimpleNamespace(
        openai_api_base="http://cleartext.example.com/v1",
        openai_api_key=SecretStr("dedicated-gw-key"),
        root_client=SimpleNamespace(close=_failing_sync_close),
        root_async_client=SimpleNamespace(close=_failing_async_close),
    )
    monkeypatch.setattr(_llm(), "ChatOpenAI", lambda **kwargs: fake_model)

    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
    )

    with pytest.raises(_llm().LLMConfigurationError, match="https://"):
        get_chat_model(app_settings=cfg)

    assert sync_close_attempted is True
    assert async_close_attempted is True


def test_ai_module_imports_offline_with_invalid_dotenv_and_env_vars(tmp_path: Path) -> None:
    secret_marker = "sk-invalid-dotenv-secret-should-not-leak"
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "LLM_TEMPERATURE=9.9",
                "EMBEDDING_DIM=-5",
                "OPENAI_BASE_URL=http://remote-invalid.example/v1",
                "LLM_PROVIDER=unsupported",
                f"OPENAI_API_KEY={secret_marker}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    repo_root = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ)
    env["LLM_TEMPERATURE"] = "9.9"
    env["EMBEDDING_DIM"] = "-5"
    env["OPENAI_BASE_URL"] = "http://remote-invalid.example/v1"
    env["LLM_PROVIDER"] = "unsupported"
    env["OPENAI_API_KEY"] = secret_marker
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else repo_root
    )

    code = (
        "from pydantic import ValidationError\n"
        "import app.core.config as cfg_mod\n"
        "import app.ai as ai_pkg\n"
        "import app.ai.llm as llm_mod\n"
        "assert cfg_mod.get_settings.cache_info().currsize == 0\n"
        "cfg = cfg_mod.Settings(\n"
        "    _env_file=None,\n"
        "    llm_provider='openai',\n"
        "    openai_api_key='explicit-test-key',\n"
        "    openai_base_url=None,\n"
        "    llm_temperature=None,\n"
        "    embedding_dim=1536,\n"
        ")\n"
        "model = ai_pkg.get_chat_model(app_settings=cfg)\n"
        "assert model.model_name == cfg.openai_chat_model\n"
        "assert cfg_mod.get_settings.cache_info().currsize == 0\n"
        "try:\n"
        "    _ = cfg_mod.settings.llm_provider\n"
        "except ValidationError as exc:\n"
        f"    assert {secret_marker!r} not in str(exc)\n"
        "else:\n"
        "    raise AssertionError('Expected ValidationError when accessing broken settings')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Offline import with invalid .env failed: {proc.stderr or proc.stdout}"
    )


@pytest.mark.parametrize("target", ["chat", "embeddings_v2", "embeddings_v1"])
@pytest.mark.parametrize("inside_running_loop", [False, True])
def test_gemini_vertex_replacement_closes_old_sync_and_async_transports(
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    inside_running_loop: bool,
) -> None:
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")

    llm_mod = _llm()
    initial_clients: list[Any] = []
    original_ensure = llm_mod._ensure_gemini_developer_api_client

    def _spy_ensure(gemini_model: Any, api_key: Any) -> None:
        initial_clients.append(gemini_model.client)
        original_ensure(gemini_model, api_key)

    monkeypatch.setattr(llm_mod, "_ensure_gemini_developer_api_client", _spy_ensure)

    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-developer-key",
        gemini_chat_model="gemini-3.5-flash",
        gemini_embedding_model=(
            "gemini-embedding-2-preview" if target != "embeddings_v1" else "gemini-embedding-001"
        ),
        embedding_dim=768,
    )

    def _build_target() -> Any:
        if target == "chat":
            return get_chat_model(app_settings=cfg)
        result = get_embeddings_model(app_settings=cfg)
        return getattr(result, "embeddings", result)

    if inside_running_loop:

        async def _run_in_loop() -> Any:
            built = _build_target()
            if llm_mod._PENDING_CLOSE_TASKS:
                await asyncio.gather(*list(llm_mod._PENDING_CLOSE_TASKS))
            return built

        built_model = asyncio.run(_run_in_loop())
    else:
        built_model = _build_target()

    assert len(initial_clients) == 1
    old_client = initial_clients[0]
    new_client = built_model.client
    assert old_client is not new_client
    assert old_client._api_client._httpx_client.is_closed is True
    assert old_client._api_client._async_httpx_client.is_closed is True
    assert new_client._api_client._httpx_client.is_closed is False
    assert new_client._api_client._async_httpx_client.is_closed is False
    assert not llm_mod._PENDING_CLOSE_TASKS

    llm_mod._close_gemini_client_safely(new_client)


@pytest.mark.parametrize("inside_running_loop", [False, True])
def test_gemini_vertex_replacement_init_error_closes_old_sync_and_async_transports(
    monkeypatch: pytest.MonkeyPatch,
    inside_running_loop: bool,
) -> None:
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")

    llm_mod = _llm()
    initial_clients: list[Any] = []
    original_ensure = llm_mod._ensure_gemini_developer_api_client

    def _spy_ensure(gemini_model: Any, api_key: Any) -> None:
        initial_clients.append(gemini_model.client)
        original_ensure(gemini_model, api_key)

    def _failing_genai_client(**kwargs: Any) -> Any:
        raise RuntimeError("replacement GenAIClient init failed")

    monkeypatch.setattr(llm_mod, "_ensure_gemini_developer_api_client", _spy_ensure)
    monkeypatch.setattr(llm_mod, "GenAIClient", _failing_genai_client)

    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-developer-key",
        gemini_chat_model="gemini-3.5-flash",
    )

    if inside_running_loop:

        async def _run_in_loop() -> None:
            with pytest.raises(RuntimeError, match="replacement GenAIClient init failed"):
                get_chat_model(app_settings=cfg)
            if llm_mod._PENDING_CLOSE_TASKS:
                await asyncio.gather(*list(llm_mod._PENDING_CLOSE_TASKS))

        asyncio.run(_run_in_loop())
    else:
        with pytest.raises(RuntimeError, match="replacement GenAIClient init failed"):
            get_chat_model(app_settings=cfg)

    assert len(initial_clients) == 1
    old_client = initial_clients[0]
    assert old_client._api_client._httpx_client.is_closed is True
    assert old_client._api_client._async_httpx_client.is_closed is True
    assert not llm_mod._PENDING_CLOSE_TASKS


@pytest.mark.parametrize("vertexai", [False, True])
@pytest.mark.parametrize("inside_running_loop", [False, True])
def test_gemini_rejection_paths_close_both_sync_and_async_clients(
    monkeypatch: pytest.MonkeyPatch,
    vertexai: bool,
    inside_running_loop: bool,
) -> None:
    llm_mod = _llm()
    sync_closed = False
    async_closed = False

    def _close_sync() -> None:
        nonlocal sync_closed
        sync_closed = True

    async def _close_async() -> None:
        nonlocal async_closed
        async_closed = True

    fake_client = SimpleNamespace(
        _api_client=SimpleNamespace(
            vertexai=vertexai,
            api_key="dedicated-gw-key",
            _http_options=SimpleNamespace(base_url="http://cleartext.example.com/"),
        ),
        close=_close_sync,
        aio=SimpleNamespace(aclose=_close_async),
    )
    fake_model = SimpleNamespace(
        client=fake_client,
        base_url="http://cleartext.example.com/",
        google_api_key="dedicated-gw-key",
    )
    monkeypatch.setattr(llm_mod, "ChatGoogleGenerativeAI", lambda **kwargs: fake_model)

    cfg = _make_settings(
        llm_provider="gemini",
        gemini_api_key="direct-gemini-secret-no-leak",
    )

    if inside_running_loop:

        async def _run_in_loop() -> None:
            with pytest.raises(llm_mod.LLMConfigurationError, match="https://"):
                get_chat_model(app_settings=cfg)
            if llm_mod._PENDING_CLOSE_TASKS:
                await asyncio.gather(*list(llm_mod._PENDING_CLOSE_TASKS))

        asyncio.run(_run_in_loop())
    else:
        with pytest.raises(llm_mod.LLMConfigurationError, match="https://"):
            get_chat_model(app_settings=cfg)

    assert sync_closed is True
    assert async_closed is True
    assert not llm_mod._PENDING_CLOSE_TASKS


@pytest.mark.parametrize("provider", ["gemini", "openai"])
@pytest.mark.parametrize("inside_running_loop", [False, True])
def test_client_close_errors_preserve_configuration_error_and_avoid_unretrieved_tasks(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    inside_running_loop: bool,
) -> None:
    llm_mod = _llm()
    sync_close_attempted = False
    async_close_attempted = False

    def _failing_sync_close() -> None:
        nonlocal sync_close_attempted
        sync_close_attempted = True
        raise RuntimeError("sync close boom")

    async def _failing_async_close() -> None:
        nonlocal async_close_attempted
        async_close_attempted = True
        raise RuntimeError("async close boom")

    if provider == "gemini":
        fake_gemini_model = SimpleNamespace(
            client=SimpleNamespace(
                _api_client=SimpleNamespace(
                    vertexai=False,
                    api_key="dedicated-gw-key",
                    _http_options=SimpleNamespace(base_url="http://cleartext.example.com/"),
                ),
                close=_failing_sync_close,
                aio=SimpleNamespace(aclose=_failing_async_close),
            ),
            base_url="http://cleartext.example.com/",
            google_api_key="dedicated-gw-key",
        )
        monkeypatch.setattr(llm_mod, "ChatGoogleGenerativeAI", lambda **kwargs: fake_gemini_model)
        cfg = _make_settings(llm_provider="gemini", gemini_api_key="test-gemini-key")
    else:
        fake_openai_model = SimpleNamespace(
            openai_api_base="http://cleartext.example.com/v1",
            openai_api_key=SecretStr("dedicated-gw-key"),
            root_client=SimpleNamespace(close=_failing_sync_close),
            root_async_client=SimpleNamespace(close=_failing_async_close),
        )
        monkeypatch.setattr(llm_mod, "ChatOpenAI", lambda **kwargs: fake_openai_model)
        cfg = _make_settings(llm_provider="openai", openai_api_key="test-openai-key")

    loop_errors: list[dict[str, Any]] = []

    if inside_running_loop:

        async def _run_in_loop() -> None:
            loop = asyncio.get_running_loop()
            loop.set_exception_handler(lambda _loop, context: loop_errors.append(context))
            with pytest.raises(llm_mod.LLMConfigurationError, match="https://"):
                get_chat_model(app_settings=cfg)
            if llm_mod._PENDING_CLOSE_TASKS:
                await asyncio.gather(
                    *list(llm_mod._PENDING_CLOSE_TASKS),
                    return_exceptions=True,
                )
            await asyncio.sleep(0)
            gc.collect()

        asyncio.run(_run_in_loop())
    else:
        with pytest.raises(llm_mod.LLMConfigurationError, match="https://"):
            get_chat_model(app_settings=cfg)

    assert sync_close_attempted is True
    assert async_close_attempted is True
    assert loop_errors == []
    assert not llm_mod._PENDING_CLOSE_TASKS


def test_gemini_close_handles_sync_exception_from_aio_aclose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm_mod = _llm()
    sync_closed = False
    aclose_attempted = False

    def _close_sync() -> None:
        nonlocal sync_closed
        sync_closed = True

    def _failing_sync_aclose() -> Any:
        nonlocal aclose_attempted
        aclose_attempted = True
        raise RuntimeError("aclose exploded synchronously")

    fake_model = SimpleNamespace(
        client=SimpleNamespace(
            _api_client=SimpleNamespace(
                vertexai=True,
                api_key="dedicated-gw-key",
                _http_options=SimpleNamespace(base_url="http://cleartext.example.com/"),
            ),
            close=_close_sync,
            aio=SimpleNamespace(aclose=_failing_sync_aclose),
        ),
        base_url="http://cleartext.example.com/",
        google_api_key="dedicated-gw-key",
    )
    monkeypatch.setattr(llm_mod, "ChatGoogleGenerativeAI", lambda **kwargs: fake_model)
    cfg = _make_settings(llm_provider="gemini", gemini_api_key="test-gemini-key")

    with pytest.raises(llm_mod.LLMConfigurationError, match="https://"):
        get_chat_model(app_settings=cfg)

    assert sync_closed is True
    assert aclose_attempted is True


@pytest.mark.parametrize("inside_running_loop", [False, True])
def test_openai_gateway_rejection_preserves_working_model_shared_transports(
    inside_running_loop: bool,
) -> None:
    llm_mod = _llm()
    openai_secret = "direct-openai-provider-key-for-shared-transport-test"
    gateway_secret = "dedicated-gateway-key-for-shared-transport-test"
    gateway_url = "https://shared-transport-gateway.example.com"
    cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_secret,
        openai_chat_model="gpt-4.1-mini",
    )

    def _exercise() -> tuple[ChatOpenAI, ChatOpenAI]:
        with langsmith_gateway(api_key=gateway_secret, base_url=gateway_url):
            first_model = get_chat_model(app_settings=cfg)
        assert isinstance(first_model, ChatOpenAI)
        assert first_model.root_client._client.is_closed is False
        assert first_model.root_async_client._client.is_closed is False

        # Second model fails key-scoping check on the exact same HTTPS gateway.
        with langsmith_gateway(api_key=openai_secret, base_url=gateway_url):
            with pytest.raises(
                llm_mod.LLMConfigurationError,
                match="Refusing to send OPENAI_API_KEY",
            ):
                get_chat_model(app_settings=cfg)

        # Cleartext HTTP gateway rejection also leaves the first model intact.
        with langsmith_gateway(api_key=gateway_secret, base_url="http://gateway.example.com"):
            with pytest.raises(llm_mod.LLMConfigurationError, match="https://"):
                get_chat_model(app_settings=cfg)

        assert first_model.root_client._client.is_closed is False
        assert first_model.root_async_client._client.is_closed is False

        # Subsequent model on the same gateway receives the still-open shared transport.
        with langsmith_gateway(api_key=gateway_secret, base_url=gateway_url):
            third_model = get_chat_model(app_settings=cfg)
        assert isinstance(third_model, ChatOpenAI)
        return first_model, third_model

    if inside_running_loop:

        async def _run_in_loop() -> tuple[ChatOpenAI, ChatOpenAI]:
            models = _exercise()
            if llm_mod._PENDING_CLOSE_TASKS:
                await asyncio.gather(*list(llm_mod._PENDING_CLOSE_TASKS))
            return models

        first_model, third_model = asyncio.run(_run_in_loop())
    else:
        first_model, third_model = _exercise()

    assert third_model.root_client._client is first_model.root_client._client
    assert first_model.root_client._client.is_closed is False
    assert first_model.root_async_client._client.is_closed is False
    assert third_model.root_client._client.is_closed is False
    assert third_model.root_async_client._client.is_closed is False


def test_gateway_security_prevalidates_before_sdk_client_construction(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm_mod = _llm()
    monkeypatch.setattr(llm_mod.logger, "disabled", False)

    def _fail_openai_ctor(**kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed for rejected gateway")

    def _fail_gemini_ctor(**kwargs: Any) -> Any:
        raise AssertionError(
            "ChatGoogleGenerativeAI should not be constructed for rejected gateway"
        )

    monkeypatch.setattr(llm_mod, "ChatOpenAI", _fail_openai_ctor)
    monkeypatch.setattr(llm_mod, "ChatGoogleGenerativeAI", _fail_gemini_ctor)

    openai_secret = "direct-openai-prevalidate-secret"
    gemini_secret = "direct-gemini-prevalidate-secret"
    gateway_secret = "dedicated-prevalidate-gateway-secret"

    openai_cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=openai_secret,
        openai_chat_model="gpt-4.1-mini",
        gemini_api_key=gemini_secret,
        gemini_chat_model="gemini-3.5-flash",
        llm_fallback_enabled=True,
    )
    local_http_cfg = _make_settings(
        llm_provider="openai",
        openai_api_key=None,
        openai_base_url="http://localhost:11434/v1",
        openai_chat_model="qwen2.5:7b",
        gemini_api_key=gemini_secret,
        llm_fallback_enabled=True,
    )
    gemini_cfg = _make_settings(
        llm_provider="gemini",
        openai_api_key=openai_secret,
        gemini_api_key=gemini_secret,
        gemini_chat_model="gemini-3.5-flash",
        llm_fallback_enabled=True,
    )

    invalid_openai_gateways = (
        ("http://gateway.example.com", gateway_secret, "https://"),
        ("http://localhost:11434", gateway_secret, "https://"),
        ("https://gateway.example.com", openai_secret, "Refusing to send OPENAI_API_KEY"),
        ("https://user:pass@gateway.example.com", gateway_secret, "https://"),
        ("https://gateway.example.com?token=abc", gateway_secret, "https://"),
        ("https://gateway.example.com#frag", gateway_secret, "https://"),
    )
    for gw_url, gw_key, expected_pattern in invalid_openai_gateways:
        with langsmith_gateway(api_key=gw_key, base_url=gw_url):
            with pytest.raises(llm_mod.LLMConfigurationError, match=expected_pattern):
                get_chat_model(app_settings=openai_cfg)
            with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
                assert get_fallback_chat_model(provider="gemini", app_settings=openai_cfg) is None

    # Keyless local http:// overridden by gateway key also fails before ChatOpenAI construction.
    with langsmith_gateway(api_key=gateway_secret, base_url="http://localhost:11434"):
        with pytest.raises(llm_mod.LLMConfigurationError, match="https://"):
            get_chat_model(app_settings=local_http_cfg)
        assert get_fallback_chat_model(provider="gemini", app_settings=local_http_cfg) is None

    invalid_gemini_gateways = (
        ("http://gateway.example.com", gateway_secret, "https://"),
        ("https://gateway.example.com", gemini_secret, "Refusing to send GEMINI_API_KEY"),
        ("https://user:pass@gateway.example.com", gateway_secret, "https://"),
        ("https://gateway.example.com?token=abc", gateway_secret, "https://"),
        ("https://gateway.example.com#frag", gateway_secret, "https://"),
    )
    for gw_url, gw_key, expected_pattern in invalid_gemini_gateways:
        with langsmith_gateway(api_key=gw_key, base_url=gw_url):
            with pytest.raises(llm_mod.LLMConfigurationError, match=expected_pattern):
                get_chat_model(app_settings=gemini_cfg)
            with caplog.at_level(logging.WARNING, logger="app.ai.llm"):
                assert get_fallback_chat_model(provider="openai", app_settings=gemini_cfg) is None


@pytest.mark.parametrize("inside_running_loop", [False, True])
def test_openai_endpoint_security_preserves_shared_transports_and_closes_owned_transports(
    monkeypatch: pytest.MonkeyPatch,
    inside_running_loop: bool,
) -> None:
    llm_mod = _llm()
    gateway_url = "https://ownership-check-gateway.example.com/openai/v1"
    provider_secret = "direct-openai-ownership-secret"

    # Part A: Shared default cached sync transport is never closed on post-init rejection.
    working_model = ChatOpenAI(
        model="gpt-4.1-mini",
        api_key=SecretStr("dedicated-gw-key"),
        base_url=gateway_url,
    )
    rejected_shared_model = ChatOpenAI(
        model="gpt-4.1-mini",
        api_key=SecretStr(provider_secret),
        base_url=gateway_url,
    )
    assert working_model.http_client is None
    assert rejected_shared_model.http_client is None
    assert working_model.root_client._client is rejected_shared_model.root_client._client

    # Part B: Explicitly owned http_client and http_async_client are closed on rejection.
    owned_sync = httpx.Client()
    owned_async = httpx.AsyncClient()
    rejected_owned_model = ChatOpenAI(
        model="gpt-4.1-mini",
        api_key=SecretStr(provider_secret),
        base_url=gateway_url,
        http_client=owned_sync,
        http_async_client=owned_async,
    )

    # Part C: Proxied transports constructed by ChatOpenAI via OPENAI_PROXY are owned and closed.
    monkeypatch.setenv("OPENAI_PROXY", "http://localhost:8080")
    rejected_proxied_model = ChatOpenAI(
        model="gpt-4.1-mini",
        api_key=SecretStr(provider_secret),
        base_url=gateway_url,
    )
    assert rejected_proxied_model.http_client is not None
    assert rejected_proxied_model.http_async_client is not None

    def _run_rejections() -> None:
        for model in (rejected_shared_model, rejected_owned_model, rejected_proxied_model):
            with pytest.raises(
                llm_mod.LLMConfigurationError,
                match="Refusing to send OPENAI_API_KEY",
            ):
                llm_mod._ensure_openai_chat_endpoint_security(
                    model,
                    expected_base_url="https://api.openai.com/v1",
                    is_keyless_local_http=False,
                    provider_api_key=provider_secret,
                )

    if inside_running_loop:

        async def _run_in_loop() -> None:
            _run_rejections()
            if llm_mod._PENDING_CLOSE_TASKS:
                await asyncio.gather(*list(llm_mod._PENDING_CLOSE_TASKS))

        asyncio.run(_run_in_loop())
    else:
        _run_rejections()

    # Shared transport stayed open.
    assert working_model.root_client._client.is_closed is False
    assert rejected_shared_model.root_client._client.is_closed is False
    # Explicitly owned transports were closed.
    assert owned_sync.is_closed is True
    assert owned_async.is_closed is True
    # Proxied owned transports were closed.
    assert rejected_proxied_model.http_client.is_closed is True
    assert rejected_proxied_model.http_async_client.is_closed is True
    assert not llm_mod._PENDING_CLOSE_TASKS


def test_with_provider_structured_output_uses_function_calling_for_custom_openai_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import BaseModel

    from app.ai.llm import get_chat_model, with_provider_structured_output
    from app.core.config import Settings

    class _SampleSchema(BaseModel):
        label: str

    ollama_settings = Settings(
        llm_provider="openai",
        openai_api_key=None,
        openai_base_url="http://localhost:11434/v1",
        openai_chat_model="qwen3.5:4b",
    )
    ollama_model = get_chat_model(app_settings=ollama_settings)
    recorded_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def _fake_with_structured_output(
        self: ChatOpenAI,
        *args: object,
        **kwargs: object,
    ) -> object:
        recorded_calls.append((args, kwargs))
        return "structured-runnable"

    monkeypatch.setattr(ChatOpenAI, "with_structured_output", _fake_with_structured_output)

    result = with_provider_structured_output(ollama_model, _SampleSchema)

    assert result == "structured-runnable"
    assert recorded_calls == [((_SampleSchema,), {"method": "function_calling"})]


def test_with_provider_structured_output_keeps_default_method_for_canonical_openai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import BaseModel

    from app.ai.llm import get_chat_model, with_provider_structured_output
    from app.core.config import Settings

    class _SampleSchema(BaseModel):
        label: str

    openai_settings = Settings(
        llm_provider="openai",
        openai_api_key="test-openai-key",
        openai_base_url=None,
        openai_chat_model="gpt-6-luna",
    )
    openai_model = get_chat_model(app_settings=openai_settings)
    recorded_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def _fake_with_structured_output(
        self: ChatOpenAI,
        *args: object,
        **kwargs: object,
    ) -> object:
        recorded_calls.append((args, kwargs))
        return "structured-runnable"

    monkeypatch.setattr(ChatOpenAI, "with_structured_output", _fake_with_structured_output)

    result = with_provider_structured_output(openai_model, _SampleSchema)

    assert result == "structured-runnable"
    assert recorded_calls == [((_SampleSchema,), {})]


def test_get_chat_model_passes_openai_reasoning_effort_when_configured() -> None:
    from app.ai.llm import get_chat_model
    from app.core.config import Settings

    ollama_settings = Settings(
        llm_provider="openai",
        openai_api_key=None,
        openai_base_url="http://localhost:11434/v1",
        openai_chat_model="qwen3.5:4b",
        openai_reasoning_effort="none",
    )
    model = get_chat_model(app_settings=ollama_settings)

    assert isinstance(model, ChatOpenAI)
    assert model.reasoning_effort == "none"

    default_settings = Settings(
        llm_provider="openai",
        openai_api_key=None,
        openai_base_url="http://localhost:11434/v1",
        openai_chat_model="qwen3.5:4b",
        openai_reasoning_effort="   ",
    )
    default_model = get_chat_model(app_settings=default_settings)

    assert isinstance(default_model, ChatOpenAI)
    assert default_model.reasoning_effort is None
