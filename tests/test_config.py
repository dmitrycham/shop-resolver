import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import app.core.config as config_module
from app.core.config import Settings, get_settings

CONFIG_ENV_KEYS = (
    "APP_ENV",
    "DATABASE_URL",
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
    "SIMILARITY_THRESHOLD",
    "SUMMARY_TRIGGER_MESSAGES",
    "SUMMARY_TRIGGER_TOKENS",
    "SUMMARY_KEEP_MESSAGES",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
)


def _clear_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in CONFIG_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_settings_defaults_without_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_config_env(monkeypatch)

    cfg = Settings(_env_file=None)

    assert cfg.app_env == "development"
    assert cfg.database_url is None
    assert cfg.llm_provider == "openai"
    assert cfg.openai_api_key is None
    assert cfg.openai_base_url is None
    assert cfg.openai_chat_model == "gpt-6-luna"
    assert cfg.openai_embedding_model == "text-embedding-3-small"
    assert cfg.openai_embedding_send_dimensions is None
    assert cfg.gemini_api_key is None
    assert cfg.gemini_chat_model == "gemini-3.5-flash"
    assert cfg.gemini_embedding_model == "gemini-embedding-2-preview"
    assert cfg.llm_temperature is None
    assert cfg.llm_fallback_enabled is True
    assert cfg.embedding_dim == 1536
    assert cfg.similarity_threshold == 0.75
    assert cfg.summary_trigger_messages == 12
    assert cfg.summary_trigger_tokens == 3000
    assert cfg.summary_keep_messages == 6
    assert cfg.langfuse_public_key is None
    assert cfg.langfuse_secret_key is None
    assert cfg.langfuse_host is None


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@db:5432/shop")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-placeholder")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example.com/v1")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
    monkeypatch.setenv("OPENAI_EMBEDDING_SEND_DIMENSIONS", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-placeholder")
    monkeypatch.setenv("GEMINI_CHAT_MODEL", "gemini-2.0-flash")
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
    monkeypatch.setenv("EMBEDDING_DIM", "768")
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.85")
    monkeypatch.setenv("SUMMARY_TRIGGER_MESSAGES", "20")
    monkeypatch.setenv("SUMMARY_TRIGGER_TOKENS", "4500")
    monkeypatch.setenv("SUMMARY_KEEP_MESSAGES", "8")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "test-lf-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "test-lf-secret")
    monkeypatch.setenv("LANGFUSE_HOST", "https://langfuse.example.com")

    cfg = Settings(_env_file=None)

    assert cfg.app_env == "production"
    assert cfg.database_url == "postgresql+psycopg://u:p@db:5432/shop"
    assert cfg.llm_provider == "gemini"
    assert cfg.openai_api_key == "test-openai-placeholder"
    assert cfg.openai_base_url == "https://gateway.example.com/v1"
    assert cfg.openai_chat_model == "gpt-4.1-mini"
    assert cfg.openai_embedding_model == "text-embedding-3-large"
    assert cfg.openai_embedding_send_dimensions is True
    assert cfg.gemini_api_key == "test-gemini-placeholder"
    assert cfg.gemini_chat_model == "gemini-2.0-flash"
    assert cfg.gemini_embedding_model == "gemini-embedding-001"
    assert cfg.llm_temperature == 0.7
    assert cfg.llm_fallback_enabled is False
    assert cfg.embedding_dim == 768
    assert cfg.similarity_threshold == 0.85
    assert cfg.summary_trigger_messages == 20
    assert cfg.summary_trigger_tokens == 4500
    assert cfg.summary_keep_messages == 8
    assert cfg.langfuse_public_key == "test-lf-public"
    assert cfg.langfuse_secret_key == "test-lf-secret"
    assert cfg.langfuse_host == "https://langfuse.example.com"


def test_settings_repr_hides_sensitive_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_config_env(monkeypatch)
    sensitive_values = {
        "DATABASE_URL": "postgresql+psycopg://user:hidden-db-pass@localhost:5432/shop",
        "OPENAI_API_KEY": "hidden-openai-key-value",
        "OPENAI_BASE_URL": "https://internal-gateway.example.com/v1",
        "GEMINI_API_KEY": "hidden-gemini-key-value",
        "LANGFUSE_SECRET_KEY": "hidden-langfuse-secret-value",
    }
    for key, value in sensitive_values.items():
        monkeypatch.setenv(key, value)

    cfg = Settings(_env_file=None)
    rendered = repr(cfg)

    for field_name in (
        "database_url",
        "openai_api_key",
        "openai_base_url",
        "gemini_api_key",
        "langfuse_secret_key",
    ):
        assert field_name not in rendered
    for secret_value in sensitive_values.values():
        assert secret_value not in rendered
    assert "app_env='development'" in rendered


@pytest.mark.parametrize("invalid_dim", [0, -1, -1536])
def test_settings_invalid_embedding_dim_raises(
    monkeypatch: pytest.MonkeyPatch,
    invalid_dim: int,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("EMBEDDING_DIM", str(invalid_dim))

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("invalid_threshold", [-0.01, -1.0, 1.01, 2.5])
def test_settings_invalid_similarity_threshold_raises(
    monkeypatch: pytest.MonkeyPatch,
    invalid_threshold: float,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("SIMILARITY_THRESHOLD", str(invalid_threshold))

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("valid_threshold", [0.0, 1.0])
def test_settings_similarity_threshold_boundary_values(
    monkeypatch: pytest.MonkeyPatch,
    valid_threshold: float,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("SIMILARITY_THRESHOLD", str(valid_threshold))

    cfg = Settings(_env_file=None)

    assert cfg.similarity_threshold == valid_threshold


def test_settings_ignores_unknown_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("UNRELATED_CUSTOM_VAR", "ignored-value")

    cfg = Settings(_env_file=None)

    assert not hasattr(cfg, "unrelated_custom_var")


def test_get_settings_returns_cached_instance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    try:
        first = get_settings()
        second = get_settings()

        assert first is second
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize(
    ("raw_provider", "expected"),
    [
        (" OpenAI ", "openai"),
        ("OPENAI", "openai"),
        ("GEMINI", "gemini"),
        ("\tGeMiNi\n", "gemini"),
    ],
)
def test_settings_normalizes_llm_provider(
    monkeypatch: pytest.MonkeyPatch,
    raw_provider: str,
    expected: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", raw_provider)

    cfg = Settings(_env_file=None)

    assert cfg.llm_provider == expected


@pytest.mark.parametrize("invalid_provider", ["", "   ", "anthropic", "bedrock", "openai-gpt"])
def test_settings_invalid_llm_provider_raises(
    monkeypatch: pytest.MonkeyPatch,
    invalid_provider: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", invalid_provider)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    ("env_var", "attr_name"),
    [
        ("OPENAI_CHAT_MODEL", "openai_chat_model"),
        ("OPENAI_EMBEDDING_MODEL", "openai_embedding_model"),
        ("GEMINI_CHAT_MODEL", "gemini_chat_model"),
        ("GEMINI_EMBEDDING_MODEL", "gemini_embedding_model"),
    ],
)
def test_settings_strips_model_names(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    attr_name: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv(env_var, "  custom-model-v1  ")

    cfg = Settings(_env_file=None)

    assert getattr(cfg, attr_name) == "custom-model-v1"


@pytest.mark.parametrize(
    "env_var",
    [
        "OPENAI_CHAT_MODEL",
        "OPENAI_EMBEDDING_MODEL",
        "GEMINI_CHAT_MODEL",
        "GEMINI_EMBEDDING_MODEL",
    ],
)
@pytest.mark.parametrize("blank_value", ["", "   ", "\t\n"])
def test_settings_blank_model_name_raises(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    blank_value: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv(env_var, blank_value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    "invalid_temperature",
    ["-0.1", "-1.0", "2.01", "2.1", "3.0", "nan", "NaN", "inf", "-inf", "Infinity"],
)
def test_settings_invalid_llm_temperature_raises(
    monkeypatch: pytest.MonkeyPatch,
    invalid_temperature: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("LLM_TEMPERATURE", invalid_temperature)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("valid_temperature", [0.0, 2.0])
def test_settings_llm_temperature_boundary_values(
    monkeypatch: pytest.MonkeyPatch,
    valid_temperature: float,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("LLM_TEMPERATURE", str(valid_temperature))

    cfg = Settings(_env_file=None)

    assert cfg.llm_temperature == valid_temperature


def test_settings_llm_temperature_allows_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_config_env(monkeypatch)

    cfg = Settings(_env_file=None, llm_temperature=None)

    assert cfg.llm_temperature is None


@pytest.mark.parametrize("blank_value", ["", "   ", "\t\n"])
def test_settings_llm_temperature_blank_normalizes_to_none(
    monkeypatch: pytest.MonkeyPatch,
    blank_value: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("LLM_TEMPERATURE", blank_value)

    cfg = Settings(_env_file=None)

    assert cfg.llm_temperature is None


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("true", True),
        ("false", False),
        ("  true  ", True),
        ("  FALSE  ", False),
        ("1", True),
        ("0", False),
    ],
)
def test_settings_openai_embedding_send_dimensions_parses_booleans(
    monkeypatch: pytest.MonkeyPatch,
    raw_value: str,
    expected: bool,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("OPENAI_EMBEDDING_SEND_DIMENSIONS", raw_value)

    cfg = Settings(_env_file=None)

    assert cfg.openai_embedding_send_dimensions is expected


@pytest.mark.parametrize("blank_value", ["", "   ", "\t\n"])
def test_settings_openai_embedding_send_dimensions_blank_normalizes_to_none(
    monkeypatch: pytest.MonkeyPatch,
    blank_value: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("OPENAI_EMBEDDING_SEND_DIMENSIONS", blank_value)

    cfg = Settings(_env_file=None)

    assert cfg.openai_embedding_send_dimensions is None


@pytest.mark.parametrize("invalid_value", ["auto", "maybe", "2"])
def test_settings_invalid_openai_embedding_send_dimensions_raises(
    monkeypatch: pytest.MonkeyPatch,
    invalid_value: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("OPENAI_EMBEDDING_SEND_DIMENSIONS", invalid_value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("http://localhost:11434/v1", "http://localhost:11434/v1"),
        ("http://LOCALHOST:11434/v1", "http://LOCALHOST:11434/v1"),
        ("http://host.docker.internal:11434/v1", "http://host.docker.internal:11434/v1"),
        ("http://HOST.DOCKER.INTERNAL:8000/v1", "http://HOST.DOCKER.INTERNAL:8000/v1"),
        ("  https://api.example.com/v1  ", "https://api.example.com/v1"),
        ("https://gateway.example/v1", "https://gateway.example/v1"),
        ("https://api.openai.com/v1", "https://api.openai.com/v1"),
        ("HTTPS://llm-gateway.example/v1", "HTTPS://llm-gateway.example/v1"),
        ("https://localhost:11434/v1", "https://localhost:11434/v1"),
        ("HTTP://127.0.0.1:8080/v1", "HTTP://127.0.0.1:8080/v1"),
        ("http://127.0.0.2:11434/v1", "http://127.0.0.2:11434/v1"),
        ("http://[::1]:11434/v1", "http://[::1]:11434/v1"),
    ],
)
def test_settings_openai_base_url_accepts_valid_https_and_loopback_http_urls(
    monkeypatch: pytest.MonkeyPatch,
    raw_url: str,
    expected: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("OPENAI_BASE_URL", raw_url)

    cfg = Settings(_env_file=None)

    assert cfg.openai_base_url == expected


@pytest.mark.parametrize(
    "remote_http_url",
    [
        "http://llm-gateway.example/v1",
        "http://api.openai.com/v1",
        "HTTP://llm-gateway.example/v1",
        "http://10.0.0.5:8080/v1",
        "http://192.168.1.10:11434/v1",
        "http://0.0.0.0:11434/v1",
        "http://[2001:db8::1]:8080/v1",
        "http://localhost.example.com/v1",
        "http://localhost@evil.example/v1",
        "http://host.docker.internal.example.com/v1",
        "http://host.docker.internal@evil.example/v1",
    ],
)
def test_settings_openai_base_url_rejects_non_loopback_http_urls(
    monkeypatch: pytest.MonkeyPatch,
    remote_http_url: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("OPENAI_BASE_URL", remote_http_url)

    with pytest.raises(ValidationError, match="https://"):
        Settings(_env_file=None)


@pytest.mark.parametrize("blank_url", ["", "   ", "\t\n"])
def test_settings_openai_base_url_blank_normalizes_to_none(
    monkeypatch: pytest.MonkeyPatch,
    blank_url: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("OPENAI_BASE_URL", blank_url)

    cfg = Settings(_env_file=None)

    assert cfg.openai_base_url is None


@pytest.mark.parametrize(
    "invalid_url",
    [
        "ftp://localhost:11434/v1",
        "ws://localhost:11434/v1",
        "not-a-url",
        "localhost:11434/v1",
        "http://",
        "https:///v1",
        "http://:11434/v1",
        "http://localhost:invalid/v1",
        "http://localhost:99999/v1",
        "https://api.example.com:notaport/v1",
    ],
)
def test_settings_invalid_openai_base_url_raises(
    monkeypatch: pytest.MonkeyPatch,
    invalid_url: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("OPENAI_BASE_URL", invalid_url)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    ("url_with_query_or_fragment", "secret_marker"),
    [
        ("https://gateway.example/v1?region=us", "region=us"),
        ("https://gateway.example/v1?api-version=2024-06-01", "2024-06-01"),
        ("https://gateway.example/v1?api_key=secret-query-token-123", "secret-query-token-123"),
        ("https://gateway.example/v1?", None),
        ("https://gateway.example/v1#section", "section"),
        ("https://gateway.example/v1#", None),
        ("https://gateway.example/v1?region=us#section", "region=us"),
        ("https://api.openai.com/v1?region=us", "region=us"),
        ("https://api.openai.com/v1#section-anchor", "section-anchor"),
        ("http://localhost:11434/v1?foo=bar", "foo=bar"),
        ("http://localhost:11434/v1#local-anchor-999", "local-anchor-999"),
        ("http://127.0.0.1:8080/v1?token=local-secret-456", "local-secret-456"),
    ],
)
def test_settings_openai_base_url_rejects_query_params_and_fragments(
    monkeypatch: pytest.MonkeyPatch,
    url_with_query_or_fragment: str,
    secret_marker: str | None,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("OPENAI_BASE_URL", url_with_query_or_fragment)

    with pytest.raises(ValidationError, match="query parameters or fragments") as exc_info:
        Settings(_env_file=None)

    rendered = str(exc_info.value)
    assert "input_value" not in rendered
    if secret_marker is not None:
        assert secret_marker not in rendered


def test_settings_loads_env_example_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_config_env(monkeypatch)
    env_example = Path(__file__).resolve().parent.parent / ".env.example"

    cfg = Settings(_env_file=env_example)

    assert cfg.llm_provider == "openai"
    assert cfg.openai_base_url is None
    assert cfg.openai_chat_model == "gpt-6-luna"
    assert cfg.openai_embedding_model == "text-embedding-3-small"
    assert cfg.openai_embedding_send_dimensions is None
    assert cfg.gemini_api_key == ""
    assert cfg.gemini_chat_model == "gemini-3.5-flash"
    assert cfg.gemini_embedding_model == "gemini-embedding-2-preview"
    assert cfg.llm_temperature is None
    assert cfg.llm_fallback_enabled is True
    assert cfg.embedding_dim == 1536
    assert cfg.summary_trigger_messages == 12
    assert cfg.summary_trigger_tokens == 3000
    assert cfg.summary_keep_messages == 6


@pytest.mark.parametrize(
    ("url_with_credentials", "credential_marker"),
    [
        ("https://gw-user:gw-secret-pass@gateway.example.com/v1", "gw-secret-pass"),
        ("https://gw-user@gateway.example.com/v1", "gw-user"),
        ("https://:gw-secret-only@gateway.example.com/v1", "gw-secret-only"),
        ("https://gw-user:@gateway.example.com/v1", "gw-user"),
        ("https://gw-user:gw-openai-pass@api.openai.com/v1", "gw-openai-pass"),
        ("http://local-user:local-secret-pass@localhost:11434/v1", "local-secret-pass"),
        ("http://local-user@localhost:11434/v1", "local-user"),
        ("http://local-user:local-secret-pass@127.0.0.1:8080/v1", "local-secret-pass"),
        (
            "http://docker-user:docker-secret-pass@host.docker.internal:11434/v1",
            "docker-secret-pass",
        ),
    ],
)
def test_settings_openai_base_url_rejects_embedded_credentials(
    monkeypatch: pytest.MonkeyPatch,
    url_with_credentials: str,
    credential_marker: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("OPENAI_BASE_URL", url_with_credentials)

    with pytest.raises(ValidationError, match="embedded credentials") as exc_info:
        Settings(_env_file=None)

    rendered = str(exc_info.value)
    assert credential_marker not in rendered
    assert "input_value" not in rendered


@pytest.mark.parametrize(
    "http_url",
    [
        "http://localhost:11434/v1",
        "HTTP://127.0.0.1:8080/v1",
        "http://[::1]:11434/v1",
        "http://host.docker.internal:11434/v1",
    ],
)
@pytest.mark.parametrize(
    "api_key",
    [
        "sk-proj-fake-secret-value-12345",
        "sk-live-secret-999",
        "  SK-UPPER-SECRET-VALUE  ",
        "ollama",
        "local-dev-key",
        "gw-live-bearer-token-98765",
        "  padded-gateway-token  ",
    ],
)
def test_settings_rejects_any_openai_api_key_over_cleartext_http(
    monkeypatch: pytest.MonkeyPatch,
    http_url: str,
    api_key: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("OPENAI_BASE_URL", http_url)
    monkeypatch.setenv("OPENAI_API_KEY", api_key)

    with pytest.raises(ValidationError, match="https://") as exc_info:
        Settings(_env_file=None)

    rendered = str(exc_info.value)
    assert api_key.strip() not in rendered
    assert "input_value" not in rendered


@pytest.mark.parametrize(
    "http_url",
    [
        "http://localhost:11434/v1",
        "HTTP://127.0.0.1:8080/v1",
        "http://[::1]:11434/v1",
        "http://host.docker.internal:11434/v1",
    ],
)
@pytest.mark.parametrize("blank_key", [None, "", "   ", "\t\n"])
def test_settings_allows_unset_or_blank_key_over_local_http(
    monkeypatch: pytest.MonkeyPatch,
    http_url: str,
    blank_key: str | None,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("OPENAI_BASE_URL", http_url)
    if blank_key is not None:
        monkeypatch.setenv("OPENAI_API_KEY", blank_key)

    cfg = Settings(_env_file=None)

    assert cfg.openai_base_url == http_url
    assert cfg.openai_api_key == blank_key


@pytest.mark.parametrize(
    "base_url",
    [
        None,
        "https://api.openai.com/v1",
        "https://gateway.example.com/v1",
        "https://localhost:11434/v1",
        "https://host.docker.internal:8443/v1",
    ],
)
def test_settings_allows_openai_secret_key_over_https_or_default(
    monkeypatch: pytest.MonkeyPatch,
    base_url: str | None,
) -> None:
    _clear_config_env(monkeypatch)
    if base_url is not None:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-fake-https-key")

    cfg = Settings(_env_file=None)

    assert cfg.openai_base_url == base_url
    assert cfg.openai_api_key == "sk-proj-fake-https-key"


def test_settings_validation_error_hides_input_values_and_secrets_on_model_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_config_env(monkeypatch)
    secrets = {
        "OPENAI_API_KEY": "sk-proj-hidden-model-error-secret-123",
        "GEMINI_API_KEY": "gemini-hidden-model-error-secret-456",
        "DATABASE_URL": "postgresql+psycopg://user:db-hidden-pass-789@localhost:5432/shop",
        "LANGFUSE_SECRET_KEY": "sk-lf-hidden-model-error-secret-012",
    }
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    for env_var, value in secrets.items():
        monkeypatch.setenv(env_var, value)

    with pytest.raises(ValidationError, match="https://") as exc_info:
        Settings(_env_file=None)

    rendered = str(exc_info.value)
    assert "input_value" not in rendered
    assert "input_type" not in rendered
    for secret in secrets.values():
        assert secret not in rendered


@pytest.mark.parametrize(
    ("env_var", "invalid_value"),
    [
        ("OPENAI_BASE_URL", "http://remote-gateway.example.com/v1"),
        ("LLM_TEMPERATURE", "9.9"),
        ("LLM_PROVIDER", "unsupported-provider"),
        ("EMBEDDING_DIM", "-42"),
    ],
)
def test_settings_validation_error_hides_input_values_and_secrets_on_field_error(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    invalid_value: str,
) -> None:
    _clear_config_env(monkeypatch)
    openai_secret = "sk-proj-hidden-field-error-secret-111"
    gemini_secret = "gemini-hidden-field-error-secret-222"
    monkeypatch.setenv("OPENAI_API_KEY", openai_secret)
    monkeypatch.setenv("GEMINI_API_KEY", gemini_secret)
    monkeypatch.setenv(env_var, invalid_value)

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)

    rendered = str(exc_info.value)
    assert "input_value" not in rendered
    assert "input_type" not in rendered
    assert invalid_value not in rendered
    assert openai_secret not in rendered
    assert gemini_secret not in rendered


@pytest.mark.parametrize(
    ("field_name", "invalid_payload", "secret_marker"),
    [
        ("openai_api_key", ["sk-proj-secret-in-invalid-type"], "sk-proj-secret-in-invalid-type"),
        (
            "openai_base_url",
            ["https://user:secret-url-pass@gateway.example.com/v1"],
            "secret-url-pass",
        ),
        ("gemini_api_key", ["AIza-secret-in-invalid-type"], "AIza-secret-in-invalid-type"),
        (
            "database_url",
            {"dsn": "postgresql+psycopg://u:secret-db-pass@localhost/shop"},
            "secret-db-pass",
        ),
        (
            "langfuse_secret_key",
            ["sk-lf-secret-in-invalid-type"],
            "sk-lf-secret-in-invalid-type",
        ),
    ],
)
def test_settings_validation_error_hides_secret_field_invalid_input(
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    invalid_payload: Any,
    secret_marker: str,
) -> None:
    _clear_config_env(monkeypatch)
    kwargs: dict[str, Any] = {field_name: invalid_payload}

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None, **kwargs)

    rendered = str(exc_info.value)
    assert "input_value" not in rendered
    assert "input_type" not in rendered
    assert secret_marker not in rendered


@pytest.mark.parametrize(
    ("malformed_url", "sensitive_markers", "expected_pattern"),
    [
        (
            "https://gw-user:super-secret-nfkc-pass@example\u2100.com/v1",
            ("gw-user", "super-secret-nfkc-pass", "example\u2100.com"),
            "valid https:// URL",
        ),
        (
            "http://local-user:local-secret-nfkc-pass@localhost\u2100:11434/v1",
            ("local-user", "local-secret-nfkc-pass", "localhost\u2100"),
            "valid https:// URL",
        ),
        (
            "https://gw-user:super-secret-ipv6-pass@[::1/v1",
            ("gw-user", "super-secret-ipv6-pass"),
            "valid https:// URL",
        ),
        (
            "https://gateway.example.com:secretporttoken/v1",
            ("secretporttoken", "gateway.example.com"),
            "valid port number",
        ),
        (
            "https://gateway.example.com:99999/v1",
            ("99999", "gateway.example.com"),
            "valid port number",
        ),
        (
            "http://localhost:secretlocalport/v1",
            ("secretlocalport",),
            "valid port number",
        ),
    ],
)
def test_settings_openai_base_url_redacts_url_parser_and_port_errors(
    monkeypatch: pytest.MonkeyPatch,
    malformed_url: str,
    sensitive_markers: tuple[str, ...],
    expected_pattern: str,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("OPENAI_BASE_URL", malformed_url)

    with pytest.raises(ValidationError, match=expected_pattern) as exc_info:
        Settings(_env_file=None)

    rendered = str(exc_info.value)
    assert "input_value" not in rendered
    assert "NFKC" not in rendered
    assert "Invalid IPv6" not in rendered
    for marker in sensitive_markers:
        assert marker not in rendered
    for error in exc_info.value.errors(include_input=False):
        error_text = str(error)
        for marker in sensitive_markers:
            assert marker not in error_text
        ctx = error.get("ctx")
        if isinstance(ctx, dict) and isinstance(ctx.get("error"), BaseException):
            assert ctx["error"].__cause__ is None


def test_config_import_defers_settings_instantiation_with_invalid_env_file(
    tmp_path: Path,
) -> None:
    dotenv_marker = "dotenv-placeholder-value"
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "LLM_TEMPERATURE=9.9",
                "EMBEDDING_DIM=-5",
                "OPENAI_BASE_URL=http://remote-invalid.example/v1",
                f"OPENAI_API_KEY={dotenv_marker}",
                "LLM_PROVIDER=unsupported",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    repo_root = str(Path(__file__).resolve().parent.parent)
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() not in {var.upper() for var in CONFIG_ENV_KEYS}
    }
    env["LLM_TEMPERATURE"] = "9.9"
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else repo_root
    )

    code = (
        "from pydantic import ValidationError\n"
        "import app.core.config as cfg_mod\n"
        "assert cfg_mod.get_settings.cache_info().currsize == 0\n"
        "isolated = cfg_mod.Settings(_env_file=None, llm_temperature=None)\n"
        "assert isolated.llm_provider == 'openai'\n"
        "try:\n"
        "    _ = cfg_mod.settings.llm_provider\n"
        "except ValidationError as exc:\n"
        f"    assert {dotenv_marker!r} not in str(exc)\n"
        "else:\n"
        "    raise AssertionError('Expected ValidationError on first settings attribute access')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr or proc.stdout}"


def test_lazy_settings_proxy_delegates_attributes_repr_dir_eq_and_cache_clear(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-lazy-proxy-hidden-secret")
    get_settings.cache_clear()
    try:
        assert get_settings.cache_info().currsize == 0
        assert config_module.settings.llm_provider == "gemini"
        assert get_settings.cache_info().currsize == 1

        real_settings = get_settings()
        assert config_module.settings == real_settings
        assert config_module.settings == config_module.settings
        assert (config_module.settings == object()) is False
        assert dir(config_module.settings) == dir(real_settings)

        rendered = repr(config_module.settings)
        assert rendered == repr(real_settings)
        assert "sk-lazy-proxy-hidden-secret" not in rendered

        config_module.settings.app_env = "staging"
        assert real_settings.app_env == "staging"

        # delattr delegates to the underlying instance; clearing cache restores clean Settings.
        config_module.settings.__dict__["custom_temp_attr"] = "temp"
        delattr(config_module.settings, "custom_temp_attr")
        assert not hasattr(real_settings, "custom_temp_attr")

        monkeypatch.setenv("LLM_PROVIDER", "openai")
        get_settings.cache_clear()
        assert config_module.settings.llm_provider == "openai"
    finally:
        get_settings.cache_clear()
