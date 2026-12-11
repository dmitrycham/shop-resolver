import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings

CONFIG_ENV_KEYS = (
    "APP_ENV",
    "DATABASE_URL",
    "LLM_PROVIDER",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "EMBEDDING_DIM",
    "SIMILARITY_THRESHOLD",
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
    assert cfg.gemini_api_key is None
    assert cfg.embedding_dim == 1536
    assert cfg.similarity_threshold == 0.75
    assert cfg.langfuse_public_key is None
    assert cfg.langfuse_secret_key is None
    assert cfg.langfuse_host is None


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_config_env(monkeypatch)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@db:5432/shop")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-placeholder")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-placeholder")
    monkeypatch.setenv("EMBEDDING_DIM", "768")
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.85")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "test-lf-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "test-lf-secret")
    monkeypatch.setenv("LANGFUSE_HOST", "https://langfuse.example.com")

    cfg = Settings(_env_file=None)

    assert cfg.app_env == "production"
    assert cfg.database_url == "postgresql+psycopg://u:p@db:5432/shop"
    assert cfg.llm_provider == "gemini"
    assert cfg.openai_api_key == "test-openai-placeholder"
    assert cfg.gemini_api_key == "test-gemini-placeholder"
    assert cfg.embedding_dim == 768
    assert cfg.similarity_threshold == 0.85
    assert cfg.langfuse_public_key == "test-lf-public"
    assert cfg.langfuse_secret_key == "test-lf-secret"
    assert cfg.langfuse_host == "https://langfuse.example.com"


def test_settings_repr_hides_sensitive_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_config_env(monkeypatch)
    sensitive_values = {
        "DATABASE_URL": "postgresql+psycopg://user:hidden-db-pass@localhost:5432/shop",
        "OPENAI_API_KEY": "hidden-openai-key-value",
        "GEMINI_API_KEY": "hidden-gemini-key-value",
        "LANGFUSE_SECRET_KEY": "hidden-langfuse-secret-value",
    }
    for key, value in sensitive_values.items():
        monkeypatch.setenv(key, value)

    cfg = Settings(_env_file=None)
    rendered = repr(cfg)

    for field_name in ("database_url", "openai_api_key", "gemini_api_key", "langfuse_secret_key"):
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


def test_get_settings_returns_cached_instance() -> None:
    first = get_settings()
    second = get_settings()

    assert first is second
