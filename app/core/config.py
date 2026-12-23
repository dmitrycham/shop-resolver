import ipaddress
from functools import lru_cache
from typing import Any, Literal, Self, cast
from urllib.parse import urlparse

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _is_allowed_http_host(hostname: str) -> bool:
    normalized = hostname.lower()
    if normalized in {"localhost", "host.docker.internal"}:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


class Settings(BaseSettings):
    """Application runtime configuration loaded from environment and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    app_env: str = "development"
    database_url: str | None = Field(default=None, repr=False)
    llm_provider: Literal["openai", "gemini"] = "openai"
    openai_api_key: str | None = Field(default=None, repr=False)
    openai_base_url: str | None = Field(default=None, repr=False)
    openai_chat_model: str = "gpt-6-luna"
    openai_reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = (
        None
    )
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_send_dimensions: bool | None = None
    gemini_api_key: str | None = Field(default=None, repr=False)
    gemini_chat_model: str = "gemini-3.5-flash"
    gemini_embedding_model: str = "gemini-embedding-2-preview"
    llm_temperature: float | None = Field(default=None, ge=0.0, le=2.0, allow_inf_nan=False)
    llm_fallback_enabled: bool = True
    embedding_dim: int = Field(default=1536, gt=0)
    similarity_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    summary_trigger_messages: int = Field(default=12, ge=2)
    summary_trigger_tokens: int = Field(default=3000, ge=200)
    summary_keep_messages: int = Field(default=6, ge=2)
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = Field(default=None, repr=False)
    langfuse_host: str | None = None

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_llm_provider(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("openai_reasoning_effort", mode="before")
    @classmethod
    def _normalize_openai_reasoning_effort(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip().lower()
            return None if not stripped else stripped
        return value

    @field_validator("openai_embedding_send_dimensions", "llm_temperature", mode="before")
    @classmethod
    def _normalize_blank_optional_values(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return None if not stripped else stripped
        return value

    @field_validator("openai_base_url", mode="before")
    @classmethod
    def _validate_openai_base_url(cls, value: object) -> object:
        if value is None or not isinstance(value, str):
            return value
        normalized = value.strip()
        if not normalized:
            return None
        try:
            parsed = urlparse(normalized)
        except ValueError:
            raise ValueError(
                "OPENAI_BASE_URL must be a valid https:// URL (or http:// for loopback hosts "
                "and host.docker.internal) with a non-empty host"
            ) from None
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
            raise ValueError(
                "OPENAI_BASE_URL must be a valid https:// URL (or http:// for loopback hosts "
                "and host.docker.internal) with a non-empty host"
            )
        if parsed.username is not None or parsed.password is not None:
            raise ValueError(
                "OPENAI_BASE_URL must not contain embedded credentials (username/password); "
                "configure authentication via OPENAI_API_KEY with https:// instead"
            )
        try:
            _ = parsed.port
        except ValueError:
            raise ValueError(
                "OPENAI_BASE_URL must contain a valid port number between 0 and 65535"
            ) from None
        if parsed.scheme == "http" and not _is_allowed_http_host(parsed.hostname):
            raise ValueError(
                "OPENAI_BASE_URL must use https:// for remote hosts "
                "(http:// is only allowed for localhost/loopback addresses "
                "and host.docker.internal)"
            )
        if parsed.query or parsed.fragment or "?" in normalized or "#" in normalized:
            raise ValueError("OPENAI_BASE_URL must not contain query parameters or fragments")
        return normalized

    @field_validator(
        "openai_chat_model",
        "openai_embedding_model",
        "gemini_chat_model",
        "gemini_embedding_model",
    )
    @classmethod
    def _validate_non_empty_model_name(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Model name must not be empty")
        return normalized

    @model_validator(mode="after")
    def _reject_openai_secret_over_cleartext_http(self) -> Self:
        if self.openai_base_url is None or self.openai_api_key is None:
            return self
        parsed = urlparse(self.openai_base_url)
        if parsed.scheme.lower() == "http" and self.openai_api_key.strip():
            raise ValueError(
                "OPENAI_BASE_URL must use https:// when OPENAI_API_KEY is configured; "
                "leave OPENAI_API_KEY unset for unauthenticated local http:// servers"
            )
        return self

    @model_validator(mode="after")
    def _validate_summary_thresholds(self) -> Self:
        if self.summary_keep_messages >= self.summary_trigger_messages:
            raise ValueError("SUMMARY_KEEP_MESSAGES must be smaller than SUMMARY_TRIGGER_MESSAGES")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings instance."""
    return Settings()


class _LazySettings:
    """Lazy proxy deferring Settings() instantiation until first attribute access."""

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        return getattr(get_settings(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(get_settings(), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(get_settings(), name)

    def __dir__(self) -> list[str]:
        return dir(get_settings())

    def __repr__(self) -> str:
        return repr(get_settings())

    def __eq__(self, other: object) -> bool:
        target = get_settings()
        if isinstance(other, _LazySettings):
            return True
        return bool(target == other)


settings: Settings = cast(Settings, _LazySettings())
