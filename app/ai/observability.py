import hashlib
import inspect
import logging
import math
import threading
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, cast
from urllib.parse import urlparse

from langchain_core.callbacks import BaseCallbackHandler

from app.core.config import Settings, _is_allowed_http_host, settings

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_LANGFUSE_HOST",
    "LANGFUSE_APP_TAG",
    "build_langfuse_runnable_config",
    "create_langfuse_callback_handler",
    "create_langfuse_trace_id",
    "flush_langfuse",
    "get_langfuse_client",
    "initialize_langfuse",
    "is_langfuse_configured",
    "normalize_langfuse_host",
    "record_langfuse_score",
    "shutdown_langfuse",
]

DEFAULT_LANGFUSE_HOST = "https://cloud.langfuse.com"
LANGFUSE_APP_TAG = "shop-resolver"

_INVALID_LANGFUSE_HOST_ERROR = (
    "LANGFUSE_HOST must be a valid https:// URL (or http:// for localhost/loopback hosts) "
    "without embedded credentials, query parameters, or fragments."
)

_lock = threading.Lock()
_client: Any | None = None
_client_config_key: tuple[str, str, str] | None = None


def _strip_optional(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _callable_parameter_names(target: Any) -> set[str]:
    try:
        return set(inspect.signature(target).parameters)
    except (TypeError, ValueError):
        return set()


def _callable_accepts_var_keyword(target: Any) -> bool:
    try:
        return any(
            param.kind is inspect.Parameter.VAR_KEYWORD
            for param in inspect.signature(target).parameters.values()
        )
    except (TypeError, ValueError):
        return False


def create_langfuse_trace_id(*, seed: str | None = None) -> str:
    """Generate a 32-character lowercase hex Langfuse trace identifier."""
    normalized_seed = _strip_optional(seed)
    if normalized_seed is not None:
        return hashlib.sha256(normalized_seed.encode("utf-8")).digest()[:16].hex()
    return uuid.uuid4().hex


def is_langfuse_configured(app_settings: Settings | None = None) -> bool:
    """Return True when both Langfuse public and secret keys are configured."""
    cfg = app_settings if app_settings is not None else settings
    return bool(
        _strip_optional(cfg.langfuse_public_key) and _strip_optional(cfg.langfuse_secret_key)
    )


def normalize_langfuse_host(host: str | None) -> str:
    """Validate and normalize ``LANGFUSE_HOST`` without echoing sensitive input on error."""
    if host is None:
        return DEFAULT_LANGFUSE_HOST
    normalized = host.strip()
    if not normalized:
        return DEFAULT_LANGFUSE_HOST

    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in normalized):
        raise ValueError(_INVALID_LANGFUSE_HOST_ERROR)

    try:
        parsed = urlparse(normalized)
    except ValueError:
        raise ValueError(_INVALID_LANGFUSE_HOST_ERROR) from None

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise ValueError(_INVALID_LANGFUSE_HOST_ERROR)

    if parsed.username is not None or parsed.password is not None:
        raise ValueError(_INVALID_LANGFUSE_HOST_ERROR)

    try:
        _ = parsed.port
    except ValueError:
        raise ValueError(_INVALID_LANGFUSE_HOST_ERROR) from None

    if parsed.query or parsed.fragment or "?" in normalized or "#" in normalized:
        raise ValueError(_INVALID_LANGFUSE_HOST_ERROR)

    if scheme == "http" and not _is_allowed_http_host(parsed.hostname):
        raise ValueError(_INVALID_LANGFUSE_HOST_ERROR)

    return normalized


def _build_langfuse_client(*, public_key: str, secret_key: str, host: str) -> Any:
    from langfuse import Langfuse

    langfuse_cls: Any = Langfuse
    params = _callable_parameter_names(langfuse_cls)
    host_kwarg: dict[str, str] = {"base_url": host} if "base_url" in params else {"host": host}
    return langfuse_cls(public_key=public_key, secret_key=secret_key, **host_kwarg)


def _build_callback_handler(
    *,
    public_key: str,
    trace_id: str | None = None,
) -> BaseCallbackHandler:
    from langfuse.langchain import CallbackHandler

    handler_cls: Any = CallbackHandler
    params = _callable_parameter_names(handler_cls)
    kwargs: dict[str, Any] = {}
    if "public_key" in params:
        kwargs["public_key"] = public_key
    if trace_id is not None and "trace_context" in params:
        kwargs["trace_context"] = {"trace_id": trace_id}
    return cast(BaseCallbackHandler, handler_cls(**kwargs))


def _shutdown_client_best_effort(client: Any) -> None:
    shutdown_fn = getattr(client, "shutdown", None)
    if callable(shutdown_fn):
        try:
            shutdown_fn()
        except Exception as exc:
            logger.warning("Langfuse shutdown failed (%s)", type(exc).__name__)
        return

    flush_fn = getattr(client, "flush", None)
    if callable(flush_fn):
        try:
            flush_fn()
        except Exception as exc:
            logger.warning("Langfuse shutdown failed (%s)", type(exc).__name__)


def initialize_langfuse(app_settings: Settings | None = None) -> Any | None:
    """Initialize and cache the singleton Langfuse client when configured."""
    global _client, _client_config_key

    cfg = app_settings if app_settings is not None else settings
    if not is_langfuse_configured(cfg):
        return None

    public_key = _strip_optional(cfg.langfuse_public_key)
    secret_key = _strip_optional(cfg.langfuse_secret_key)
    if public_key is None or secret_key is None:
        return None

    try:
        host = normalize_langfuse_host(cfg.langfuse_host)
    except ValueError:
        logger.warning("Skipping Langfuse observability due to invalid LANGFUSE_HOST configuration")
        return None

    config_key = (public_key, secret_key, host)
    previous_client: Any | None = None

    with _lock:
        if _client is not None and _client_config_key == config_key:
            return _client
        if _client is not None:
            previous_client = _client
            _client = None
            _client_config_key = None

        if previous_client is not None:
            _shutdown_client_best_effort(previous_client)

        try:
            new_client = _build_langfuse_client(
                public_key=public_key,
                secret_key=secret_key,
                host=host,
            )
        except Exception as exc:
            logger.warning(
                "Langfuse initialization failed (%s); continuing without tracing",
                type(exc).__name__,
            )
            return None

        _client = new_client
        _client_config_key = config_key
        return _client


def get_langfuse_client(app_settings: Settings | None = None) -> Any | None:
    """Return the active Langfuse client, initializing lazily when configured."""
    if app_settings is None:
        if is_langfuse_configured(settings):
            return initialize_langfuse(app_settings=settings)
        with _lock:
            return _client
    return initialize_langfuse(app_settings=app_settings)


def flush_langfuse() -> None:
    """Best-effort flush of pending Langfuse trace events."""
    with _lock:
        client = _client
    if client is None:
        return

    flush_fn = getattr(client, "flush", None)
    if callable(flush_fn):
        try:
            flush_fn()
        except Exception as exc:
            logger.warning("Langfuse flush failed (%s)", type(exc).__name__)


def shutdown_langfuse() -> None:
    """Best-effort shutdown and cleanup of the singleton Langfuse client."""
    global _client, _client_config_key

    with _lock:
        client = _client
        _client = None
        _client_config_key = None

    if client is None:
        return

    _shutdown_client_best_effort(client)


def create_langfuse_callback_handler(
    app_settings: Settings | None = None,
    *,
    trace_id: str | None = None,
) -> BaseCallbackHandler | None:
    """Create a per-turn LangChain Langfuse callback handler when configured."""
    cfg = app_settings if app_settings is not None else settings
    if not is_langfuse_configured(cfg):
        return None

    client = initialize_langfuse(app_settings=cfg)
    if client is None:
        return None

    public_key = _strip_optional(cfg.langfuse_public_key)
    if public_key is None:
        return None

    normalized_trace_id = _strip_optional(trace_id)
    try:
        return _build_callback_handler(public_key=public_key, trace_id=normalized_trace_id)
    except Exception as exc:
        logger.warning("Langfuse callback handler creation failed (%s)", type(exc).__name__)
        return None


def build_langfuse_runnable_config(
    *,
    thread_id: str,
    customer_id: str,
    trace_id: str | None = None,
    extra_tags: Sequence[str] = (),
    app_settings: Settings | None = None,
) -> dict[str, Any]:
    """Build LangChain RunnableConfig callbacks and Langfuse trace metadata for one turn."""
    cfg = app_settings if app_settings is not None else settings
    handler = create_langfuse_callback_handler(app_settings=cfg, trace_id=trace_id)
    if handler is None:
        return {}

    tags = [LANGFUSE_APP_TAG]
    env_tag = _strip_optional(cfg.app_env)
    if env_tag is not None and env_tag not in tags:
        tags.append(env_tag)
    for raw_tag in extra_tags:
        if isinstance(raw_tag, str):
            normalized_tag = _strip_optional(raw_tag)
            if normalized_tag is not None and normalized_tag not in tags:
                tags.append(normalized_tag)

    return {
        "callbacks": [handler],
        "metadata": {
            "langfuse_session_id": thread_id.strip(),
            "langfuse_user_id": customer_id.strip(),
            "langfuse_tags": tags,
        },
    }


def record_langfuse_score(
    *,
    trace_id: str,
    name: str,
    value: float,
    comment: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    app_settings: Settings | None = None,
) -> bool:
    """Record a numeric evaluation score on a Langfuse trace (fail-open, no-op if unconfigured)."""
    if not isinstance(trace_id, str) or not trace_id.strip():
        raise ValueError("trace_id must be a non-blank string.")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-blank string.")
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("value must be a finite number.")
    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise ValueError("value must be a finite number.")

    normalized_trace_id = trace_id.strip()
    normalized_name = name.strip()

    cfg = app_settings if app_settings is not None else settings
    if not is_langfuse_configured(cfg):
        return False

    client = get_langfuse_client(app_settings=cfg)
    if client is None:
        return False

    create_score_fn = getattr(client, "create_score", None)
    score_fn = getattr(client, "score", None)
    target_fn = (
        create_score_fn if callable(create_score_fn) else score_fn if callable(score_fn) else None
    )
    if target_fn is None:
        logger.warning("Langfuse client does not support score recording")
        return False

    candidate_kwargs: dict[str, Any] = {
        "trace_id": normalized_trace_id,
        "name": normalized_name,
        "value": numeric_value,
        "data_type": "NUMERIC",
    }
    normalized_comment = _strip_optional(comment)
    if normalized_comment is not None:
        candidate_kwargs["comment"] = normalized_comment
    if metadata is not None:
        candidate_kwargs["metadata"] = dict(metadata)

    params = _callable_parameter_names(target_fn)
    if params and not _callable_accepts_var_keyword(target_fn):
        call_kwargs = {key: val for key, val in candidate_kwargs.items() if key in params}
    else:
        call_kwargs = candidate_kwargs

    try:
        target_fn(**call_kwargs)
    except Exception as exc:
        logger.warning("Langfuse score recording failed (%s)", type(exc).__name__)
        return False
    return True
