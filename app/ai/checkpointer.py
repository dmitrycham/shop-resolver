import logging
from threading import RLock
from typing import Any, cast

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

from app.core.config import settings

logger = logging.getLogger(__name__)

__all__ = [
    "CheckpointerConfigurationError",
    "CheckpointerError",
    "CheckpointerStorageError",
    "DEFAULT_CHECKPOINTER_CONNECT_TIMEOUT_SECONDS",
    "DEFAULT_CHECKPOINTER_POOL_MAX_SIZE",
    "DEFAULT_CHECKPOINTER_POOL_MIN_SIZE",
    "DEFAULT_CHECKPOINTER_POOL_OPEN_TIMEOUT_SECONDS",
    "build_pool_connection_kwargs",
    "close_checkpointer",
    "get_checkpointer",
    "initialize_checkpointer",
    "normalize_postgres_conninfo",
]

DEFAULT_CHECKPOINTER_CONNECT_TIMEOUT_SECONDS = 5
DEFAULT_CHECKPOINTER_POOL_MIN_SIZE = 1
DEFAULT_CHECKPOINTER_POOL_MAX_SIZE = 10
DEFAULT_CHECKPOINTER_POOL_OPEN_TIMEOUT_SECONDS = 5.0

_ALLOWED_POSTGRES_SCHEMES = frozenset(
    {
        "postgresql",
        "postgres",
        "postgresql+psycopg",
        "postgres+psycopg",
    }
)


class CheckpointerError(RuntimeError):
    """Base exception for conversation checkpointer lifecycle and configuration errors."""


class CheckpointerConfigurationError(CheckpointerError):
    """Raised when DATABASE_URL is missing, unsupported, or malformed for PostgresSaver."""


class CheckpointerStorageError(CheckpointerError):
    """Raised when PostgreSQL checkpointer connection pooling or schema setup fails."""


_lock = RLock()
_pool: ConnectionPool[Connection[DictRow]] | None = None
_checkpointer: PostgresSaver | None = None
_cached_conninfo: str | None = None


def normalize_postgres_conninfo(database_url: str | None) -> str:
    """Normalize a PostgreSQL SQLAlchemy or libpq URI into a psycopg-compatible conninfo URI."""
    if not isinstance(database_url, str) or not database_url.strip():
        raise CheckpointerConfigurationError("DATABASE_URL is not configured.")

    raw = database_url.strip()
    if "://" not in raw:
        raise CheckpointerConfigurationError(
            "DATABASE_URL is not a valid PostgreSQL connection URI."
        )

    scheme, rest = raw.split("://", 1)
    if scheme.lower() not in _ALLOWED_POSTGRES_SCHEMES:
        raise CheckpointerConfigurationError(
            "DATABASE_URL must use a PostgreSQL psycopg scheme "
            "(postgresql:// or postgresql+psycopg://)."
        )

    conninfo = f"postgresql://{rest}"
    try:
        parsed = conninfo_to_dict(conninfo)
    except psycopg.ProgrammingError:
        raise CheckpointerConfigurationError(
            "DATABASE_URL is not a valid PostgreSQL connection URI."
        ) from None

    dbname = parsed.get("dbname")
    host = parsed.get("host")
    has_dbname = isinstance(dbname, str) and bool(dbname.strip())
    has_host = isinstance(host, str) and bool(host.strip())
    if not parsed or (not has_dbname and not has_host):
        raise CheckpointerConfigurationError(
            "DATABASE_URL is not a valid PostgreSQL connection URI."
        )

    raw_port = parsed.get("port")
    if raw_port is not None and raw_port != "":
        for token in str(raw_port).split(","):
            stripped_token = token.strip()
            if not stripped_token or not stripped_token.isascii() or not stripped_token.isdigit():
                raise CheckpointerConfigurationError(
                    "DATABASE_URL contains an invalid PostgreSQL port."
                )
            port_number = int(stripped_token)
            if port_number < 1 or port_number > 65535:
                raise CheckpointerConfigurationError(
                    "DATABASE_URL contains an invalid PostgreSQL port."
                )

    return conninfo


def build_pool_connection_kwargs(conninfo: str) -> dict[str, Any]:
    """Build psycopg connection kwargs required for pooled PostgresSaver operations."""
    try:
        parsed = conninfo_to_dict(conninfo)
    except psycopg.ProgrammingError:
        raise CheckpointerConfigurationError(
            "DATABASE_URL is not a valid PostgreSQL connection URI."
        ) from None

    kwargs: dict[str, Any] = {
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
    }
    connect_timeout = parsed.get("connect_timeout")
    if connect_timeout is None or not str(connect_timeout).strip():
        kwargs["connect_timeout"] = DEFAULT_CHECKPOINTER_CONNECT_TIMEOUT_SECONDS
    return kwargs


def _safe_close_pool(pool: ConnectionPool[Connection[DictRow]]) -> None:
    """Close a psycopg connection pool while suppressing and sanitizing driver errors."""
    try:
        pool.close()
    except (psycopg.Error, OSError) as exc:
        logger.warning("PostgresSaver pool close failed (%s)", type(exc).__name__)


def get_checkpointer() -> PostgresSaver:
    """Return a lazily initialized, pooled PostgresSaver and ensure checkpoint tables exist."""
    global _pool, _checkpointer, _cached_conninfo

    with _lock:
        conninfo = normalize_postgres_conninfo(settings.database_url)
        if (
            _checkpointer is not None
            and _pool is not None
            and not _pool.closed
            and _cached_conninfo == conninfo
        ):
            return _checkpointer

        connection_kwargs = build_pool_connection_kwargs(conninfo)
        new_pool = cast(
            ConnectionPool[Connection[DictRow]],
            ConnectionPool(
                conninfo=conninfo,
                min_size=DEFAULT_CHECKPOINTER_POOL_MIN_SIZE,
                max_size=DEFAULT_CHECKPOINTER_POOL_MAX_SIZE,
                kwargs=connection_kwargs,
                open=False,
            ),
        )
        try:
            new_pool.open(wait=True, timeout=DEFAULT_CHECKPOINTER_POOL_OPEN_TIMEOUT_SECONDS)
            new_saver = PostgresSaver(new_pool)
            new_saver.setup()
        except (psycopg.Error, PoolTimeout, OSError) as exc:
            _safe_close_pool(new_pool)
            logger.warning("PostgresSaver initialization failed (%s)", type(exc).__name__)
            raise CheckpointerStorageError(
                "Conversation checkpointer storage is unavailable."
            ) from None
        except Exception:
            _safe_close_pool(new_pool)
            raise

        if _pool is not None:
            _safe_close_pool(_pool)

        _pool = new_pool
        _checkpointer = new_saver
        _cached_conninfo = conninfo
        return new_saver


def initialize_checkpointer(*, strict: bool = False) -> PostgresSaver | None:
    """Initialize the pooled PostgresSaver on startup, optionally tolerating offline mode."""
    raw_url = settings.database_url
    if not strict and (not isinstance(raw_url, str) or not raw_url.strip()):
        return None

    try:
        return get_checkpointer()
    except CheckpointerError as exc:
        if strict:
            raise
        logger.warning("PostgresSaver startup initialization skipped (%s)", type(exc).__name__)
        return None


def close_checkpointer() -> None:
    """Close the active PostgresSaver connection pool and reset cached checkpointer state."""
    global _pool, _checkpointer, _cached_conninfo

    with _lock:
        old_pool = _pool
        _pool = None
        _checkpointer = None
        _cached_conninfo = None

    if old_pool is not None:
        _safe_close_pool(old_pool)
