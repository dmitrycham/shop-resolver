import ast
import inspect
import logging
import tomllib
from collections.abc import Callable, Generator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Barrier
from typing import Any, Self
from uuid import uuid4

import psycopg
import pytest
from fastapi.routing import APIRoute, iter_route_contexts
from fastapi.testclient import TestClient
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ChatMessage,
    FunctionMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from psycopg.rows import dict_row
from psycopg_pool import PoolTimeout
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

import app.ai as ai_package
from app.ai import checkpointer as checkpointer_module
from app.ai.checkpointer import (
    DEFAULT_CHECKPOINTER_CONNECT_TIMEOUT_SECONDS,
    DEFAULT_CHECKPOINTER_POOL_MAX_SIZE,
    DEFAULT_CHECKPOINTER_POOL_MIN_SIZE,
    DEFAULT_CHECKPOINTER_POOL_OPEN_TIMEOUT_SECONDS,
    CheckpointerConfigurationError,
    CheckpointerError,
    CheckpointerStorageError,
    build_pool_connection_kwargs,
    close_checkpointer,
    get_checkpointer,
    initialize_checkpointer,
    normalize_postgres_conninfo,
)
from app.api.dependencies import get_conversation_history_service, get_ticket_service
from app.api.v1 import chat as chat_api
from app.core.config import settings
from app.db.session import SessionLocal, dispose_engine
from app.main import create_app
from app.repositories.ticket import DEFAULT_TICKETS_LIMIT, TicketRecord
from app.schemas.chat import ConversationMessage, MessageRole
from app.services import chat as chat_service_module
from app.services.chat import (
    MAX_THREAD_ID_LENGTH,
    ConversationHistoryService,
    ConversationStorageError,
    extract_conversation_messages,
    validate_thread_id,
)
from app.services.ticket import TicketService

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _reset_runtime_state(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    # Earlier Alembic tests call fileConfig() with disable_existing_loggers=True.
    monkeypatch.setattr(checkpointer_module.logger, "disabled", False)
    monkeypatch.setattr(chat_service_module.logger, "disabled", False)
    close_checkpointer()
    dispose_engine()
    yield
    close_checkpointer()
    dispose_engine()


# ---------------------------------------------------------------------------
# Offline Fakes & Helpers
# ---------------------------------------------------------------------------


class _FakePool:
    """Offline ConnectionPool double tracking open/close lifecycle calls."""

    def __init__(
        self,
        *,
        conninfo: str,
        min_size: int,
        max_size: int,
        kwargs: dict[str, Any],
        open: bool,
        open_error: Exception | None = None,
        close_error: Exception | None = None,
    ) -> None:
        self.conninfo = conninfo
        self.min_size = min_size
        self.max_size = max_size
        self.kwargs = kwargs
        self.init_open = open
        self.closed = not open
        self.open_calls: list[dict[str, Any]] = []
        self.close_calls = 0
        self._open_error = open_error
        self._close_error = close_error

    def open(self, *, wait: bool = False, timeout: float = 30.0) -> None:
        self.open_calls.append({"wait": wait, "timeout": timeout})
        if self._open_error is not None:
            raise self._open_error
        self.closed = False

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True
        if self._close_error is not None:
            raise self._close_error


class _FakeConnectionPoolFactory:
    """Subscriptable callable double matching psycopg_pool.ConnectionPool runtime generics."""

    def __init__(self, builder: Callable[..., _FakePool]) -> None:
        self._builder = builder

    def __getitem__(self, _item: Any) -> Self:
        return self

    def __call__(self, **kwargs: Any) -> _FakePool:
        return self._builder(**kwargs)


class _FakePostgresSaver:
    """Offline PostgresSaver double tracking setup() invocations."""

    def __init__(self, pool: Any, *, setup_error: Exception | None = None) -> None:
        self.pool = pool
        self.setup_calls = 0
        self._setup_error = setup_error

    def setup(self) -> None:
        self.setup_calls += 1
        if self._setup_error is not None:
            raise self._setup_error


@dataclass(frozen=True)
class _FakeCheckpointTuple:
    checkpoint: Any


class _StubCheckpointer:
    """Deterministic CheckpointerProtocol stub for unit testing ConversationHistoryService."""

    def __init__(
        self,
        *,
        tuple_result: Any = None,
        error: Exception | None = None,
    ) -> None:
        self._tuple_result = tuple_result
        self._error = error
        self.configs: list[RunnableConfig] = []

    def get_tuple(self, config: RunnableConfig) -> Any:
        self.configs.append(config)
        if self._error is not None:
            raise self._error
        return self._tuple_result


class _StubTicketRepository:
    """Minimal offline ticket repository double for lifespan coexistence tests."""

    def create(
        self,
        *,
        thread_id: str,
        customer_id: str,
        category: str,
        summary: str,
        order_number: str | None = None,
        status: str = "open",
    ) -> TicketRecord:
        raise NotImplementedError

    def get_by_code(self, ticket_code: str) -> TicketRecord | None:
        raise NotImplementedError

    def list_tickets(
        self,
        *,
        customer_id: str | None = None,
        limit: int = DEFAULT_TICKETS_LIMIT,
        offset: int = 0,
    ) -> list[TicketRecord]:
        return []


# ---------------------------------------------------------------------------
# 1. Dependency Declarations & Public Exports
# ---------------------------------------------------------------------------


def test_pyproject_declares_langgraph_checkpointer_dependencies() -> None:
    with (REPO_ROOT / "pyproject.toml").open("rb") as fh:
        data = tomllib.load(fh)

    dependencies: list[str] = data["project"]["dependencies"]
    assert "langgraph>=1.0" in dependencies
    assert "langgraph-checkpoint-postgres>=3.0" in dependencies
    assert "psycopg-pool>=3.2" in dependencies


def test_app_ai_package_reexports_checkpointer_public_symbols() -> None:
    expected = {
        "CheckpointerConfigurationError",
        "CheckpointerError",
        "CheckpointerStorageError",
        "close_checkpointer",
        "get_checkpointer",
        "initialize_checkpointer",
        "normalize_postgres_conninfo",
    }
    assert expected.issubset(set(ai_package.__all__))
    for name in expected:
        assert getattr(ai_package, name) is getattr(checkpointer_module, name)


# ---------------------------------------------------------------------------
# 2. Conninfo Normalization & Pool Connection Kwargs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_url", "expected_conninfo"),
    [
        (
            "postgresql+psycopg://user:p%40ss@localhost:5434/shop_resolver?sslmode=disable",
            "postgresql://user:p%40ss@localhost:5434/shop_resolver?sslmode=disable",
        ),
        (
            "postgres+psycopg://user:p%40ss@db.internal:5432/shop_resolver",
            "postgresql://user:p%40ss@db.internal:5432/shop_resolver",
        ),
        (
            "postgres://shop:secret@127.0.0.1:5432/shop_resolver",
            "postgresql://shop:secret@127.0.0.1:5432/shop_resolver",
        ),
        (
            "postgresql://shop:secret@localhost:5432/shop_resolver",
            "postgresql://shop:secret@localhost:5432/shop_resolver",
        ),
        (
            "  POSTGRESQL+PSYCOPG://user:p%40ss@localhost:5434/shop_resolver?connect_timeout=9  ",
            "postgresql://user:p%40ss@localhost:5434/shop_resolver?connect_timeout=9",
        ),
        (
            "Postgres://user@localhost/shop_resolver",
            "postgresql://user@localhost/shop_resolver",
        ),
        (
            "postgresql:///shop_resolver?host=/tmp",
            "postgresql:///shop_resolver?host=/tmp",
        ),
        (
            "postgresql+psycopg://db1.example.com:5432,db2.example.com:5433/shop_resolver",
            "postgresql://db1.example.com:5432,db2.example.com:5433/shop_resolver",
        ),
    ],
)
def test_normalize_postgres_conninfo_converts_supported_postgres_schemes(
    raw_url: str,
    expected_conninfo: str,
) -> None:
    assert normalize_postgres_conninfo(raw_url) == expected_conninfo


@pytest.mark.parametrize(
    "invalid_url",
    [
        None,
        "",
        "   ",
        "\t\n",
        123,  # type: ignore[list-item]
        "host=localhost dbname=shop_resolver password=supersecret-token",
        "sqlite:///test.db",
        "postgresql+asyncpg://admin:supersecret-token@localhost:5432/shop_resolver",
        "mysql://admin:supersecret-token@localhost:3306/shop_resolver",
        "postgresql://",
        "postgresql+psycopg://",
        "postgresql://admin:supersecret-token@",
        "postgresql://admin:supersecret-token@localhost:notaport/shop_resolver",
        "postgresql://admin:supersecret-token@localhost:99999/shop_resolver",
        "postgresql://admin:supersecret-token@localhost:0/shop_resolver",
        "postgresql://admin:supersecret-token@db1:5432,db2:99999/shop_resolver",
        "postgresql://admin:supersecret-token@db1:5432,/shop_resolver",
        "postgresql://admin:supersecret-token@localhost:\uff15\uff14\uff13\uff12/shop_resolver",
        "postgresql://admin:supersecret-token@localhost/shop_resolver?invalid_param=bad",
    ],
)
def test_normalize_postgres_conninfo_rejects_invalid_urls_without_leaking_secrets(
    invalid_url: str | None,
) -> None:
    with pytest.raises(CheckpointerConfigurationError) as exc_info:
        normalize_postgres_conninfo(invalid_url)

    err = exc_info.value
    assert isinstance(err, CheckpointerError)
    assert err.__cause__ is None
    message = str(err)
    assert "supersecret-token" not in message
    assert "admin:" not in message
    if isinstance(invalid_url, str) and len(invalid_url.strip()) > 15:
        assert invalid_url.strip() not in message


def test_build_pool_connection_kwargs_sets_required_postgres_saver_options() -> None:
    kwargs = build_pool_connection_kwargs("postgresql://user:pass@localhost:5432/shop_resolver")

    assert kwargs == {
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
        "connect_timeout": DEFAULT_CHECKPOINTER_CONNECT_TIMEOUT_SECONDS,
    }


def test_build_pool_connection_kwargs_respects_explicit_connect_timeout() -> None:
    kwargs = build_pool_connection_kwargs(
        "postgresql://user:pass@localhost:5432/shop_resolver?connect_timeout=15"
    )

    assert kwargs == {
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
    }


def test_build_pool_connection_kwargs_sanitizes_malformed_conninfo() -> None:
    bad_conninfo = "postgresql://admin:top-secret-pw@localhost/shop?unknown_option=1"

    with pytest.raises(CheckpointerConfigurationError) as exc_info:
        build_pool_connection_kwargs(bad_conninfo)

    assert exc_info.value.__cause__ is None
    assert "top-secret-pw" not in str(exc_info.value)
    assert bad_conninfo not in str(exc_info.value)


# ---------------------------------------------------------------------------
# 3. Checkpointer Pool Lifecycle (get / initialize / close)
# ---------------------------------------------------------------------------


def test_get_checkpointer_opens_pool_runs_setup_caches_and_rotates_on_url_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_pools: list[_FakePool] = []
    created_savers: list[_FakePostgresSaver] = []

    def fake_pool_factory(**kwargs: Any) -> _FakePool:
        pool = _FakePool(**kwargs)
        created_pools.append(pool)
        return pool

    def fake_saver_factory(pool: Any) -> _FakePostgresSaver:
        saver = _FakePostgresSaver(pool)
        created_savers.append(saver)
        return saver

    monkeypatch.setattr(
        checkpointer_module,
        "ConnectionPool",
        _FakeConnectionPoolFactory(fake_pool_factory),
    )
    monkeypatch.setattr(checkpointer_module, "PostgresSaver", fake_saver_factory)
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://shop:pass1@localhost:5434/shop_resolver",
    )

    first = get_checkpointer()
    second = get_checkpointer()
    # Equivalent scheme normalizing to identical conninfo should reuse cached instance.
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgres://shop:pass1@localhost:5434/shop_resolver",
    )
    third = get_checkpointer()

    assert first is second
    assert first is third
    assert len(created_pools) == 1
    assert len(created_savers) == 1

    pool_1 = created_pools[0]
    assert pool_1.conninfo == "postgresql://shop:pass1@localhost:5434/shop_resolver"
    assert pool_1.min_size == DEFAULT_CHECKPOINTER_POOL_MIN_SIZE
    assert pool_1.max_size == DEFAULT_CHECKPOINTER_POOL_MAX_SIZE
    assert pool_1.init_open is False
    assert pool_1.open_calls == [
        {"wait": True, "timeout": DEFAULT_CHECKPOINTER_POOL_OPEN_TIMEOUT_SECONDS}
    ]
    assert pool_1.kwargs == {
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
        "connect_timeout": DEFAULT_CHECKPOINTER_CONNECT_TIMEOUT_SECONDS,
    }
    assert pool_1.closed is False
    assert created_savers[0].setup_calls == 1

    # Changing DATABASE_URL rotates the pool and closes the old one.
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://shop:pass2@localhost:5434/other_db",
    )
    fourth = get_checkpointer()

    assert fourth is not first
    assert len(created_pools) == 2
    assert len(created_savers) == 2
    assert pool_1.close_calls == 1
    assert pool_1.closed is True
    assert created_pools[1].conninfo == "postgresql://shop:pass2@localhost:5434/other_db"
    assert created_pools[1].closed is False
    assert created_savers[1].setup_calls == 1


def test_get_checkpointer_recreates_pool_if_cached_pool_was_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_pools: list[_FakePool] = []

    def fake_pool_factory(**kwargs: Any) -> _FakePool:
        pool = _FakePool(**kwargs)
        created_pools.append(pool)
        return pool

    monkeypatch.setattr(
        checkpointer_module,
        "ConnectionPool",
        _FakeConnectionPoolFactory(fake_pool_factory),
    )
    monkeypatch.setattr(
        checkpointer_module,
        "PostgresSaver",
        lambda pool: _FakePostgresSaver(pool),
    )
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://shop:pass@localhost:5434/shop_resolver",
    )

    first = get_checkpointer()
    created_pools[0].closed = True
    second = get_checkpointer()

    assert second is not first
    assert len(created_pools) == 2
    assert created_pools[0].close_calls == 1


def test_get_checkpointer_is_thread_safe_under_concurrent_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_pools: list[_FakePool] = []
    created_savers: list[_FakePostgresSaver] = []

    def fake_pool_factory(**kwargs: Any) -> _FakePool:
        pool = _FakePool(**kwargs)
        created_pools.append(pool)
        return pool

    def fake_saver_factory(pool: Any) -> _FakePostgresSaver:
        saver = _FakePostgresSaver(pool)
        created_savers.append(saver)
        return saver

    monkeypatch.setattr(
        checkpointer_module,
        "ConnectionPool",
        _FakeConnectionPoolFactory(fake_pool_factory),
    )
    monkeypatch.setattr(checkpointer_module, "PostgresSaver", fake_saver_factory)
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://shop:pass@localhost:5434/shop_resolver",
    )

    worker_count = 6
    barrier = Barrier(worker_count)

    def worker() -> Any:
        barrier.wait()
        return get_checkpointer()

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        results = list(executor.map(lambda _: worker(), range(worker_count)))

    assert len(created_pools) == 1
    assert len(created_savers) == 1
    assert created_savers[0].setup_calls == 1
    assert all(item is results[0] for item in results)


@pytest.mark.parametrize(
    ("failure_stage", "failure_exc"),
    [
        (
            "open",
            psycopg.OperationalError(
                "connection failed: postgresql://admin:ultra-secret@db.internal:5432/shop"
            ),
        ),
        (
            "open",
            PoolTimeout("pool timed out connecting to postgresql://admin:ultra-secret@db:5432/s"),
        ),
        (
            "setup",
            psycopg.OperationalError(
                "CREATE TABLE failed for user=admin password=ultra-secret host=db.internal"
            ),
        ),
        (
            "setup",
            OSError("socket error connecting to postgresql://admin:ultra-secret@db:5432/shop"),
        ),
    ],
)
def test_get_checkpointer_closes_failed_pool_and_redacts_secrets_on_storage_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure_stage: str,
    failure_exc: Exception,
) -> None:
    created_pools: list[_FakePool] = []

    def fake_pool_factory(**kwargs: Any) -> _FakePool:
        pool = _FakePool(
            **kwargs,
            open_error=failure_exc if failure_stage == "open" else None,
        )
        created_pools.append(pool)
        return pool

    def fake_saver_factory(pool: Any) -> _FakePostgresSaver:
        return _FakePostgresSaver(
            pool,
            setup_error=failure_exc if failure_stage == "setup" else None,
        )

    monkeypatch.setattr(
        checkpointer_module,
        "ConnectionPool",
        _FakeConnectionPoolFactory(fake_pool_factory),
    )
    monkeypatch.setattr(checkpointer_module, "PostgresSaver", fake_saver_factory)
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://admin:ultra-secret@db.internal:5432/shop",
    )

    with caplog.at_level(logging.WARNING), pytest.raises(CheckpointerStorageError) as exc_info:
        get_checkpointer()

    assert len(created_pools) == 1
    assert created_pools[0].close_calls == 1
    assert created_pools[0].closed is True

    err = exc_info.value
    assert err.__cause__ is None
    assert str(err) == "Conversation checkpointer storage is unavailable."
    assert type(failure_exc).__name__ in caplog.text
    assert "ultra-secret" not in caplog.text
    assert "postgresql://" not in caplog.text
    assert "db.internal" not in caplog.text


def test_get_checkpointer_closes_pool_and_reraises_unexpected_setup_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_pools: list[_FakePool] = []

    def fake_pool_factory(**kwargs: Any) -> _FakePool:
        pool = _FakePool(**kwargs)
        created_pools.append(pool)
        return pool

    monkeypatch.setattr(
        checkpointer_module,
        "ConnectionPool",
        _FakeConnectionPoolFactory(fake_pool_factory),
    )
    monkeypatch.setattr(
        checkpointer_module,
        "PostgresSaver",
        lambda pool: _FakePostgresSaver(pool, setup_error=RuntimeError("unexpected setup bug")),
    )
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://shop:pass@localhost:5434/shop_resolver",
    )

    with pytest.raises(RuntimeError, match="unexpected setup bug"):
        get_checkpointer()

    assert len(created_pools) == 1
    assert created_pools[0].close_calls == 1


@pytest.mark.parametrize("blank_url", [None, "", "   ", "\n\t"])
def test_initialize_checkpointer_is_quiet_noop_when_database_url_missing_and_non_strict(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    blank_url: str | None,
) -> None:
    monkeypatch.setattr(settings, "database_url", blank_url)

    with caplog.at_level(logging.WARNING):
        result = initialize_checkpointer(strict=False)

    assert result is None
    assert caplog.text == ""


def test_initialize_checkpointer_logs_sanitized_warning_when_non_strict_and_db_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://admin:startup-secret@localhost:5434/shop_resolver",
    )
    monkeypatch.setattr(
        checkpointer_module,
        "ConnectionPool",
        _FakeConnectionPoolFactory(
            lambda **kwargs: _FakePool(
                **kwargs,
                open_error=psycopg.OperationalError("password=startup-secret connection refused"),
            )
        ),
    )

    with caplog.at_level(logging.WARNING):
        result = initialize_checkpointer(strict=False)

    assert result is None
    assert "PostgresSaver startup initialization skipped" in caplog.text
    assert "CheckpointerStorageError" in caplog.text
    assert "startup-secret" not in caplog.text


@pytest.mark.parametrize(
    ("database_url", "expected_exc"),
    [
        (None, CheckpointerConfigurationError),
        ("sqlite:///local.db", CheckpointerConfigurationError),
        (
            "postgresql+psycopg://admin:strict-secret@localhost:5434/shop_resolver",
            CheckpointerStorageError,
        ),
    ],
)
def test_initialize_checkpointer_propagates_errors_when_strict_true(
    monkeypatch: pytest.MonkeyPatch,
    database_url: str | None,
    expected_exc: type[CheckpointerError],
) -> None:
    monkeypatch.setattr(settings, "database_url", database_url)
    monkeypatch.setattr(
        checkpointer_module,
        "ConnectionPool",
        _FakeConnectionPoolFactory(
            lambda **kwargs: _FakePool(
                **kwargs,
                open_error=psycopg.OperationalError("password=strict-secret unreachable"),
            )
        ),
    )

    with pytest.raises(expected_exc) as exc_info:
        initialize_checkpointer(strict=True)

    assert "strict-secret" not in str(exc_info.value)


def test_close_checkpointer_is_idempotent_resets_cache_and_sanitizes_close_errors(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    created_pools: list[_FakePool] = []

    def fake_pool_factory(**kwargs: Any) -> _FakePool:
        close_error = (
            psycopg.OperationalError("close failed for password=close-secret")
            if not created_pools
            else None
        )
        pool = _FakePool(**kwargs, close_error=close_error)
        created_pools.append(pool)
        return pool

    monkeypatch.setattr(
        checkpointer_module,
        "ConnectionPool",
        _FakeConnectionPoolFactory(fake_pool_factory),
    )
    monkeypatch.setattr(
        checkpointer_module,
        "PostgresSaver",
        lambda pool: _FakePostgresSaver(pool),
    )
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://shop:close-secret@localhost:5434/shop_resolver",
    )

    first = get_checkpointer()
    with caplog.at_level(logging.WARNING):
        close_checkpointer()
        # Repeated close is a safe no-op.
        close_checkpointer()

    assert created_pools[0].close_calls == 1
    assert "PostgresSaver pool close failed (OperationalError)" in caplog.text
    assert "close-secret" not in caplog.text

    second = get_checkpointer()
    assert second is not first
    assert len(created_pools) == 2


# ---------------------------------------------------------------------------
# 4. FastAPI Lifespan Integration (app/main.py)
# ---------------------------------------------------------------------------


def test_app_lifespan_initializes_and_closes_checkpointer_and_disposes_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    monkeypatch.setattr("app.main.initialize_checkpointer", lambda: events.append("init_cp"))
    monkeypatch.setattr("app.main.close_checkpointer", lambda: events.append("close_cp"))
    monkeypatch.setattr("app.main.dispose_engine", lambda: events.append("dispose_engine"))

    with TestClient(create_app()):
        assert events == ["init_cp"]

    assert events == ["init_cp", "close_cp", "dispose_engine"]


def test_app_lifespan_still_disposes_engine_when_close_checkpointer_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    monkeypatch.setattr("app.main.initialize_checkpointer", lambda: events.append("init_cp"))

    def failing_close() -> None:
        events.append("close_cp_boom")
        raise RuntimeError("close_checkpointer failure")

    monkeypatch.setattr("app.main.close_checkpointer", failing_close)
    monkeypatch.setattr("app.main.dispose_engine", lambda: events.append("dispose_engine"))

    with pytest.raises(RuntimeError, match="close_checkpointer failure"), TestClient(create_app()):
        assert events == ["init_cp"]

    assert events == ["init_cp", "close_cp_boom", "dispose_engine"]


def test_existing_health_and_tickets_routes_work_when_checkpointer_offline_or_failing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Case 1: DATABASE_URL is None -> startup is a quiet no-op, /health returns 503 JSON,
    # and overridden /api/v1/tickets works cleanly.
    monkeypatch.setattr(settings, "database_url", None)
    app_no_db = create_app()
    app_no_db.dependency_overrides[get_ticket_service] = lambda: TicketService(
        repository=_StubTicketRepository()
    )

    with TestClient(app_no_db) as client:
        health_resp = client.get("/health")
        tickets_resp = client.get("/api/v1/tickets")

    assert health_resp.status_code == 503
    assert health_resp.json() == {"status": "error", "db": "disconnected"}
    assert tickets_resp.status_code == 200
    assert tickets_resp.json() == []

    # Case 2: DATABASE_URL is set, but PostgresSaver startup encounters transient DB outage.
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://shop:pass@localhost:5434/shop_resolver",
    )
    monkeypatch.setattr(
        checkpointer_module,
        "ConnectionPool",
        _FakeConnectionPoolFactory(
            lambda **kwargs: _FakePool(
                **kwargs,
                open_error=psycopg.OperationalError("transient startup failure"),
            )
        ),
    )
    app_transient = create_app()
    app_transient.dependency_overrides[get_ticket_service] = lambda: TicketService(
        repository=_StubTicketRepository()
    )

    with TestClient(app_transient) as client:
        tickets_resp_2 = client.get("/api/v1/tickets")

    assert tickets_resp_2.status_code == 200
    assert tickets_resp_2.json() == []


# ---------------------------------------------------------------------------
# 5. DTOs, Message Extraction & ConversationHistoryService
# ---------------------------------------------------------------------------


def test_conversation_message_schema_enforces_immutability_and_non_blank_content() -> None:
    msg = ConversationMessage(role=MessageRole.USER, content="  Where is my order?  ")
    assert msg.role == MessageRole.USER
    assert msg.content == "Where is my order?"
    assert msg.model_dump(mode="json") == {"role": "user", "content": "Where is my order?"}

    with pytest.raises(ValidationError):
        msg.content = "mutated"  # type: ignore[misc]

    for bad_content in ("", "   ", "\t\n"):
        with pytest.raises(ValidationError):
            ConversationMessage(role=MessageRole.ASSISTANT, content=bad_content)

    with pytest.raises(ValidationError):
        ConversationMessage(role="system", content="not public")  # type: ignore[arg-type]


def test_extract_conversation_messages_preserves_user_and_final_assistant_messages() -> None:
    raw_messages: list[Any] = [
        SystemMessage(content="You are Shop Resolver AI."),
        HumanMessage(content="  Do you have noise-canceling headphones?  "),
        AIMessage(
            content="Let me search our catalog.",
            tool_calls=[
                {
                    "name": "search_products",
                    "args": {"query": "noise-canceling headphones"},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(content='{"status": "ok", "products": []}', tool_call_id="call_1"),
        AIMessage(
            content=[
                {"type": "thinking", "thinking": "Synthesizing product answer..."},
                {"type": "text", "text": "Yes, we carry the "},
                "AeroSound ANC Pro.",
            ]
        ),
        FunctionMessage(name="legacy_fn", content="ignored"),
        RemoveMessage(id="msg-to-remove"),
        HumanMessage(content="   "),
        HumanMessage(content=[{"type": "image_url", "image_url": "https://example.com/a.png"}]),
        AIMessage(content="   "),
        ChatMessage(role="  Human ", content="Can I return it within 30 days?"),
        ChatMessage(role="system", content="internal instructions"),
        ChatMessage(role="tool", content="raw tool output"),
        ChatMessage(role="AI", content="Yes, unopened or eligible items qualify within 30 days."),
        {"role": "user", "content": "Thanks!"},
        {
            "role": "assistant",
            "content": "Calling ticket tool...",
            "tool_calls": [{"id": "call_2", "name": "create_support_ticket", "args": {}}],
        },
        {"role": "tool", "content": "ignored tool dict"},
        {"type": "ai", "content": [{"type": "text", "text": "You're welcome!"}]},
        {"role": 123, "content": "invalid role type"},
        "unexpected-raw-string-item",
    ]

    extracted = extract_conversation_messages(raw_messages)

    assert extracted == [
        ConversationMessage(
            role=MessageRole.USER,
            content="Do you have noise-canceling headphones?",
        ),
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            content="Yes, we carry the AeroSound ANC Pro.",
        ),
        ConversationMessage(
            role=MessageRole.USER,
            content="Can I return it within 30 days?",
        ),
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            content="Yes, unopened or eligible items qualify within 30 days.",
        ),
        ConversationMessage(
            role=MessageRole.USER,
            content="Thanks!",
        ),
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            content="You're welcome!",
        ),
    ]


@pytest.mark.parametrize(
    "non_sequence_input",
    [
        None,
        "plain string",
        b"raw bytes",
        bytearray(b"raw bytearray"),
        42,
        {"role": "user", "content": "mapping instead of sequence"},
    ],
)
def test_extract_conversation_messages_returns_empty_list_for_non_sequence_inputs(
    non_sequence_input: object,
) -> None:
    assert extract_conversation_messages(non_sequence_input) == []


def test_validate_thread_id_normalizes_valid_ids_and_rejects_invalid_inputs() -> None:
    assert validate_thread_id("  thread-abc-123  ") == "thread-abc-123"
    max_id = "t" * MAX_THREAD_ID_LENGTH
    assert validate_thread_id(max_id) == max_id

    for invalid_id in (
        "",
        "   ",
        "\t\n",
        "t" * (MAX_THREAD_ID_LENGTH + 1),
        "bad\x00id",
        "bad\x1fid",
        "bad\x7fid",
        "line1\nline2",
        None,  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            validate_thread_id(invalid_id)  # type: ignore[arg-type]


def test_conversation_history_service_requires_exactly_one_checkpointer_source() -> None:
    stub = _StubCheckpointer()

    with pytest.raises(ValueError, match="exactly one"):
        ConversationHistoryService()

    with pytest.raises(ValueError, match="exactly one"):
        ConversationHistoryService(checkpointer=stub, checkpointer_factory=lambda: stub)


@pytest.mark.parametrize(
    "tuple_result",
    [
        None,
        _FakeCheckpointTuple(checkpoint=None),
        _FakeCheckpointTuple(checkpoint="not-a-mapping"),
        _FakeCheckpointTuple(checkpoint={}),
        _FakeCheckpointTuple(checkpoint={"channel_values": None}),
        _FakeCheckpointTuple(checkpoint={"channel_values": {}}),
        _FakeCheckpointTuple(checkpoint={"channel_values": {"messages": []}}),
    ],
)
def test_conversation_history_service_returns_empty_list_when_no_messages_exist(
    tuple_result: Any,
) -> None:
    stub = _StubCheckpointer(tuple_result=tuple_result)
    service = ConversationHistoryService(checkpointer=stub)

    assert service.get_thread_history("  thread-empty  ") == []
    assert stub.configs == [{"configurable": {"thread_id": "thread-empty"}}]


def test_conversation_history_service_validates_thread_id_before_touching_checkpointer() -> None:
    factory_called = False

    def forbidden_factory() -> _StubCheckpointer:
        nonlocal factory_called
        factory_called = True
        raise AssertionError("checkpointer_factory must not run for invalid thread_id")

    service = ConversationHistoryService(checkpointer_factory=forbidden_factory)

    for bad_id in ("", "   ", "x" * (MAX_THREAD_ID_LENGTH + 1), "bad\x00thread"):
        with pytest.raises(ValueError):
            service.get_thread_history(bad_id)

    assert factory_called is False


def test_conversation_history_service_wraps_storage_errors_without_leaking_secrets_or_pii(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sensitive_thread_id = "vip-user-email-alice@example.com"
    stub = _StubCheckpointer(
        error=psycopg.OperationalError(
            "SELECT failed on postgresql://admin:db-secret-999@pg.internal:5432/shop"
        )
    )
    service = ConversationHistoryService(checkpointer_factory=lambda: stub)

    with caplog.at_level(logging.WARNING), pytest.raises(ConversationStorageError) as exc_info:
        service.get_thread_history(sensitive_thread_id)

    err = exc_info.value
    assert err.__cause__ is None
    assert str(err) == "Conversation history storage is unavailable."
    assert "OperationalError" in caplog.text
    assert "db-secret-999" not in caplog.text
    assert "postgresql://" not in caplog.text
    assert sensitive_thread_id not in caplog.text


# ---------------------------------------------------------------------------
# 6. Thread History FastAPI Endpoint (GET /api/v1/threads/{thread_id}/history)
# ---------------------------------------------------------------------------


def test_thread_history_route_is_registered_and_synchronous() -> None:
    assert not inspect.iscoroutinefunction(chat_api.get_thread_history)
    assert isinstance(get_conversation_history_service(), ConversationHistoryService)

    application = create_app()
    matched_routes = [
        route_ctx
        for route_ctx in iter_route_contexts(application.routes)
        if isinstance(route_ctx.route, APIRoute)
        and route_ctx.path == "/api/v1/threads/{thread_id}/history"
        and route_ctx.methods is not None
        and "GET" in route_ctx.methods
    ]
    assert len(matched_routes) == 1
    assert matched_routes[0].endpoint is chat_api.get_thread_history
    assert not inspect.iscoroutinefunction(matched_routes[0].endpoint)


def test_thread_history_endpoint_returns_200_for_existing_and_unknown_threads() -> None:
    checkpoint_by_thread: Mapping[str, _FakeCheckpointTuple] = {
        "thread-42": _FakeCheckpointTuple(
            checkpoint={
                "channel_values": {
                    "messages": [
                        SystemMessage(content="Hidden system prompt"),
                        HumanMessage(content="Track order SR-2026-1001"),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "get_order_status",
                                    "args": {"order_number": "SR-2026-1001"},
                                    "id": "tc_1",
                                    "type": "tool_call",
                                }
                            ],
                        ),
                        ToolMessage(content='{"status":"shipped"}', tool_call_id="tc_1"),
                        AIMessage(content="Order SR-2026-1001 shipped yesterday."),
                    ]
                }
            }
        )
    }

    class _RoutingCheckpointer:
        def get_tuple(self, config: RunnableConfig) -> _FakeCheckpointTuple | None:
            configurable = config.get("configurable") or {}
            tid = str(configurable.get("thread_id", ""))
            return checkpoint_by_thread.get(tid)

    application = create_app()
    application.dependency_overrides[get_conversation_history_service] = lambda: (
        ConversationHistoryService(checkpointer=_RoutingCheckpointer())
    )

    max_len_thread_id = "a" * MAX_THREAD_ID_LENGTH

    with TestClient(application) as client:
        existing_resp = client.get("/api/v1/threads/thread-42/history")
        padded_resp = client.get("/api/v1/threads/%20thread-42%20/history")
        unknown_resp = client.get("/api/v1/threads/unknown-thread/history")
        boundary_resp = client.get(f"/api/v1/threads/{max_len_thread_id}/history")

    expected_payload = [
        {"role": "user", "content": "Track order SR-2026-1001"},
        {"role": "assistant", "content": "Order SR-2026-1001 shipped yesterday."},
    ]
    assert existing_resp.status_code == 200
    assert existing_resp.json() == expected_payload
    assert padded_resp.status_code == 200
    assert padded_resp.json() == expected_payload
    assert unknown_resp.status_code == 200
    assert unknown_resp.json() == []
    assert boundary_resp.status_code == 200
    assert boundary_resp.json() == []


@pytest.mark.parametrize(
    "encoded_thread_id",
    [
        "%20%20",
        "%09%20",
        "bad%00id",
        "bad%1fid",
        "bad%7fid",
        "x" * (MAX_THREAD_ID_LENGTH + 1),
    ],
)
def test_thread_history_endpoint_returns_422_for_invalid_thread_id_even_without_db(
    monkeypatch: pytest.MonkeyPatch,
    encoded_thread_id: str,
) -> None:
    monkeypatch.setattr(settings, "database_url", None)
    application = create_app()

    with TestClient(application) as client:
        response = client.get(f"/api/v1/threads/{encoded_thread_id}/history")

    assert response.status_code == 422


def test_thread_history_endpoint_returns_503_when_database_url_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(settings, "database_url", None)
    application = create_app()

    with caplog.at_level(logging.WARNING), TestClient(application) as client:
        response = client.get("/api/v1/threads/thread-offline/history")

    assert response.status_code == 503
    assert response.json() == {"detail": "Conversation history service is temporarily unavailable."}
    assert "DATABASE_URL" not in response.text
    assert "thread-offline" not in caplog.text


def test_thread_history_endpoint_returns_503_on_checkpointer_failure_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://admin:endpoint-secret-xyz@db.internal:5432/shop",
    )
    monkeypatch.setattr(
        checkpointer_module,
        "ConnectionPool",
        _FakeConnectionPoolFactory(
            lambda **kwargs: _FakePool(
                **kwargs,
                open_error=psycopg.OperationalError(
                    "FATAL: password authentication failed for "
                    "admin:endpoint-secret-xyz@db.internal"
                ),
            )
        ),
    )
    application = create_app()

    with caplog.at_level(logging.WARNING), TestClient(application) as client:
        response = client.get("/api/v1/threads/customer-private-thread/history")

    assert response.status_code == 503
    assert response.json() == {"detail": "Conversation history service is temporarily unavailable."}
    assert "endpoint-secret-xyz" not in response.text
    assert "db.internal" not in response.text
    assert "postgresql" not in response.text
    assert "endpoint-secret-xyz" not in caplog.text
    assert "db.internal" not in caplog.text
    assert "customer-private-thread" not in caplog.text


# ---------------------------------------------------------------------------
# 7. Multi-Turn LangGraph Persistence Across Simulated Restarts
# ---------------------------------------------------------------------------


def _compile_test_concierge_graph(checkpointer: Any) -> Any:
    """Compile a minimal deterministic StateGraph exercising system, tool, and final AI turns."""

    def assistant_node(state: MessagesState) -> dict[str, list[BaseMessage]]:
        prior_humans = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        turn_number = len(prior_humans)
        latest_user_text = str(prior_humans[-1].content) if prior_humans else ""

        new_messages: list[BaseMessage] = []
        if turn_number == 1:
            new_messages.append(SystemMessage(content="Internal system policy instructions."))
            new_messages.append(
                AIMessage(
                    content="Checking order database...",
                    tool_calls=[
                        {
                            "name": "get_order_status",
                            "args": {"order_number": "SR-2026-1001"},
                            "id": "call_turn_1",
                            "type": "tool_call",
                        }
                    ],
                )
            )
            new_messages.append(
                ToolMessage(
                    content='{"order_number": "SR-2026-1001", "status": "delivered"}',
                    tool_call_id="call_turn_1",
                )
            )
            new_messages.append(
                AIMessage(content=f"Turn 1 reply to '{latest_user_text}': order was delivered.")
            )
        else:
            first_user_text = str(prior_humans[0].content)
            new_messages.append(
                AIMessage(
                    content=(
                        f"Turn {turn_number} reply remembering turn 1 ('{first_user_text}') "
                        f"and answering '{latest_user_text}'."
                    )
                )
            )
        return {"messages": new_messages}

    builder = StateGraph(MessagesState)
    builder.add_node("assistant", assistant_node)
    builder.add_edge(START, "assistant")
    builder.add_edge("assistant", END)
    return builder.compile(checkpointer=checkpointer)


def test_langgraph_multi_turn_persistence_across_simulated_app_restarts_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "database_url", None)
    shared_backing_saver = InMemorySaver()
    alpha_cfg: RunnableConfig = {"configurable": {"thread_id": "thread-alpha"}}
    beta_cfg: RunnableConfig = {"configurable": {"thread_id": "thread-beta"}}

    # Lifecycle 1: initial app instance & graph execution before restart.
    app_lifecycle_1 = create_app()
    app_lifecycle_1.dependency_overrides[get_conversation_history_service] = lambda: (
        ConversationHistoryService(checkpointer=shared_backing_saver)
    )
    with TestClient(app_lifecycle_1) as client_1:
        graph_1 = _compile_test_concierge_graph(shared_backing_saver)
        graph_1.invoke(
            {"messages": [HumanMessage(content="Where is order SR-2026-1001?")]},
            config=alpha_cfg,
        )
        graph_1.invoke(
            {"messages": [HumanMessage(content="Do you sell USB-C hubs?")]},
            config=beta_cfg,
        )

        resp_alpha_1 = client_1.get("/api/v1/threads/thread-alpha/history")
        assert resp_alpha_1.status_code == 200
        assert resp_alpha_1.json() == [
            {"role": "user", "content": "Where is order SR-2026-1001?"},
            {
                "role": "assistant",
                "content": "Turn 1 reply to 'Where is order SR-2026-1001?': order was delivered.",
            },
        ]

    # Lifecycle 2: fresh app instance & newly compiled graph against the same backing store.
    app_lifecycle_2 = create_app()
    app_lifecycle_2.dependency_overrides[get_conversation_history_service] = lambda: (
        ConversationHistoryService(checkpointer=shared_backing_saver)
    )
    with TestClient(app_lifecycle_2) as client_2:
        graph_2 = _compile_test_concierge_graph(shared_backing_saver)
        turn_2_state = graph_2.invoke(
            {"messages": [HumanMessage(content="Is it still eligible for return?")]},
            config=alpha_cfg,
        )

        # Graph state preserved all prior messages (including system/tool messages) across restart.
        human_contents = [
            m.content for m in turn_2_state["messages"] if isinstance(m, HumanMessage)
        ]
        assert human_contents == [
            "Where is order SR-2026-1001?",
            "Is it still eligible for return?",
        ]

        # History endpoint exposes chronological user/assistant turns and excludes internal entries.
        resp_alpha_2 = client_2.get("/api/v1/threads/thread-alpha/history")
        assert resp_alpha_2.status_code == 200
        assert resp_alpha_2.json() == [
            {"role": "user", "content": "Where is order SR-2026-1001?"},
            {
                "role": "assistant",
                "content": "Turn 1 reply to 'Where is order SR-2026-1001?': order was delivered.",
            },
            {"role": "user", "content": "Is it still eligible for return?"},
            {
                "role": "assistant",
                "content": (
                    "Turn 2 reply remembering turn 1 ('Where is order SR-2026-1001?') "
                    "and answering 'Is it still eligible for return?'."
                ),
            },
        ]

        # Sibling thread remains strictly isolated across restart.
        resp_beta_2 = client_2.get("/api/v1/threads/thread-beta/history")
        assert resp_beta_2.status_code == 200
        assert resp_beta_2.json() == [
            {"role": "user", "content": "Do you sell USB-C hubs?"},
            {
                "role": "assistant",
                "content": "Turn 1 reply to 'Do you sell USB-C hubs?': order was delivered.",
            },
        ]

        # Unknown thread returns empty bare JSON list.
        resp_unknown = client_2.get("/api/v1/threads/brand-new-thread/history")
        assert resp_unknown.status_code == 200
        assert resp_unknown.json() == []


def test_checkpointer_postgres_restart_round_trip() -> None:
    raw_url = settings.database_url
    if not raw_url or not raw_url.strip():
        pytest.skip("DATABASE_URL is not configured; skipping live PostgreSQL checkpointer test.")

    try:
        normalize_postgres_conninfo(raw_url)
    except CheckpointerConfigurationError as exc:
        pytest.skip(f"DATABASE_URL is not a PostgreSQL psycopg URI ({exc}); skipping test.")

    try:
        with SessionLocal() as session:
            session.execute(text("SELECT 1"))
    except (SQLAlchemyError, OSError) as exc:
        pytest.skip(
            f"PostgreSQL is unreachable ({type(exc).__name__}); skipping live checkpointer test."
        )

    thread_id = f"e2e-thread-{uuid4().hex[:12]}"
    run_config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    try:
        # Lifecycle 1: real lifespan runs initialize_checkpointer() -> PostgresSaver.setup().
        with TestClient(create_app()) as client_1:
            with SessionLocal() as session:
                for table_name in (
                    "checkpoints",
                    "checkpoint_blobs",
                    "checkpoint_writes",
                    "checkpoint_migrations",
                ):
                    regclass = session.execute(
                        text("SELECT to_regclass(:tbl)"),
                        {"tbl": f"public.{table_name}"},
                    ).scalar_one_or_none()
                    assert regclass is not None, f"Expected {table_name} table to be provisioned"

            saver_1 = get_checkpointer()
            graph_1 = _compile_test_concierge_graph(saver_1)
            graph_1.invoke(
                {"messages": [HumanMessage(content="Check status of SR-2026-1001")]},
                config=run_config,
            )

            resp_1 = client_1.get(f"/api/v1/threads/{thread_id}/history")
            assert resp_1.status_code == 200
            assert resp_1.json() == [
                {"role": "user", "content": "Check status of SR-2026-1001"},
                {
                    "role": "assistant",
                    "content": (
                        "Turn 1 reply to 'Check status of SR-2026-1001': order was delivered."
                    ),
                },
            ]

        # Exiting TestClient ran close_checkpointer(), resetting the cached pool.
        assert checkpointer_module._pool is None
        assert checkpointer_module._checkpointer is None

        # Lifecycle 2: fresh app instance reconnects to PostgreSQL and restores thread context.
        with TestClient(create_app()) as client_2:
            saver_2 = get_checkpointer()
            assert saver_2 is not saver_1
            graph_2 = _compile_test_concierge_graph(saver_2)
            turn_2_state = graph_2.invoke(
                {"messages": [HumanMessage(content="Can I open a return ticket?")]},
                config=run_config,
            )

            human_contents = [
                m.content for m in turn_2_state["messages"] if isinstance(m, HumanMessage)
            ]
            assert human_contents == [
                "Check status of SR-2026-1001",
                "Can I open a return ticket?",
            ]

            resp_2 = client_2.get(f"/api/v1/threads/{thread_id}/history")
            assert resp_2.status_code == 200
            assert resp_2.json() == [
                {"role": "user", "content": "Check status of SR-2026-1001"},
                {
                    "role": "assistant",
                    "content": (
                        "Turn 1 reply to 'Check status of SR-2026-1001': order was delivered."
                    ),
                },
                {"role": "user", "content": "Can I open a return ticket?"},
                {
                    "role": "assistant",
                    "content": (
                        "Turn 2 reply remembering turn 1 ('Check status of SR-2026-1001') "
                        "and answering 'Can I open a return ticket?'."
                    ),
                },
            ]
    finally:
        close_checkpointer()
        with SessionLocal() as session, session.begin():
            for table_name in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                exists = session.execute(
                    text("SELECT to_regclass(:tbl)"),
                    {"tbl": f"public.{table_name}"},
                ).scalar_one_or_none()
                if exists is not None:
                    session.execute(
                        text(f"DELETE FROM {table_name} WHERE thread_id = :thread_id"),
                        {"thread_id": thread_id},
                    )


# ---------------------------------------------------------------------------
# 8. Strict Layer Boundary Assertions (AST)
# ---------------------------------------------------------------------------


def _collect_resolved_imports(file_path: Path, package_parts: tuple[str, ...]) -> set[str]:
    """Collect absolute and resolved relative imports, including submodule aliases."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                if node.level > len(package_parts):
                    base_parts: tuple[str, ...] = ()
                else:
                    base_parts = package_parts[: len(package_parts) - node.level + 1]
                if node.module:
                    base = ".".join((*base_parts, node.module))
                else:
                    base = ".".join(base_parts)
            else:
                base = node.module or ""

            if base:
                imported.add(base)
            for alias in node.names:
                if alias.name == "*":
                    continue
                if base:
                    imported.add(f"{base}.{alias.name}")
                else:
                    imported.add(alias.name)
    return imported


def _find_forbidden_imports(imported: set[str], forbidden_prefixes: tuple[str, ...]) -> list[str]:
    return sorted(
        module
        for module in imported
        if any(module == prefix or module.startswith(f"{prefix}.") for prefix in forbidden_prefixes)
    )


def test_chat_api_router_preserves_strict_layer_boundaries() -> None:
    imported = _collect_resolved_imports(
        REPO_ROOT / "app" / "api" / "v1" / "chat.py",
        package_parts=("app", "api", "v1"),
    )
    forbidden = (
        "psycopg",
        "psycopg_pool",
        "sqlalchemy",
        "langgraph",
        "app.db",
        "app.repositories",
        "app.ai",
    )
    assert _find_forbidden_imports(imported, forbidden) == []


def test_chat_service_preserves_strict_layer_boundaries() -> None:
    imported = _collect_resolved_imports(
        REPO_ROOT / "app" / "services" / "chat.py",
        package_parts=("app", "services"),
    )
    forbidden = (
        "fastapi",
        "starlette",
        "psycopg",
        "psycopg_pool",
        "sqlalchemy",
        "app.db",
        "app.repositories",
        "app.ai",
    )
    assert _find_forbidden_imports(imported, forbidden) == []


def test_chat_schemas_preserve_strict_layer_boundaries() -> None:
    imported = _collect_resolved_imports(
        REPO_ROOT / "app" / "schemas" / "chat.py",
        package_parts=("app", "schemas"),
    )
    forbidden = (
        "fastapi",
        "starlette",
        "psycopg",
        "psycopg_pool",
        "sqlalchemy",
        "langgraph",
        "langchain_core",
        "app.db",
        "app.repositories",
        "app.services",
        "app.ai",
    )
    assert _find_forbidden_imports(imported, forbidden) == []
