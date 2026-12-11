from collections.abc import Generator
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from app.api import dependencies as dependencies_module
from app.db import session as session_module
from app.db.session import (
    DatabaseConfigurationError,
    SessionLocal,
    dispose_engine,
    get_engine,
    get_session_factory,
)


@pytest.fixture(autouse=True)
def _reset_engine_state() -> Generator[None, None, None]:
    dispose_engine()
    yield
    dispose_engine()


@pytest.mark.parametrize("database_url", [None, "", "   ", "\t\n"])
def test_get_engine_raises_when_database_url_missing_or_blank(
    monkeypatch: pytest.MonkeyPatch,
    database_url: str | None,
) -> None:
    monkeypatch.setattr(session_module.settings, "database_url", database_url)

    with pytest.raises(DatabaseConfigurationError):
        get_engine()


@pytest.mark.parametrize("database_url", [None, "", "   "])
def test_session_local_raises_when_database_url_missing_or_blank(
    monkeypatch: pytest.MonkeyPatch,
    database_url: str | None,
) -> None:
    monkeypatch.setattr(session_module.settings, "database_url", database_url)

    with pytest.raises(DatabaseConfigurationError):
        SessionLocal()


def test_get_engine_caches_instance_and_enables_pool_pre_ping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_engine = MagicMock()
    create_engine_mock = MagicMock(return_value=fake_engine)
    monkeypatch.setattr(session_module, "create_engine", create_engine_mock)
    monkeypatch.setattr(
        session_module.settings,
        "database_url",
        "  postgresql+psycopg://user:pass@localhost:5432/shop  ",
    )

    first = get_engine()
    second = get_engine()

    assert first is fake_engine
    assert second is fake_engine
    create_engine_mock.assert_called_once_with(
        "postgresql+psycopg://user:pass@localhost:5432/shop",
        pool_pre_ping=True,
    )


def test_get_engine_recreates_and_disposes_previous_when_url_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_engine = MagicMock()
    second_engine = MagicMock()
    create_engine_mock = MagicMock(side_effect=[first_engine, second_engine])
    monkeypatch.setattr(session_module, "create_engine", create_engine_mock)

    monkeypatch.setattr(session_module.settings, "database_url", "sqlite:///:memory:")
    engine_1 = get_engine()
    factory_1 = get_session_factory()

    monkeypatch.setattr(
        session_module.settings,
        "database_url",
        "postgresql+psycopg://user:pass@localhost:5432/other",
    )
    engine_2 = get_engine()
    factory_2 = get_session_factory()

    assert engine_1 is first_engine
    assert engine_2 is second_engine
    assert factory_1 is not factory_2
    first_engine.dispose.assert_called_once()
    second_engine.dispose.assert_not_called()


def test_dispose_engine_safe_when_uninitialized() -> None:
    dispose_engine()
    dispose_engine()


def test_dispose_engine_disposes_initialized_engine_and_resets_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_engine = MagicMock()
    second_engine = MagicMock()
    create_engine_mock = MagicMock(side_effect=[first_engine, second_engine])
    monkeypatch.setattr(session_module, "create_engine", create_engine_mock)
    monkeypatch.setattr(session_module.settings, "database_url", "sqlite:///:memory:")

    assert get_engine() is first_engine
    dispose_engine()

    first_engine.dispose.assert_called_once()
    assert get_engine() is second_engine


def test_get_db_yields_session_and_closes_on_normal_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_session = MagicMock()
    monkeypatch.setattr(dependencies_module, "SessionLocal", lambda: fake_session)

    gen = dependencies_module.get_db()
    yielded = next(gen)
    assert yielded is fake_session
    fake_session.close.assert_not_called()

    with pytest.raises(StopIteration):
        next(gen)
    fake_session.close.assert_called_once()


def test_get_db_closes_session_when_caller_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_session = MagicMock()
    monkeypatch.setattr(dependencies_module, "SessionLocal", lambda: fake_session)

    gen = dependencies_module.get_db()
    yielded = next(gen)
    assert yielded is fake_session

    with pytest.raises(RuntimeError, match="caller failure"):
        gen.throw(RuntimeError("caller failure"))
    fake_session.close.assert_called_once()


def test_session_local_executes_query_against_in_memory_sqlite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(session_module.settings, "database_url", "sqlite:///:memory:")

    with SessionLocal() as db:
        result = db.execute(text("SELECT 1")).scalar_one()

    assert result == 1
