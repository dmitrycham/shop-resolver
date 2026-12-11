import inspect
import logging
from collections.abc import Generator
from typing import Any

import pytest
from fastapi.routing import APIRoute, iter_route_contexts
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from app.api.dependencies import get_health_service
from app.api.v1 import health as health_api
from app.db import session as session_module
from app.db.session import DatabaseConfigurationError, dispose_engine
from app.main import create_app
from app.repositories.health import HealthRepository
from app.schemas.health import HealthResponse
from app.services.health import HealthService


class _FakeSession:
    """Minimal synchronous session double supporting context manager protocol."""

    def __init__(self, exc: Exception | None = None) -> None:
        self._exc = exc
        self.executed_sql: list[str] = []
        self.entered = False
        self.exited = False

    def __enter__(self) -> "_FakeSession":
        self.entered = True
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.exited = True

    def execute(self, statement: Any) -> None:
        self.executed_sql.append(str(statement))
        if self._exc is not None:
            raise self._exc


@pytest.fixture(autouse=True)
def _reset_engine_state() -> Generator[None, None, None]:
    dispose_engine()
    yield
    dispose_engine()


def test_health_repository_ping_executes_select_1_and_closes_session() -> None:
    fake_session = _FakeSession()
    repo = HealthRepository(session_factory=lambda: fake_session)  # type: ignore[arg-type,return-value]

    repo.ping()

    assert fake_session.entered is True
    assert fake_session.exited is True
    assert fake_session.executed_sql == ["SELECT 1"]


def test_health_repository_closes_session_when_execute_raises() -> None:
    fake_session = _FakeSession(exc=SQLAlchemyError("connection lost"))
    repo = HealthRepository(session_factory=lambda: fake_session)  # type: ignore[arg-type,return-value]

    with pytest.raises(SQLAlchemyError):
        repo.ping()

    assert fake_session.entered is True
    assert fake_session.exited is True


def test_health_service_returns_ok_when_ping_succeeds() -> None:
    repo = HealthRepository(session_factory=lambda: _FakeSession())  # type: ignore[arg-type,return-value]
    service = HealthService(repository=repo)

    result = service.check_health()

    assert result == HealthResponse(status="ok", db="connected")


@pytest.mark.parametrize(
    "exc",
    [
        OperationalError(
            "SELECT 1",
            {},
            Exception("postgresql+psycopg://admin:secret-pass@db:5432/shop_resolver"),
        ),
        SQLAlchemyError("database timeout"),
        DatabaseConfigurationError("DATABASE_URL is not configured"),
    ],
)
def test_health_service_returns_error_on_db_or_config_error(
    exc: Exception,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = HealthRepository(session_factory=lambda: _FakeSession(exc=exc))  # type: ignore[arg-type,return-value]
    service = HealthService(repository=repo)

    with caplog.at_level(logging.WARNING):
        result = service.check_health()

    assert result == HealthResponse(status="error", db="disconnected")
    assert "secret-pass" not in caplog.text
    assert "postgresql+psycopg://" not in caplog.text


def test_health_service_does_not_swallow_unexpected_exceptions() -> None:
    repo = HealthRepository(
        session_factory=lambda: _FakeSession(exc=ValueError("unexpected bug"))  # type: ignore[arg-type,return-value]
    )
    service = HealthService(repository=repo)

    with pytest.raises(ValueError, match="unexpected bug"):
        service.check_health()


def test_health_endpoint_returns_200_when_healthy() -> None:
    application = create_app()
    healthy_service = HealthService(
        repository=HealthRepository(session_factory=lambda: _FakeSession())  # type: ignore[arg-type,return-value]
    )
    application.dependency_overrides[get_health_service] = lambda: healthy_service

    with TestClient(application) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "db": "connected"}


def test_health_endpoint_returns_503_on_sqlalchemy_error_without_leaking_details() -> None:
    application = create_app()
    err = OperationalError(
        "SELECT 1",
        {},
        Exception("FATAL: password=supersecret postgresql+psycopg://admin:supersecret@db/shop"),
    )
    unhealthy_service = HealthService(
        repository=HealthRepository(session_factory=lambda: _FakeSession(exc=err))  # type: ignore[arg-type,return-value]
    )
    application.dependency_overrides[get_health_service] = lambda: unhealthy_service

    with TestClient(application) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "error", "db": "disconnected"}
    assert "supersecret" not in response.text
    assert "password" not in response.text
    assert "postgresql" not in response.text
    assert "FATAL" not in response.text


def test_health_endpoint_returns_503_when_database_url_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(session_module.settings, "database_url", None)
    application = create_app()

    with TestClient(application) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "error", "db": "disconnected"}
    assert "DATABASE_URL" not in response.text


def test_health_route_handler_is_synchronous() -> None:
    assert not inspect.iscoroutinefunction(health_api.health)

    application = create_app()
    health_routes = [
        route_ctx
        for route_ctx in iter_route_contexts(application.routes)
        if isinstance(route_ctx.route, APIRoute)
        and route_ctx.path == "/health"
        and route_ctx.methods is not None
        and "GET" in route_ctx.methods
    ]
    assert len(health_routes) == 1
    assert health_routes[0].endpoint is health_api.health
    assert not inspect.iscoroutinefunction(health_routes[0].endpoint)


def test_app_lifespan_disposes_engine_on_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr("app.main.dispose_engine", lambda: calls.append("disposed"))

    with TestClient(create_app()):
        assert calls == []

    assert calls == ["disposed"]
