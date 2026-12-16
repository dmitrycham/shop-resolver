import inspect
import re
from collections.abc import Generator, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from fastapi.routing import APIRoute, iter_route_contexts
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from app.api.dependencies import (
    get_order_service,
    get_product_service,
    get_ticket_service,
)
from app.api.v1 import tickets as tickets_api
from app.db import session as session_module
from app.db.session import SessionLocal, dispose_engine
from app.main import create_app
from app.repositories.ticket import (
    DEFAULT_TICKETS_LIMIT,
    TicketRecord,
    TicketRepository,
    TicketStorageError,
)
from app.services.order import OrderService
from app.services.product import ProductService
from app.services.ticket import TicketService


class _FakeTicketRepository:
    """Offline ticket repository double for FastAPI endpoint tests."""

    def __init__(
        self,
        *,
        records: Sequence[TicketRecord] = (),
        error: Exception | None = None,
    ) -> None:
        self._records = list(records)
        self._error = error
        self.list_calls: list[dict[str, Any]] = []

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
        self.list_calls.append({"customer_id": customer_id, "limit": limit, "offset": offset})
        if self._error is not None:
            raise self._error
        return list(self._records)


class _FailingSession:
    """Minimal session double raising a configured error on scalars()."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def __enter__(self) -> "_FailingSession":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    def scalars(self, _stmt: Any) -> Any:
        raise self._exc


@pytest.fixture(autouse=True)
def _reset_engine_state() -> Generator[None, None, None]:
    dispose_engine()
    yield
    dispose_engine()


def _make_ticket_record(
    *,
    ticket_id: int = 1,
    ticket_code: str = "TCK-0001",
    thread_id: str = "thread-1",
    customer_id: str = "cust-1",
    order_number: str | None = "SR-2026-1001",
    category: str = "return",
    summary: str = "Customer wants to return defective headset.",
    status: str = "open",
    created_at: datetime | None = None,
) -> TicketRecord:
    return TicketRecord(
        id=ticket_id,
        ticket_code=ticket_code,
        thread_id=thread_id,
        customer_id=customer_id,
        order_number=order_number,
        category=category,
        summary=summary,
        status=status,
        created_at=created_at or datetime(2026, 6, 15, 12, 0, tzinfo=UTC),
    )


# ---------------------------------------------------------------------------
# 1. Offline FastAPI GET /api/v1/tickets Tests
# ---------------------------------------------------------------------------


def test_list_tickets_returns_200_and_empty_bare_json_array() -> None:
    repo = _FakeTicketRepository(records=[])
    application = create_app()
    application.dependency_overrides[get_ticket_service] = lambda: TicketService(repository=repo)

    with TestClient(application) as client:
        response = client.get("/api/v1/tickets")

    assert response.status_code == 200
    assert response.json() == []
    assert repo.list_calls == [{"customer_id": None, "limit": DEFAULT_TICKETS_LIMIT, "offset": 0}]


def test_list_tickets_returns_200_with_populated_bare_json_array() -> None:
    newer = _make_ticket_record(
        ticket_id=2,
        ticket_code="TCK-0002",
        thread_id="thread-2",
        customer_id="cust-2",
        order_number=None,
        category="delivery",
        summary="Package delayed in transit.",
        status="open",
        created_at=datetime(2026, 6, 15, 13, 30, tzinfo=UTC),
    )
    older = _make_ticket_record(
        ticket_id=1,
        ticket_code="TCK-0001",
        thread_id="thread-1",
        customer_id="cust-1",
        order_number="SR-2026-1001",
        category="return",
        summary="Damaged box on arrival.",
        status="open",
        created_at=datetime(2026, 6, 15, 12, 0, tzinfo=UTC),
    )
    repo = _FakeTicketRepository(records=[newer, older])
    application = create_app()
    application.dependency_overrides[get_ticket_service] = lambda: TicketService(repository=repo)

    with TestClient(application) as client:
        response = client.get("/api/v1/tickets")

    assert response.status_code == 200
    payload = response.json()
    assert isinstance(payload, list)
    assert len(payload) == 2
    assert payload[0] == {
        "id": 2,
        "ticket_code": "TCK-0002",
        "thread_id": "thread-2",
        "customer_id": "cust-2",
        "order_number": None,
        "category": "delivery",
        "summary": "Package delayed in transit.",
        "status": "open",
        "created_at": "2026-06-15T13:30:00Z",
    }
    assert payload[1]["ticket_code"] == "TCK-0001"
    assert payload[1]["order_number"] == "SR-2026-1001"


def test_list_tickets_forwards_query_parameters() -> None:
    repo = _FakeTicketRepository(records=[])
    application = create_app()
    application.dependency_overrides[get_ticket_service] = lambda: TicketService(repository=repo)

    with TestClient(application) as client:
        response = client.get(
            "/api/v1/tickets",
            params={"customer_id": "cust-42", "limit": 10, "offset": 20},
        )

    assert response.status_code == 200
    assert repo.list_calls == [{"customer_id": "cust-42", "limit": 10, "offset": 20}]


@pytest.mark.parametrize(
    "query_string",
    [
        "limit=0",
        "limit=101",
        "limit=not-an-int",
        "offset=-1",
        "customer_id=",
        "customer_id=%20%20",
        f"customer_id={'x' * 129}",
    ],
)
def test_list_tickets_returns_422_on_invalid_query_parameters(query_string: str) -> None:
    repo = _FakeTicketRepository(records=[])
    application = create_app()
    application.dependency_overrides[get_ticket_service] = lambda: TicketService(repository=repo)

    with TestClient(application) as client:
        response = client.get(f"/api/v1/tickets?{query_string}")

    assert response.status_code == 422
    assert repo.list_calls == []


def test_list_tickets_returns_503_on_storage_error_without_leaking_secrets() -> None:
    secret_error = OperationalError(
        "SELECT * FROM support_tickets",
        {},
        Exception("FATAL: password=supersecret postgresql+psycopg://admin:supersecret@db/shop"),
    )
    failing_repo = TicketRepository(
        session_factory=lambda: _FailingSession(secret_error)  # type: ignore[arg-type,return-value]
    )
    application = create_app()
    application.dependency_overrides[get_ticket_service] = lambda: TicketService(
        repository=failing_repo
    )

    with TestClient(application) as client:
        response = client.get("/api/v1/tickets")

    assert response.status_code == 503
    assert response.json() == {"detail": "Support tickets service is temporarily unavailable."}
    assert "supersecret" not in response.text
    assert "password" not in response.text
    assert "postgresql" not in response.text
    assert "FATAL" not in response.text


def test_list_tickets_returns_503_on_direct_service_storage_error() -> None:
    repo = _FakeTicketRepository(error=TicketStorageError("internal db failure details"))
    application = create_app()
    application.dependency_overrides[get_ticket_service] = lambda: TicketService(repository=repo)

    with TestClient(application) as client:
        response = client.get("/api/v1/tickets")

    assert response.status_code == 503
    assert response.json() == {"detail": "Support tickets service is temporarily unavailable."}


def test_list_tickets_returns_503_when_database_url_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(session_module.settings, "database_url", None)
    application = create_app()

    with TestClient(application) as client:
        response = client.get("/api/v1/tickets")

    assert response.status_code == 503
    assert response.json() == {"detail": "Support tickets service is temporarily unavailable."}
    assert "DATABASE_URL" not in response.text


def test_tickets_route_handler_is_synchronous_and_registered() -> None:
    assert not inspect.iscoroutinefunction(tickets_api.list_tickets)

    application = create_app()
    ticket_routes = [
        route_ctx
        for route_ctx in iter_route_contexts(application.routes)
        if isinstance(route_ctx.route, APIRoute)
        and route_ctx.path == "/api/v1/tickets"
        and route_ctx.methods is not None
        and "GET" in route_ctx.methods
    ]
    assert len(ticket_routes) == 1
    assert ticket_routes[0].endpoint is tickets_api.list_tickets
    assert not inspect.iscoroutinefunction(ticket_routes[0].endpoint)


def test_dependency_factories_return_wired_services() -> None:
    assert isinstance(get_product_service(), ProductService)
    assert isinstance(get_order_service(), OrderService)
    assert isinstance(get_ticket_service(), TicketService)


# ---------------------------------------------------------------------------
# 2. Opt-In Live PostgreSQL End-to-End Round-Trip Test
# ---------------------------------------------------------------------------


def test_tickets_postgres_round_trip() -> None:
    raw_url = session_module.settings.database_url
    if not raw_url or not raw_url.strip():
        pytest.skip("DATABASE_URL is not configured; skipping live PostgreSQL round-trip test.")

    try:
        with SessionLocal() as session:
            table_name = session.execute(
                text("SELECT to_regclass('public.support_tickets')")
            ).scalar_one_or_none()
    except (SQLAlchemyError, OSError) as exc:
        pytest.skip(f"PostgreSQL is unreachable ({type(exc).__name__}); skipping round-trip test.")

    if table_name is None:
        pytest.skip("support_tickets table does not exist; run alembic upgrade head first.")

    unique_suffix = uuid4().hex[:12]
    customer_id = f"e2e-cust-{unique_suffix}"
    thread_id = f"e2e-thread-{unique_suffix}"
    service = TicketService(repository=TicketRepository(session_factory=SessionLocal))

    created = service.create_ticket(
        thread_id=thread_id,
        customer_id=customer_id,
        category="return",
        summary="E2E verification ticket for SR-08.",
        order_number="SR-2026-1001",
    )

    try:
        assert re.fullmatch(r"TCK-\d{4,}", created.ticket_code) is not None

        with TestClient(create_app()) as client:
            response = client.get("/api/v1/tickets", params={"customer_id": customer_id})

        assert response.status_code == 200
        payload = response.json()
        assert len(payload) == 1
        item = payload[0]
        assert item["id"] == created.id
        assert item["ticket_code"] == created.ticket_code
        assert item["thread_id"] == thread_id
        assert item["customer_id"] == customer_id
        assert item["order_number"] == "SR-2026-1001"
        assert item["category"] == "return"
        assert item["summary"] == "E2E verification ticket for SR-08."
        assert item["status"] == "open"
    finally:
        with SessionLocal() as session, session.begin():
            session.execute(
                text("DELETE FROM support_tickets WHERE id = :ticket_id"),
                {"ticket_id": created.id},
            )
