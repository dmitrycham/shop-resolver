import ast
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from app.db.models import Order, OrderStatus, Product, SupportTicket
from app.db.session import DatabaseConfigurationError
from app.repositories.order import (
    DEFAULT_CUSTOMER_ORDERS_LIMIT,
    MAX_CUSTOMER_ORDERS_LIMIT,
    OrderRecord,
    OrderRepository,
)
from app.repositories.product import (
    DEFAULT_PRODUCT_SEARCH_LIMIT,
    MAX_PRODUCT_SEARCH_LIMIT,
    ProductRecord,
    ProductRepository,
)
from app.repositories.ticket import (
    DEFAULT_TICKETS_LIMIT,
    MAX_TICKETS_LIMIT,
    TicketRecord,
    TicketRepository,
    TicketStorageError,
    format_ticket_code,
)
from app.schemas.order import OrderItemResponse
from app.schemas.ticket import TicketCategory
from app.services.order import OrderService, evaluate_return_eligibility
from app.services.product import ProductService
from app.services.ticket import TicketService

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers & Test Doubles
# ---------------------------------------------------------------------------


def _compile_pg(statement: Any) -> tuple[str, dict[str, Any]]:
    compiled = statement.compile(dialect=postgresql.dialect())
    return str(compiled), dict(compiled.params)


class _ScalarResultDouble:
    """Minimal SQLAlchemy ScalarResult double."""

    def __init__(self, rows: Sequence[Any]) -> None:
        self._rows = list(rows)

    def all(self) -> list[Any]:
        return list(self._rows)

    def first(self) -> Any | None:
        return self._rows[0] if self._rows else None

    def one(self) -> Any:
        if len(self._rows) != 1:
            raise AssertionError(f"Expected 1 row, got {len(self._rows)}")
        return self._rows[0]


class _ExecuteResultDouble:
    """Minimal SQLAlchemy Result double for execute(...).scalar_one_or_none()."""

    def __init__(self, value: Any) -> None:
        self._value = value

    def scalar_one_or_none(self) -> Any:
        return self._value


class _TransactionDouble:
    """Minimal context manager for session.begin()."""

    def __init__(self) -> None:
        self.entered = False
        self.exited = False

    def __enter__(self) -> "_TransactionDouble":
        self.entered = True
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.exited = True


class _RecordingSession:
    """Offline synchronous SQLAlchemy Session double recording statements."""

    def __init__(
        self,
        *,
        scalar_results: Sequence[Sequence[Any]] = (),
        execute_results: Sequence[Any] = (),
        error: Exception | None = None,
    ) -> None:
        self._scalar_results = [list(r) for r in scalar_results]
        self._execute_results = list(execute_results)
        self._error = error
        self.executed_statements: list[Any] = []
        self.scalar_statements: list[Any] = []
        self.transaction = _TransactionDouble()
        self.entered = False
        self.exited = False

    def __enter__(self) -> "_RecordingSession":
        self.entered = True
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.exited = True

    def begin(self) -> _TransactionDouble:
        return self.transaction

    def execute(self, statement: Any) -> _ExecuteResultDouble:
        self.executed_statements.append(statement)
        if self._error is not None:
            raise self._error
        value = self._execute_results.pop(0) if self._execute_results else None
        return _ExecuteResultDouble(value)

    def scalars(self, statement: Any) -> _ScalarResultDouble:
        self.scalar_statements.append(statement)
        if self._error is not None:
            raise self._error
        rows = self._scalar_results.pop(0) if self._scalar_results else []
        return _ScalarResultDouble(rows)


def _make_orm_product(
    *,
    product_id: int = 1,
    sku: str = "LAP-PRO-16",
    name: str = "ProBook 16 Laptop",
    category: str = "laptops",
    price: Decimal = Decimal("1499.99"),
    stock_qty: int = 5,
    warranty_months: int = 24,
    specs: dict[str, Any] | None = None,
) -> Product:
    return Product(
        id=product_id,
        sku=sku,
        name=name,
        category=category,
        price=price,
        stock_qty=stock_qty,
        warranty_months=warranty_months,
        specs=specs if specs is not None else {"ram_gb": 32, "storage_gb": 1000},
    )


def _make_product_record(
    *,
    product_id: int = 1,
    sku: str = "LAP-PRO-16",
    name: str = "ProBook 16 Laptop",
    category: str = "laptops",
    price: Decimal = Decimal("1499.99"),
    stock_qty: int = 5,
    warranty_months: int = 24,
    specs: dict[str, Any] | None = None,
) -> ProductRecord:
    return ProductRecord(
        id=product_id,
        sku=sku,
        name=name,
        category=category,
        price=price,
        stock_qty=stock_qty,
        warranty_months=warranty_months,
        specs=specs if specs is not None else {"ram_gb": 32},
    )


def _make_orm_order(
    *,
    order_id: int = 10,
    order_number: str = "SR-2026-1001",
    customer_id: str = "cust-1",
    status: OrderStatus = OrderStatus.DELIVERED,
    tracking_number: str | None = "TRK-12345",
    total_amount: Decimal = Decimal("299.99"),
    items: list[dict[str, Any]] | None = None,
    created_at: datetime | None = None,
    delivered_at: datetime | None = None,
) -> Order:
    return Order(
        id=order_id,
        order_number=order_number,
        customer_id=customer_id,
        status=status,
        tracking_number=tracking_number,
        total_amount=total_amount,
        items=(
            items
            if items is not None
            else [
                {"sku": "AUD-NC-1", "name": "Studio Headphones", "qty": 1, "unit_price": "299.99"}
            ]
        ),
        created_at=created_at or datetime(2026, 6, 1, 10, 0, tzinfo=UTC),
        delivered_at=delivered_at,
    )


def _make_order_record(
    *,
    order_id: int = 10,
    order_number: str = "SR-2026-1001",
    customer_id: str = "cust-1",
    status: str = "delivered",
    tracking_number: str | None = "TRK-12345",
    total_amount: Decimal = Decimal("299.99"),
    items: list[dict[str, Any]] | None = None,
    created_at: datetime | None = None,
    delivered_at: datetime | None = None,
) -> OrderRecord:
    return OrderRecord(
        id=order_id,
        order_number=order_number,
        customer_id=customer_id,
        status=status,
        tracking_number=tracking_number,
        total_amount=total_amount,
        items=(
            items
            if items is not None
            else [
                {"sku": "AUD-NC-1", "name": "Studio Headphones", "qty": 1, "unit_price": "299.99"}
            ]
        ),
        created_at=created_at or datetime(2026, 6, 1, 10, 0, tzinfo=UTC),
        delivered_at=delivered_at,
    )


def _make_orm_ticket(
    *,
    ticket_id: int = 7,
    ticket_code: str = "TCK-0007",
    thread_id: str = "thread-1",
    customer_id: str = "cust-1",
    order_number: str | None = "SR-2026-1001",
    category: str = "return",
    summary: str = "Customer requested RMA for defective headphones.",
    status: str = "open",
    created_at: datetime | None = None,
) -> SupportTicket:
    return SupportTicket(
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


def _make_ticket_record(
    *,
    ticket_id: int = 7,
    ticket_code: str = "TCK-0007",
    thread_id: str = "thread-1",
    customer_id: str = "cust-1",
    order_number: str | None = "SR-2026-1001",
    category: str = "return",
    summary: str = "Customer requested RMA for defective headphones.",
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


class _FakeProductRepository:
    def __init__(
        self,
        search_results: Sequence[ProductRecord] = (),
        sku_result: ProductRecord | None = None,
    ) -> None:
        self._search_results = list(search_results)
        self._sku_result = sku_result
        self.search_calls: list[dict[str, Any]] = []
        self.sku_calls: list[str] = []

    def search(
        self,
        *,
        query: str | None = None,
        category: str | None = None,
        max_price: Decimal | None = None,
        in_stock_only: bool = False,
        limit: int = DEFAULT_PRODUCT_SEARCH_LIMIT,
    ) -> list[ProductRecord]:
        self.search_calls.append(
            {
                "query": query,
                "category": category,
                "max_price": max_price,
                "in_stock_only": in_stock_only,
                "limit": limit,
            }
        )
        return list(self._search_results)

    def get_by_sku(self, sku: str) -> ProductRecord | None:
        self.sku_calls.append(sku)
        return self._sku_result


class _FakeOrderRepository:
    def __init__(
        self,
        orders: Sequence[OrderRecord] = (),
    ) -> None:
        self._orders = list(orders)
        self.get_calls: list[dict[str, str]] = []
        self.list_calls: list[dict[str, Any]] = []

    def get_by_order_number(
        self,
        *,
        order_number: str,
        customer_id: str,
    ) -> OrderRecord | None:
        self.get_calls.append({"order_number": order_number, "customer_id": customer_id})
        for record in self._orders:
            if (
                record.order_number.upper() == order_number.upper()
                and record.customer_id == customer_id
            ):
                return record
        return None

    def list_by_customer(
        self,
        customer_id: str,
        *,
        limit: int = DEFAULT_CUSTOMER_ORDERS_LIMIT,
    ) -> list[OrderRecord]:
        self.list_calls.append({"customer_id": customer_id, "limit": limit})
        matching = [record for record in self._orders if record.customer_id == customer_id]
        return matching[:limit]


class _FakeTicketRepository:
    def __init__(
        self,
        *,
        created_record: TicketRecord | None = None,
        records: Sequence[TicketRecord] = (),
    ) -> None:
        self._created_record = created_record
        self._records = list(records)
        self.create_calls: list[dict[str, Any]] = []
        self.get_calls: list[str] = []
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
        self.create_calls.append(
            {
                "thread_id": thread_id,
                "customer_id": customer_id,
                "category": category,
                "summary": summary,
                "order_number": order_number,
                "status": status,
            }
        )
        if self._created_record is not None:
            return self._created_record
        return _make_ticket_record(
            thread_id=thread_id,
            customer_id=customer_id,
            category=category,
            summary=summary,
            order_number=order_number,
            status=status,
        )

    def get_by_code(self, ticket_code: str) -> TicketRecord | None:
        self.get_calls.append(ticket_code)
        for record in self._records:
            if record.ticket_code.upper() == ticket_code.upper():
                return record
        return None

    def list_tickets(
        self,
        *,
        customer_id: str | None = None,
        limit: int = DEFAULT_TICKETS_LIMIT,
        offset: int = 0,
    ) -> list[TicketRecord]:
        self.list_calls.append({"customer_id": customer_id, "limit": limit, "offset": offset})
        return list(self._records)


# ---------------------------------------------------------------------------
# 1. ProductRepository & ProductService
# ---------------------------------------------------------------------------


def test_product_repository_search_compiles_parameterized_sql_and_copies_specs() -> None:
    orm_product = _make_orm_product(specs={"ram_gb": 32, "color": "silver"})
    session = _RecordingSession(scalar_results=[[orm_product]])
    repo = ProductRepository(session_factory=lambda: session)  # type: ignore[arg-type,return-value]

    records = repo.search(
        query="Pro 16",
        category=" Laptops ",
        max_price=Decimal("1999.99"),
        in_stock_only=True,
        limit=5,
    )

    assert len(records) == 1
    assert records[0].sku == "LAP-PRO-16"
    assert session.entered and session.exited

    # Verify defensive copy of JSONB specs
    orm_product.specs["color"] = "mutated"
    assert records[0].specs == {"ram_gb": 32, "color": "silver"}

    assert len(session.scalar_statements) == 1
    sql, params = _compile_pg(session.scalar_statements[0])

    # Multi-token AND filtering across name, sku, category, and specs::TEXT with ESCAPE '\'
    assert sql.count("products.name ILIKE") == 2
    assert sql.count("products.sku ILIKE") == 2
    assert sql.count("products.category ILIKE") == 2
    assert sql.count("CAST(products.specs AS TEXT) ILIKE") == 2
    assert sql.count("ESCAPE '\\'") == 8

    assert "lower(products.category) =" in sql
    assert "products.price <=" in sql
    assert "products.stock_qty >" in sql
    assert "ORDER BY CASE WHEN (products.stock_qty >" in sql
    assert "products.price ASC, products.sku ASC" in sql
    assert "LIMIT" in sql

    param_values = list(params.values())
    assert "%Pro%" in param_values
    assert "%16%" in param_values
    assert "laptops" in param_values
    assert Decimal("1999.99") in param_values
    assert 5 in param_values


def test_product_repository_search_escapes_like_metacharacters() -> None:
    session = _RecordingSession(scalar_results=[[]])
    repo = ProductRepository(session_factory=lambda: session)  # type: ignore[arg-type,return-value]

    records = repo.search(query=r"100%_off\deal")

    assert records == []
    sql, params = _compile_pg(session.scalar_statements[0])
    assert "ESCAPE '\\'" in sql
    assert r"%100\%\_off\\deal%" in params.values()


def test_product_repository_search_without_filters_omits_where_and_uses_default_limit() -> None:
    session = _RecordingSession(scalar_results=[[]])
    repo = ProductRepository(session_factory=lambda: session)  # type: ignore[arg-type,return-value]

    repo.search(query="   ", category="  ", max_price=None, in_stock_only=False)

    sql, params = _compile_pg(session.scalar_statements[0])
    assert "WHERE" not in sql
    assert "ORDER BY CASE WHEN (products.stock_qty >" in sql
    assert DEFAULT_PRODUCT_SEARCH_LIMIT in params.values()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"limit": 0},
        {"limit": -1},
        {"limit": MAX_PRODUCT_SEARCH_LIMIT + 1},
        {"limit": True},
        {"limit": False},
        {"max_price": Decimal("-0.01")},
        {"max_price": Decimal("NaN")},
        {"max_price": Decimal("Infinity")},
        {"max_price": Decimal("-Infinity")},
        {"max_price": 100},
        {"in_stock_only": "yes"},
        {"query": 123},
        {"category": 456},
    ],
)
def test_product_repository_search_rejects_invalid_arguments_before_opening_session(
    kwargs: dict[str, Any],
) -> None:
    called = False

    def _fail_factory() -> Any:
        nonlocal called
        called = True
        raise AssertionError("session_factory must not be called on invalid inputs")

    repo = ProductRepository(session_factory=_fail_factory)

    with pytest.raises(ValueError):
        repo.search(**kwargs)

    assert called is False


def test_product_repository_get_by_sku_compiles_case_insensitive_lookup_and_validates() -> None:
    orm_product = _make_orm_product(sku="LAP-PRO-16")
    session = _RecordingSession(scalar_results=[[orm_product], []])
    repo = ProductRepository(session_factory=lambda: session)  # type: ignore[arg-type,return-value]

    found = repo.get_by_sku("  LAP-PRO-16 ")
    assert found is not None
    assert found.sku == "LAP-PRO-16"

    sql, params = _compile_pg(session.scalar_statements[0])
    assert "lower(products.sku) =" in sql
    assert "lap-pro-16" in params.values()

    missing = repo.get_by_sku("UNKNOWN-SKU")
    assert missing is None

    with pytest.raises(ValueError, match="sku"):
        repo.get_by_sku("   ")


@pytest.mark.parametrize(
    ("raw_price", "expected_decimal"),
    [
        (None, None),
        (0, Decimal("0")),
        (500, Decimal("500")),
        (199.95, Decimal("199.95")),
        (Decimal("1499.99"), Decimal("1499.99")),
    ],
)
def test_product_service_search_products_normalizes_inputs_and_maps_response(
    raw_price: Decimal | float | int | None,
    expected_decimal: Decimal | None,
) -> None:
    in_stock_record = _make_product_record(product_id=1, sku="SKU-1", stock_qty=4, specs={"a": 1})
    out_of_stock_record = _make_product_record(
        product_id=2, sku="SKU-2", stock_qty=0, specs={"b": 2}
    )
    repo = _FakeProductRepository(search_results=[in_stock_record, out_of_stock_record])
    service = ProductService(repository=repo)

    results = service.search_products(
        query="   ",
        category="\t",
        max_price=raw_price,
        in_stock_only=False,
        limit=10,
    )

    assert repo.search_calls == [
        {
            "query": None,
            "category": None,
            "max_price": expected_decimal,
            "in_stock_only": False,
            "limit": 10,
        }
    ]
    assert [item.sku for item in results] == ["SKU-1", "SKU-2"]
    assert results[0].in_stock is True
    assert results[1].in_stock is False

    # Mutating response specs must not affect the source record
    results[0].specs["a"] = 999
    assert in_stock_record.specs == {"a": 1}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_price": -1},
        {"max_price": -0.01},
        {"max_price": Decimal("-0.01")},
        {"max_price": float("nan")},
        {"max_price": float("inf")},
        {"max_price": float("-inf")},
        {"max_price": Decimal("NaN")},
        {"max_price": Decimal("Infinity")},
        {"max_price": True},
        {"max_price": False},
        {"max_price": "100"},
        {"limit": 0},
        {"limit": -5},
        {"limit": MAX_PRODUCT_SEARCH_LIMIT + 1},
        {"limit": True},
        {"in_stock_only": 1},
    ],
)
def test_product_service_search_products_rejects_invalid_inputs(kwargs: dict[str, Any]) -> None:
    repo = _FakeProductRepository()
    service = ProductService(repository=repo)

    with pytest.raises(ValueError):
        service.search_products(**kwargs)

    assert repo.search_calls == []


def test_product_service_get_product_by_sku() -> None:
    record = _make_product_record(sku="MON-4K-27", stock_qty=0)
    repo = _FakeProductRepository(sku_result=record)
    service = ProductService(repository=repo)

    found = service.get_product_by_sku("  MON-4K-27  ")
    assert found is not None
    assert found.sku == "MON-4K-27"
    assert found.in_stock is False
    assert repo.sku_calls == ["MON-4K-27"]

    missing_service = ProductService(repository=_FakeProductRepository(sku_result=None))
    assert missing_service.get_product_by_sku("NO-SUCH-SKU") is None

    with pytest.raises(ValueError, match="sku"):
        service.get_product_by_sku("   ")


# ---------------------------------------------------------------------------
# 2. OrderRepository, OrderService & Return Eligibility
# ---------------------------------------------------------------------------


def test_order_repository_get_by_order_number_enforces_customer_isolation() -> None:
    orm_order = _make_orm_order(
        order_number="SR-2026-1001",
        customer_id="cust-1",
        status=OrderStatus.DELIVERED,
        items=[{"sku": "AUD-1", "name": "Headphones", "qty": 1, "unit_price": "199.99"}],
    )
    session = _RecordingSession(scalar_results=[[orm_order], []])
    repo = OrderRepository(session_factory=lambda: session)  # type: ignore[arg-type,return-value]

    record = repo.get_by_order_number(order_number="  sr-2026-1001 ", customer_id=" cust-1 ")

    assert record is not None
    assert record.status == "delivered"
    assert record.customer_id == "cust-1"

    # Verify defensive copy of JSONB items
    orm_order.items[0]["qty"] = 99
    assert record.items[0]["qty"] == 1

    sql, params = _compile_pg(session.scalar_statements[0])
    assert "upper(orders.order_number) =" in sql
    assert "orders.customer_id =" in sql
    assert "SR-2026-1001" in params.values()
    assert "cust-1" in params.values()

    assert repo.get_by_order_number(order_number="SR-2026-1001", customer_id="other-cust") is None

    with pytest.raises(ValueError, match="order_number"):
        repo.get_by_order_number(order_number="   ", customer_id="cust-1")
    with pytest.raises(ValueError, match="customer_id"):
        repo.get_by_order_number(order_number="SR-2026-1001", customer_id="   ")


def test_order_repository_list_by_customer_compiles_newest_first_ordering_and_validates() -> None:
    session = _RecordingSession(scalar_results=[[]])
    repo = OrderRepository(session_factory=lambda: session)  # type: ignore[arg-type,return-value]

    records = repo.list_by_customer(" cust-42 ", limit=15)

    assert records == []
    sql, params = _compile_pg(session.scalar_statements[0])
    assert "orders.customer_id =" in sql
    assert "ORDER BY orders.created_at DESC, orders.id DESC" in sql
    assert "LIMIT" in sql
    assert "cust-42" in params.values()
    assert 15 in params.values()

    with pytest.raises(ValueError, match="customer_id"):
        repo.list_by_customer("   ")
    for bad_limit in (0, -1, MAX_CUSTOMER_ORDERS_LIMIT + 1, True):
        with pytest.raises(ValueError, match="limit"):
            repo.list_by_customer("cust-42", limit=bad_limit)


def test_order_service_get_order_status_scoping_item_parsing_and_validation() -> None:
    ref_time = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    delivered_at = ref_time - timedelta(days=3)
    record = _make_order_record(
        order_number="SR-2026-1001",
        customer_id="cust-1",
        status="delivered",
        items=[
            {"sku": "LAP-1", "name": "Laptop", "qty": 1, "unit_price": "1299.95"},
            {"sku": "CBL-1", "name": "USB-C Cable", "qty": 2, "unit_price": "19.50"},
        ],
        delivered_at=delivered_at,
    )
    repo = _FakeOrderRepository(orders=[record])
    service = OrderService(repository=repo, clock=lambda: ref_time)

    # Matching customer succeeds and parses items with exact Decimal prices
    response = service.get_order_status(order_number=" sr-2026-1001 ", customer_id=" cust-1 ")
    assert response is not None
    assert response.order_number == "SR-2026-1001"
    assert response.items == [
        OrderItemResponse(sku="LAP-1", name="Laptop", qty=1, unit_price=Decimal("1299.95")),
        OrderItemResponse(sku="CBL-1", name="USB-C Cable", qty=2, unit_price=Decimal("19.50")),
    ]
    assert response.return_eligibility.eligible is True
    assert response.return_eligibility.opened_electronics_eligible is True
    assert response.return_eligibility.days_since_delivery == 3

    # Missing order or another customer returns None
    assert service.get_order_status(order_number="SR-2026-1001", customer_id="cust-2") is None
    assert service.get_order_status(order_number="SR-9999-9999", customer_id="cust-1") is None

    # Fail-fast validation before querying repo
    calls_before = len(repo.get_calls)
    with pytest.raises(ValueError, match="order_number"):
        service.get_order_status(order_number=" ", customer_id="cust-1")
    with pytest.raises(ValueError, match="customer_id"):
        service.get_order_status(order_number="SR-2026-1001", customer_id=" ")
    with pytest.raises(ValueError, match="reference_time"):
        service.get_order_status(
            order_number="SR-2026-1001",
            customer_id="cust-1",
            reference_time=datetime(2026, 6, 15, 12, 0),  # naive
        )
    assert len(repo.get_calls) == calls_before


def test_order_service_get_customer_orders_resolves_clock_once_and_validates() -> None:
    ref_time = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    clock_calls = 0

    def _clock() -> datetime:
        nonlocal clock_calls
        clock_calls += 1
        return ref_time

    orders = [
        _make_order_record(
            order_id=2,
            order_number="SR-2026-1002",
            customer_id="cust-1",
            delivered_at=ref_time - timedelta(days=10),
        ),
        _make_order_record(
            order_id=1,
            order_number="SR-2026-1001",
            customer_id="cust-1",
            delivered_at=ref_time - timedelta(days=45),
        ),
    ]
    repo = _FakeOrderRepository(orders=orders)
    service = OrderService(repository=repo, clock=_clock)

    results = service.get_customer_orders(" cust-1 ", limit=5)

    assert clock_calls == 1
    assert [o.order_number for o in results] == ["SR-2026-1002", "SR-2026-1001"]
    assert results[0].return_eligibility.eligible is True
    assert results[1].return_eligibility.eligible is False
    assert repo.list_calls == [{"customer_id": "cust-1", "limit": 5}]

    with pytest.raises(ValueError, match="limit"):
        service.get_customer_orders("cust-1", limit=0)
    with pytest.raises(ValueError, match="reference_time"):
        service.get_customer_orders("cust-1", reference_time=datetime(2026, 6, 15, 12, 0))


@pytest.mark.parametrize(
    (
        "days_ago",
        "expected_eligible",
        "expected_opened_eligible",
        "expect_warranty_mention",
    ),
    [
        (3, True, True, False),  # SR-2026-1001 shape
        (10, True, True, False),  # SR-2026-1002 shape
        (22, True, False, False),  # SR-2026-1003 shape
        (45, False, False, True),  # SR-2026-1004 shape
    ],
)
def test_evaluate_return_eligibility_standard_windows(
    days_ago: int,
    expected_eligible: bool,
    expected_opened_eligible: bool,
    expect_warranty_mention: bool,
) -> None:
    reference_time = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    delivered_at = reference_time - timedelta(days=days_ago)

    result = evaluate_return_eligibility(
        status="delivered",
        delivered_at=delivered_at,
        reference_time=reference_time,
    )

    assert result.eligible is expected_eligible
    assert result.opened_electronics_eligible is expected_opened_eligible
    assert result.holiday_extension_applied is False
    assert result.days_since_delivery == days_ago
    assert result.standard_return_deadline == delivered_at + timedelta(days=30)
    assert result.opened_electronics_deadline == delivered_at + timedelta(days=14)
    if expect_warranty_mention:
        assert "warranty" in result.reason.lower()


def test_evaluate_return_eligibility_exact_boundaries_and_timezone_normalization() -> None:
    delivered_plus5 = datetime(2026, 6, 1, 17, 0, tzinfo=timezone(timedelta(hours=5)))
    delivered_utc = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    # Exact 14-day boundary expressed in -07:00 timezone
    on_14d_minus7 = datetime(2026, 6, 15, 5, 0, tzinfo=timezone(timedelta(hours=-7)))
    res_on_14 = evaluate_return_eligibility(
        status="delivered",
        delivered_at=delivered_plus5,
        reference_time=on_14d_minus7,
    )
    assert res_on_14.eligible is True
    assert res_on_14.opened_electronics_eligible is True
    assert res_on_14.opened_electronics_deadline == delivered_utc + timedelta(days=14)
    assert res_on_14.standard_return_deadline == delivered_utc + timedelta(days=30)

    # 1 second past 14-day boundary
    past_14 = evaluate_return_eligibility(
        status="delivered",
        delivered_at=delivered_utc,
        reference_time=delivered_utc + timedelta(days=14, seconds=1),
    )
    assert past_14.eligible is True
    assert past_14.opened_electronics_eligible is False

    # Exact 30-day boundary
    on_30 = evaluate_return_eligibility(
        status="delivered",
        delivered_at=delivered_utc,
        reference_time=delivered_utc + timedelta(days=30),
    )
    assert on_30.eligible is True
    assert on_30.opened_electronics_eligible is False

    # 1 second past 30-day boundary
    past_30 = evaluate_return_eligibility(
        status="delivered",
        delivered_at=delivered_utc,
        reference_time=delivered_utc + timedelta(days=30, seconds=1),
    )
    assert past_30.eligible is False
    assert past_30.opened_electronics_eligible is False

    # Future delivery timestamp clamps days_since_delivery to 0
    future_delivery = evaluate_return_eligibility(
        status="delivered",
        delivered_at=delivered_utc + timedelta(days=2),
        reference_time=delivered_utc,
    )
    assert future_delivery.days_since_delivery == 0
    assert future_delivery.eligible is True


def test_evaluate_return_eligibility_holiday_extension() -> None:
    jan15_end = datetime(2027, 1, 15, 23, 59, 59, 999999, tzinfo=UTC)

    # Delivered Nov 20, checked Jan 10 -> extended through Jan 15 for both windows
    nov20 = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
    res_jan10 = evaluate_return_eligibility(
        status="delivered",
        delivered_at=nov20,
        reference_time=datetime(2027, 1, 10, 12, 0, tzinfo=UTC),
    )
    assert res_jan10.eligible is True
    assert res_jan10.opened_electronics_eligible is True
    assert res_jan10.holiday_extension_applied is True
    assert res_jan10.standard_return_deadline == jan15_end
    assert res_jan10.opened_electronics_deadline == jan15_end

    # Delivered Nov 20, checked Jan 16 -> past holiday extension
    res_jan16 = evaluate_return_eligibility(
        status="delivered",
        delivered_at=nov20,
        reference_time=datetime(2027, 1, 16, 0, 0, tzinfo=UTC),
    )
    assert res_jan16.eligible is False
    assert res_jan16.opened_electronics_eligible is False
    assert res_jan16.holiday_extension_applied is True
    assert "warranty" in res_jan16.reason.lower()

    # Delivered Dec 20, checked Jan 17:
    # standard 30d (Jan 19) > Jan 15, while opened electronics extended to Jan 15
    dec20 = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    res_jan17 = evaluate_return_eligibility(
        status="delivered",
        delivered_at=dec20,
        reference_time=datetime(2027, 1, 17, 12, 0, tzinfo=UTC),
    )
    assert res_jan17.eligible is True
    assert res_jan17.opened_electronics_eligible is False
    assert res_jan17.holiday_extension_applied is True
    assert res_jan17.standard_return_deadline == dec20 + timedelta(days=30)
    assert res_jan17.opened_electronics_deadline == jan15_end

    # Exact holiday date range boundaries: Nov 14 (no), Nov 15 (yes), Dec 24 (yes), Dec 25 (no)
    for delivered_dt, expected_holiday in [
        (datetime(2026, 11, 14, 23, 59, 59, tzinfo=UTC), False),
        (datetime(2026, 11, 15, 0, 0, 0, tzinfo=UTC), True),
        (datetime(2026, 12, 24, 23, 59, 59, tzinfo=UTC), True),
        (datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC), False),
    ]:
        boundary_res = evaluate_return_eligibility(
            status="delivered",
            delivered_at=delivered_dt,
            reference_time=delivered_dt + timedelta(days=1),
        )
        assert boundary_res.holiday_extension_applied is expected_holiday


@pytest.mark.parametrize(
    ("status", "delivered_at"),
    [
        ("processing", None),
        ("shipped", None),
        ("cancelled", None),
        ("returned", datetime(2026, 6, 1, 12, 0, tzinfo=UTC)),
        ("delivered", None),
        ("unknown_status", None),
    ],
)
def test_evaluate_return_eligibility_non_delivered_or_missing_timestamp(
    status: str,
    delivered_at: datetime | None,
) -> None:
    result = evaluate_return_eligibility(
        status=status,
        delivered_at=delivered_at,
        reference_time=datetime(2026, 6, 15, 12, 0, tzinfo=UTC),
    )

    assert result.eligible is False
    assert result.opened_electronics_eligible is False
    assert result.holiday_extension_applied is False
    assert result.days_since_delivery is None
    assert result.standard_return_deadline is None
    assert result.opened_electronics_deadline is None
    assert result.reason.strip() != ""


def test_evaluate_return_eligibility_rejects_naive_datetimes() -> None:
    aware = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    naive = datetime(2026, 6, 15, 12, 0)

    with pytest.raises(ValueError, match="reference_time"):
        evaluate_return_eligibility(status="delivered", delivered_at=aware, reference_time=naive)

    with pytest.raises(ValueError, match="delivered_at"):
        evaluate_return_eligibility(status="delivered", delivered_at=naive, reference_time=aware)


# ---------------------------------------------------------------------------
# 3. TicketRepository & TicketService
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sequence_id", "expected"),
    [
        (1, "TCK-0001"),
        (7, "TCK-0007"),
        (9999, "TCK-9999"),
        (10000, "TCK-10000"),
    ],
)
def test_format_ticket_code_valid(sequence_id: int, expected: str) -> None:
    assert format_ticket_code(sequence_id) == expected


@pytest.mark.parametrize("bad_id", [0, -1, -99, True, False, "1"])
def test_format_ticket_code_rejects_invalid_values(bad_id: Any) -> None:
    with pytest.raises(ValueError, match="sequence_id"):
        format_ticket_code(bad_id)


def test_ticket_repository_create_compiles_atomic_sequence_and_insert_returning() -> None:
    created_orm = _make_orm_ticket(
        ticket_id=7,
        ticket_code="TCK-0007",
        thread_id="thread-42",
        customer_id="cust-9",
        order_number=None,
        category="warranty",
        summary="Laptop screen flickers intermittently.",
    )
    session = _RecordingSession(
        execute_results=[7],
        scalar_results=[[created_orm]],
    )
    repo = TicketRepository(session_factory=lambda: session)  # type: ignore[arg-type,return-value]

    record = repo.create(
        thread_id="  thread-42  ",
        customer_id="  cust-9  ",
        category=" warranty ",
        summary="  Laptop screen flickers intermittently.  ",
        order_number="   ",
    )

    assert record.id == 7
    assert record.ticket_code == "TCK-0007"
    assert record.order_number is None
    assert session.entered and session.exited
    assert session.transaction.entered and session.transaction.exited

    assert len(session.executed_statements) == 1
    seq_sql, seq_params = _compile_pg(session.executed_statements[0])
    assert "nextval(CAST(pg_get_serial_sequence(" in seq_sql
    assert "AS REGCLASS))" in seq_sql
    assert "support_tickets" in seq_params.values()
    assert "id" in seq_params.values()

    assert len(session.scalar_statements) == 1
    insert_sql, insert_params = _compile_pg(session.scalar_statements[0])
    assert "INSERT INTO support_tickets" in insert_sql
    assert "RETURNING support_tickets.id" in insert_sql
    assert insert_params["id"] == 7
    assert insert_params["ticket_code"] == "TCK-0007"
    assert insert_params["thread_id"] == "thread-42"
    assert insert_params["customer_id"] == "cust-9"
    assert insert_params["order_number"] is None
    assert insert_params["category"] == "warranty"
    assert insert_params["summary"] == "Laptop screen flickers intermittently."
    assert insert_params["status"] == "open"


@pytest.mark.parametrize("bad_raw_id", [None, 0, -5, True, "7"])
def test_ticket_repository_create_raises_storage_error_on_invalid_sequence_id(
    bad_raw_id: Any,
) -> None:
    session = _RecordingSession(execute_results=[bad_raw_id])
    repo = TicketRepository(session_factory=lambda: session)  # type: ignore[arg-type,return-value]

    with pytest.raises(TicketStorageError, match="allocate"):
        repo.create(
            thread_id="thread-1",
            customer_id="cust-1",
            category="other",
            summary="Need assistance.",
        )


def test_ticket_repository_get_by_code_and_list_tickets_compile_expected_sql() -> None:
    orm_ticket = _make_orm_ticket(ticket_code="TCK-0007")
    session = _RecordingSession(scalar_results=[[orm_ticket], [], []])
    repo = TicketRepository(session_factory=lambda: session)  # type: ignore[arg-type,return-value]

    found = repo.get_by_code("  tck-0007 ")
    assert found is not None
    assert found.ticket_code == "TCK-0007"
    code_sql, code_params = _compile_pg(session.scalar_statements[0])
    assert "upper(support_tickets.ticket_code) =" in code_sql
    assert "TCK-0007" in code_params.values()

    repo.list_tickets(customer_id=" cust-42 ", limit=15, offset=30)
    filtered_sql, filtered_params = _compile_pg(session.scalar_statements[1])
    assert "support_tickets.customer_id =" in filtered_sql
    assert "ORDER BY support_tickets.created_at DESC, support_tickets.id DESC" in filtered_sql
    assert "LIMIT" in filtered_sql
    assert "OFFSET" in filtered_sql
    assert "cust-42" in filtered_params.values()
    assert 15 in filtered_params.values()
    assert 30 in filtered_params.values()

    repo.list_tickets()
    unfiltered_sql, unfiltered_params = _compile_pg(session.scalar_statements[2])
    assert "WHERE" not in unfiltered_sql
    assert "ORDER BY support_tickets.created_at DESC, support_tickets.id DESC" in unfiltered_sql
    assert DEFAULT_TICKETS_LIMIT in unfiltered_params.values()


@pytest.mark.parametrize("operation", ["create", "get_by_code", "list_tickets"])
@pytest.mark.parametrize(
    "exc",
    [
        OperationalError(
            "SELECT 1",
            {},
            Exception("FATAL: postgresql+psycopg://admin:supersecret@db:5432/shop_resolver"),
        ),
        SQLAlchemyError("database timeout"),
        DatabaseConfigurationError("DATABASE_URL is not configured"),
    ],
)
def test_ticket_repository_translates_db_errors_without_leaking_secrets(
    operation: str,
    exc: Exception,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = _RecordingSession(error=exc)
    repo = TicketRepository(session_factory=lambda: session)  # type: ignore[arg-type,return-value]

    with caplog.at_level(logging.WARNING), pytest.raises(TicketStorageError) as exc_info:
        if operation == "create":
            repo.create(
                thread_id="thread-1",
                customer_id="cust-1",
                category="return",
                summary="Defective device",
            )
        elif operation == "get_by_code":
            repo.get_by_code("TCK-0001")
        else:
            repo.list_tickets()

    combined = f"{exc_info.value}\n{caplog.text}"
    assert "supersecret" not in combined
    assert "postgresql+psycopg://" not in combined
    assert "DATABASE_URL" not in combined


def test_ticket_service_create_ticket_normalizes_and_validates() -> None:
    repo = _FakeTicketRepository()
    service = TicketService(repository=repo)

    created = service.create_ticket(
        thread_id="  thread-1  ",
        customer_id="  cust-1  ",
        category="  Return ",
        summary="  Item arrived damaged.  ",
        order_number="   ",
    )

    assert created.category == "return"
    assert created.order_number is None
    assert repo.create_calls == [
        {
            "thread_id": "thread-1",
            "customer_id": "cust-1",
            "category": "return",
            "summary": "Item arrived damaged.",
            "order_number": None,
            "status": "open",
        }
    ]

    # Accepts TicketCategory enum and strips non-blank order_number
    created_with_order = service.create_ticket(
        thread_id="thread-2",
        customer_id="cust-2",
        category=TicketCategory.WARRANTY,
        summary="Screen dead pixels",
        order_number="  SR-2026-1002  ",
    )
    assert created_with_order.order_number == "SR-2026-1002"
    assert created_with_order.category == "warranty"


@pytest.mark.parametrize(
    "overrides",
    [
        {"thread_id": "   "},
        {"thread_id": "t" * 129},
        {"customer_id": "   "},
        {"customer_id": "c" * 129},
        {"category": "billing"},
        {"summary": "   "},
        {"order_number": "o" * 65},
    ],
)
def test_ticket_service_create_ticket_rejects_invalid_payloads(overrides: dict[str, Any]) -> None:
    repo = _FakeTicketRepository()
    service = TicketService(repository=repo)
    kwargs: dict[str, Any] = {
        "thread_id": "thread-1",
        "customer_id": "cust-1",
        "category": "return",
        "summary": "Valid summary",
        "order_number": None,
    }
    kwargs.update(overrides)

    with pytest.raises(ValueError):
        service.create_ticket(**kwargs)

    assert repo.create_calls == []


def test_ticket_service_get_by_code_and_list_tickets_validation() -> None:
    record = _make_ticket_record(ticket_code="TCK-0007", customer_id="cust-1")
    repo = _FakeTicketRepository(records=[record])
    service = TicketService(repository=repo)

    found = service.get_ticket_by_code("  tck-0007  ")
    assert found is not None
    assert found.ticket_code == "TCK-0007"
    assert service.get_ticket_by_code("TCK-9999") is None

    with pytest.raises(ValueError, match="ticket_code"):
        service.get_ticket_by_code("   ")

    listed = service.list_tickets(customer_id=" cust-1 ", limit=25, offset=5)
    assert len(listed) == 1
    assert repo.list_calls == [{"customer_id": "cust-1", "limit": 25, "offset": 5}]

    for bad_kwargs in (
        {"limit": 0},
        {"limit": MAX_TICKETS_LIMIT + 1},
        {"limit": True},
        {"offset": -1},
        {"offset": True},
        {"customer_id": ""},
        {"customer_id": "   "},
    ):
        with pytest.raises(ValueError):
            service.list_tickets(**bad_kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Layer Boundary Assertions (AST)
# ---------------------------------------------------------------------------


def _collect_imported_modules(file_path: Path) -> set[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    return imported


def _find_forbidden_imports(file_path: Path, forbidden_prefixes: tuple[str, ...]) -> list[str]:
    imported = _collect_imported_modules(file_path)
    return sorted(
        module
        for module in imported
        if any(module == prefix or module.startswith(f"{prefix}.") for prefix in forbidden_prefixes)
    )


@pytest.mark.parametrize("module_name", ["product.py", "order.py", "ticket.py"])
def test_domain_services_have_no_sqlalchemy_db_or_http_imports(module_name: str) -> None:
    violations = _find_forbidden_imports(
        REPO_ROOT / "app" / "services" / module_name,
        ("sqlalchemy", "fastapi", "starlette", "app.db"),
    )
    assert violations == []


@pytest.mark.parametrize("module_name", ["product.py", "order.py", "ticket.py"])
def test_domain_schemas_have_no_db_repo_service_or_http_imports(module_name: str) -> None:
    violations = _find_forbidden_imports(
        REPO_ROOT / "app" / "schemas" / module_name,
        ("sqlalchemy", "app.db", "app.repositories", "app.services", "fastapi"),
    )
    assert violations == []


def test_tickets_api_has_no_sqlalchemy_db_or_repository_imports() -> None:
    violations = _find_forbidden_imports(
        REPO_ROOT / "app" / "api" / "v1" / "tickets.py",
        ("sqlalchemy", "app.db", "app.repositories"),
    )
    assert violations == []
