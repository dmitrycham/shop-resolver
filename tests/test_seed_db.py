import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Self, cast

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError, ProgrammingError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import OrderStatus
from app.db.seed import (
    OrderSeed,
    ProductSeed,
    SeedSummary,
    build_seed_orders,
    build_seed_products,
    seed_database,
)
from app.db.session import DatabaseConfigurationError
from scripts import seed_db as cli_module

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_TIME = datetime(2026, 3, 15, 12, 0, 0, tzinfo=UTC)


class _FakeResult:
    """Minimal SQLAlchemy Result stand-in returning inserted key tuples."""

    def __init__(self, rows: Sequence[tuple[str]]) -> None:
        self._rows = list(rows)

    def all(self) -> list[tuple[str]]:
        return list(self._rows)


class FakePostgresStore:
    """In-memory PostgreSQL table store enforcing unique sku and order_number keys."""

    def __init__(
        self,
        *,
        initial_products: Sequence[dict[str, Any]] = (),
        initial_orders: Sequence[dict[str, Any]] = (),
        fail_on_table: str | None = None,
        failure_exc: Exception | None = None,
    ) -> None:
        self.products: dict[str, dict[str, Any]] = {
            row["sku"]: dict(row) for row in initial_products
        }
        self.orders: dict[str, dict[str, Any]] = {
            row["order_number"]: dict(row) for row in initial_orders
        }
        self.compiled_sql: list[str] = []
        self.begin_count: int = 0
        self.commit_count: int = 0
        self.rollback_count: int = 0
        self.close_count: int = 0
        self.fail_on_table = fail_on_table
        self.failure_exc = failure_exc or RuntimeError("Simulated database failure")

    def session_factory(self) -> Session:
        return cast(Session, _FakePostgresSession(self))


class _FakeTransaction:
    def __init__(self, session: "_FakePostgresSession") -> None:
        self._session = session

    def __enter__(self) -> Self:
        self._session.begin_transaction()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        if exc_type is None:
            self._session.commit_transaction()
        else:
            self._session.rollback_transaction()


class _FakePostgresSession:
    """Session stand-in supporting single-transaction commit/rollback and ON CONFLICT DO NOTHING."""

    def __init__(self, store: FakePostgresStore) -> None:
        self._store = store
        self._in_transaction = False
        self._staged_products: dict[str, dict[str, Any]] = {}
        self._staged_orders: dict[str, dict[str, Any]] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self._store.close_count += 1

    def begin(self) -> _FakeTransaction:
        return _FakeTransaction(self)

    def begin_transaction(self) -> None:
        self._store.begin_count += 1
        self._in_transaction = True
        self._staged_products = {k: dict(v) for k, v in self._store.products.items()}
        self._staged_orders = {k: dict(v) for k, v in self._store.orders.items()}

    def commit_transaction(self) -> None:
        self._store.products = self._staged_products
        self._store.orders = self._staged_orders
        self._in_transaction = False
        self._store.commit_count += 1

    def rollback_transaction(self) -> None:
        self._staged_products = {}
        self._staged_orders = {}
        self._in_transaction = False
        self._store.rollback_count += 1

    def execute(self, stmt: Any) -> _FakeResult:
        if not self._in_transaction:
            raise AssertionError("Expected statement execution inside an active transaction.")

        compiled = str(stmt.compile(dialect=postgresql.dialect()))
        self._store.compiled_sql.append(compiled)

        table_name = stmt.table.name
        if self._store.fail_on_table == table_name:
            raise self._store.failure_exc

        rows: Sequence[dict[str, Any]] = stmt._multi_values[0]
        if table_name == "products":
            return self._apply_insert(rows, self._staged_products, key_field="sku")
        if table_name == "orders":
            return self._apply_insert(rows, self._staged_orders, key_field="order_number")
        raise AssertionError(f"Unexpected target table: {table_name!r}")

    @staticmethod
    def _apply_insert(
        rows: Sequence[dict[Any, Any]],
        target: dict[str, dict[str, Any]],
        *,
        key_field: str,
    ) -> _FakeResult:
        inserted_keys: list[tuple[str]] = []
        for raw_row in rows:
            row = {
                (col.name if hasattr(col, "name") else str(col)): value
                for col, value in raw_row.items()
            }
            key = str(row[key_field])
            if key not in target:
                target[key] = row
                inserted_keys.append((key,))
        return _FakeResult(inserted_keys)


def _sample_product(
    *,
    sku: str = "SR-TST-001",
    name: str = "Test Product",
    category: str = "audio",
    price: Decimal = Decimal("49.99"),
    stock_qty: int = 10,
    warranty_months: int = 12,
    specs: dict[str, Any] | None = None,
) -> ProductSeed:
    return ProductSeed(
        sku=sku,
        name=name,
        category=category,
        price=price,
        stock_qty=stock_qty,
        warranty_months=warranty_months,
        specs={"color": "black"} if specs is None else specs,
    )


def _sample_order(
    *,
    order_number: str = "SR-2026-9001",
    customer_id: str = "cust-900",
    status: OrderStatus = OrderStatus.DELIVERED,
    tracking_number: str | None = "1Z999AA10123459999",
    total_amount: Decimal = Decimal("49.99"),
    items: list[dict[str, Any]] | None = None,
    created_at: datetime = REFERENCE_TIME - timedelta(days=5),
    delivered_at: datetime | None = REFERENCE_TIME - timedelta(days=2),
) -> OrderSeed:
    return OrderSeed(
        order_number=order_number,
        customer_id=customer_id,
        status=status,
        tracking_number=tracking_number,
        total_amount=total_amount,
        items=(
            [{"sku": "SR-TST-001", "name": "Test Product", "qty": 1, "unit_price": "49.99"}]
            if items is None
            else items
        ),
        created_at=created_at,
        delivered_at=delivered_at,
    )


# ---------------------------------------------------------------------------
# 1. Product Fixture Integrity & Knowledge Base Alignment
# ---------------------------------------------------------------------------


def test_build_seed_products_integrity_and_variety() -> None:
    products = build_seed_products()

    assert 15 <= len(products) <= 20
    assert len(products) == 18

    skus = [p.sku for p in products]
    assert len(set(skus)) == len(products)

    categories = {p.category for p in products}
    assert categories == {"audio", "laptops", "monitors", "peripherals", "accessories"}

    out_of_stock = [p for p in products if p.stock_qty == 0]
    assert len(out_of_stock) >= 1

    for product in products:
        assert product.sku.strip() == product.sku and product.sku
        assert product.name.strip() == product.name and product.name
        assert product.category.strip() == product.category and product.category
        assert isinstance(product.price, Decimal)
        assert product.price > Decimal("0.00")
        assert product.price.as_tuple().exponent == -2
        assert isinstance(product.stock_qty, int) and not isinstance(product.stock_qty, bool)
        assert product.stock_qty >= 0
        assert isinstance(product.warranty_months, int) and not isinstance(
            product.warranty_months, bool
        )
        assert product.warranty_months > 0
        assert isinstance(product.specs, dict) and len(product.specs) > 0
        # Specs must be JSON-serializable for PostgreSQL JSONB storage.
        encoded = json.dumps(product.specs)
        assert json.loads(encoded) == product.specs


@pytest.mark.parametrize(
    ("sku", "expected_category", "expected_warranty_months"),
    [
        ("SR-AUD-101", "audio", 12),
        ("SR-LAP-201", "laptops", 24),
        ("SR-ACC-301", "accessories", 18),
    ],
)
def test_build_seed_products_aligns_with_knowledge_base_manuals_and_warranty_policy(
    sku: str,
    expected_category: str,
    expected_warranty_months: int,
) -> None:
    products_by_sku = {p.sku: p for p in build_seed_products()}

    assert sku in products_by_sku
    product = products_by_sku[sku]
    assert product.category == expected_category
    assert product.warranty_months == expected_warranty_months


def test_build_seed_products_warranty_matches_category_policy() -> None:
    for product in build_seed_products():
        if product.category in {"laptops", "monitors"}:
            assert product.warranty_months == 24
        elif product.category in {"audio", "peripherals"}:
            assert product.warranty_months == 12
        elif product.category == "accessories":
            assert product.warranty_months in {12, 18}


def test_build_seed_products_returns_fresh_mutable_specs_on_each_call() -> None:
    first = build_seed_products()
    first[0].specs["mutated"] = True
    if isinstance(first[0].specs.get("codecs"), list):
        first[0].specs["codecs"].append("FAKE_CODEC")

    second = build_seed_products()
    assert "mutated" not in second[0].specs
    assert "FAKE_CODEC" not in second[0].specs.get("codecs", [])


# ---------------------------------------------------------------------------
# 2. Order Fixture Integrity & Coverage
# ---------------------------------------------------------------------------


def test_build_seed_orders_integrity_status_coverage_and_totals() -> None:
    catalog_by_sku = {p.sku: p for p in build_seed_products()}
    orders = build_seed_orders(reference_time=REFERENCE_TIME)

    assert 8 <= len(orders) <= 10
    assert len(orders) == 10

    order_numbers = [o.order_number for o in orders]
    assert len(set(order_numbers)) == len(orders)
    assert order_numbers == [f"SR-2026-10{i:02d}" for i in range(1, 11)]

    statuses = {o.status for o in orders}
    assert statuses == set(OrderStatus)

    for order in orders:
        assert order.customer_id.strip() == order.customer_id and order.customer_id
        assert len(order.items) >= 1
        assert order.created_at.tzinfo is UTC
        assert order.created_at <= REFERENCE_TIME

        computed_total = Decimal("0.00")
        for item in order.items:
            sku = item["sku"]
            assert sku in catalog_by_sku
            product = catalog_by_sku[sku]
            assert item["name"] == product.name
            assert item["unit_price"] == f"{product.price:.2f}"
            assert isinstance(item["qty"], int) and not isinstance(item["qty"], bool)
            assert item["qty"] > 0
            computed_total += Decimal(item["unit_price"]) * item["qty"]

        assert order.total_amount == computed_total

        if order.status is OrderStatus.DELIVERED:
            assert order.tracking_number is not None and order.tracking_number.strip()
            assert order.delivered_at is not None
            assert order.delivered_at.tzinfo is UTC
            assert order.created_at <= order.delivered_at <= REFERENCE_TIME
        elif order.status is OrderStatus.SHIPPED:
            assert order.tracking_number is not None and order.tracking_number.strip()
            assert order.delivered_at is None
        elif order.status in {OrderStatus.PROCESSING, OrderStatus.CANCELLED}:
            assert order.tracking_number is None
            assert order.delivered_at is None
        elif order.status is OrderStatus.RETURNED:
            assert order.tracking_number is not None and order.tracking_number.strip()
            assert order.delivered_at is not None
            assert order.delivered_at.tzinfo is UTC
            assert order.created_at <= order.delivered_at <= REFERENCE_TIME


def test_build_seed_orders_return_window_coverage() -> None:
    orders_by_number = {o.order_number: o for o in build_seed_orders(reference_time=REFERENCE_TIME)}

    within_14d = [
        orders_by_number["SR-2026-1001"],
        orders_by_number["SR-2026-1002"],
    ]
    for order in within_14d:
        assert order.status is OrderStatus.DELIVERED
        assert order.delivered_at is not None
        assert REFERENCE_TIME - order.delivered_at <= timedelta(days=14)

    between_15_and_30d = orders_by_number["SR-2026-1003"]
    assert between_15_and_30d.status is OrderStatus.DELIVERED
    assert between_15_and_30d.delivered_at is not None
    age_1003 = REFERENCE_TIME - between_15_and_30d.delivered_at
    assert timedelta(days=14) < age_1003 <= timedelta(days=30)

    over_30d = orders_by_number["SR-2026-1004"]
    assert over_30d.status is OrderStatus.DELIVERED
    assert over_30d.delivered_at is not None
    assert REFERENCE_TIME - over_30d.delivered_at > timedelta(days=30)


def test_build_seed_orders_normalizes_non_utc_reference_time_to_utc() -> None:
    plus_five = timezone(timedelta(hours=5))
    non_utc_ref = REFERENCE_TIME.astimezone(plus_five)

    utc_orders = build_seed_orders(reference_time=REFERENCE_TIME)
    converted_orders = build_seed_orders(reference_time=non_utc_ref)

    assert converted_orders == utc_orders
    for order in converted_orders:
        assert order.created_at.tzinfo is UTC
        if order.delivered_at is not None:
            assert order.delivered_at.tzinfo is UTC


def test_build_seed_orders_default_reference_time_uses_utc_now() -> None:
    before = datetime.now(UTC)
    orders = build_seed_orders()
    after = datetime.now(UTC)

    assert len(orders) == 10
    for order in orders:
        assert order.created_at.tzinfo is UTC
        assert order.created_at <= after
    newest = max(o.created_at for o in orders)
    assert newest >= before - timedelta(hours=7)


def test_build_seed_orders_returns_fresh_mutable_items_on_each_call() -> None:
    first = build_seed_orders(reference_time=REFERENCE_TIME)
    first[0].items[0]["qty"] = 999
    first[0].items.append({"sku": "MUTATED"})

    second = build_seed_orders(reference_time=REFERENCE_TIME)
    assert second[0].items[0]["qty"] == 1
    assert all(item["sku"] != "MUTATED" for item in second[0].items)


def test_build_seed_orders_rejects_naive_reference_time() -> None:
    naive = datetime(2026, 3, 15, 12, 0, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        build_seed_orders(reference_time=naive)


# ---------------------------------------------------------------------------
# 3. PostgreSQL ON CONFLICT DO NOTHING SQL Compilation & Idempotency
# ---------------------------------------------------------------------------


def test_seed_database_compiles_postgresql_on_conflict_do_nothing_returning() -> None:
    store = FakePostgresStore()

    seed_database(store.session_factory, reference_time=REFERENCE_TIME)

    assert len(store.compiled_sql) == 2
    products_sql, orders_sql = store.compiled_sql

    assert "INSERT INTO products" in products_sql
    assert "ON CONFLICT (sku) DO NOTHING" in products_sql
    assert "RETURNING products.sku" in products_sql

    assert "INSERT INTO orders" in orders_sql
    assert "ON CONFLICT (order_number) DO NOTHING" in orders_sql
    assert "RETURNING orders.order_number" in orders_sql


def test_seed_database_is_idempotent_across_repeated_runs() -> None:
    store = FakePostgresStore()

    first = seed_database(store.session_factory, reference_time=REFERENCE_TIME)
    assert first == SeedSummary(
        products_total=18,
        products_inserted=18,
        products_skipped=0,
        orders_total=10,
        orders_inserted=10,
        orders_skipped=0,
    )
    assert len(store.products) == 18
    assert len(store.orders) == 10
    assert store.begin_count == 1
    assert store.commit_count == 1
    assert store.rollback_count == 0

    second = seed_database(store.session_factory, reference_time=REFERENCE_TIME)
    assert second == SeedSummary(
        products_total=18,
        products_inserted=0,
        products_skipped=18,
        orders_total=10,
        orders_inserted=0,
        orders_skipped=10,
    )
    assert len(store.products) == 18
    assert len(store.orders) == 10
    assert store.begin_count == 2
    assert store.commit_count == 2
    assert store.rollback_count == 0


def test_seed_database_partial_preexisting_state_inserts_only_missing_rows() -> None:
    store = FakePostgresStore(
        initial_products=[
            {"sku": "SR-AUD-101", "name": "Existing Headphones"},
            {"sku": "SR-LAP-201", "name": "Existing Laptop"},
        ],
        initial_orders=[
            {"order_number": "SR-2026-1001", "customer_id": "existing-user"},
        ],
    )

    summary = seed_database(store.session_factory, reference_time=REFERENCE_TIME)

    assert summary == SeedSummary(
        products_total=18,
        products_inserted=16,
        products_skipped=2,
        orders_total=10,
        orders_inserted=9,
        orders_skipped=1,
    )
    assert len(store.products) == 18
    assert len(store.orders) == 10
    # Existing rows must not be overwritten.
    assert store.products["SR-AUD-101"]["name"] == "Existing Headphones"
    assert store.orders["SR-2026-1001"]["customer_id"] == "existing-user"


def test_seed_database_empty_custom_lists_execute_zero_inserts() -> None:
    store = FakePostgresStore()

    summary = seed_database(store.session_factory, products=[], orders=[])

    assert summary == SeedSummary(
        products_total=0,
        products_inserted=0,
        products_skipped=0,
        orders_total=0,
        orders_inserted=0,
        orders_skipped=0,
    )
    assert store.compiled_sql == []
    assert store.begin_count == 1
    assert store.commit_count == 1


def test_seed_database_defensively_copies_mutable_payloads() -> None:
    store = FakePostgresStore()
    specs: dict[str, Any] = {"color": "silver"}
    items: list[dict[str, Any]] = [
        {"sku": "SR-TST-001", "name": "Test Product", "qty": 1, "unit_price": "49.99"}
    ]
    product = _sample_product(specs=specs)
    order = _sample_order(items=items)

    seed_database(store.session_factory, products=[product], orders=[order])

    specs["color"] = "mutated"
    items[0]["qty"] = 99
    assert store.products["SR-TST-001"]["specs"]["color"] == "silver"
    assert store.orders["SR-2026-9001"]["items"][0]["qty"] == 1


# ---------------------------------------------------------------------------
# 4. Atomicity & Input Validation
# ---------------------------------------------------------------------------


def test_seed_database_rolls_back_products_when_order_insert_fails() -> None:
    store = FakePostgresStore(
        fail_on_table="orders",
        failure_exc=RuntimeError("Simulated orders insert failure"),
    )

    with pytest.raises(RuntimeError, match="Simulated orders insert failure"):
        seed_database(store.session_factory, reference_time=REFERENCE_TIME)

    assert store.begin_count == 1
    assert store.commit_count == 0
    assert store.rollback_count == 1
    assert store.close_count == 1
    assert store.products == {}
    assert store.orders == {}


@pytest.mark.parametrize(
    ("products", "error_pattern"),
    [
        ([_sample_product(sku="   ")], "sku"),
        ([_sample_product(name="")], "name"),
        ([_sample_product(category="\t")], "category"),
        ([_sample_product(sku="SR-DUP-1"), _sample_product(sku="SR-DUP-1")], "Duplicate"),
        ([_sample_product(price=Decimal("0.00"))], "price"),
        ([_sample_product(price=Decimal("-10.00"))], "price"),
        ([_sample_product(price=Decimal("NaN"))], "price"),
        ([_sample_product(price=Decimal("Infinity"))], "price"),
        ([_sample_product(stock_qty=-1)], "stock_qty"),
        ([_sample_product(stock_qty=cast(int, True))], "stock_qty"),
        ([_sample_product(warranty_months=0)], "warranty_months"),
        ([_sample_product(warranty_months=-6)], "warranty_months"),
        ([_sample_product(warranty_months=cast(int, True))], "warranty_months"),
    ],
)
def test_seed_database_rejects_invalid_products_before_opening_session(
    products: Sequence[ProductSeed],
    error_pattern: str,
) -> None:
    factory_called = False

    def _forbidden_factory() -> Session:
        nonlocal factory_called
        factory_called = True
        raise AssertionError("session_factory must not be called on validation failure")

    with pytest.raises(ValueError, match=error_pattern):
        seed_database(_forbidden_factory, products=products, orders=[])

    assert factory_called is False


@pytest.mark.parametrize(
    ("orders", "error_pattern"),
    [
        ([_sample_order(order_number="  ")], "order_number"),
        ([_sample_order(customer_id="")], "customer_id"),
        (
            [
                _sample_order(order_number="SR-DUP-1"),
                _sample_order(order_number="SR-DUP-1"),
            ],
            "Duplicate",
        ),
        ([_sample_order(items=[])], "at least one item"),
        ([_sample_order(total_amount=Decimal("0.00"))], "total_amount"),
        ([_sample_order(total_amount=Decimal("-5.00"))], "total_amount"),
        ([_sample_order(total_amount=Decimal("NaN"))], "total_amount"),
        ([_sample_order(total_amount=Decimal("Infinity"))], "total_amount"),
        (
            [_sample_order(created_at=datetime(2026, 3, 10, 12, 0, 0))],
            "timezone-aware",
        ),
        (
            [_sample_order(delivered_at=datetime(2026, 3, 12, 12, 0, 0))],
            "timezone-aware",
        ),
        (
            [
                _sample_order(
                    created_at=REFERENCE_TIME - timedelta(days=2),
                    delivered_at=REFERENCE_TIME - timedelta(days=5),
                )
            ],
            "earlier than created_at",
        ),
        (
            [_sample_order(status=OrderStatus.DELIVERED, delivered_at=None)],
            "must specify delivered_at",
        ),
        (
            [
                _sample_order(
                    status=OrderStatus.PROCESSING,
                    tracking_number=None,
                    delivered_at=REFERENCE_TIME - timedelta(days=1),
                )
            ],
            "must not specify delivered_at",
        ),
        (
            [
                _sample_order(
                    status=OrderStatus.SHIPPED,
                    delivered_at=REFERENCE_TIME - timedelta(days=1),
                )
            ],
            "must not specify delivered_at",
        ),
        (
            [
                _sample_order(
                    status=OrderStatus.CANCELLED,
                    tracking_number=None,
                    delivered_at=REFERENCE_TIME - timedelta(days=1),
                )
            ],
            "must not specify delivered_at",
        ),
    ],
)
def test_seed_database_rejects_invalid_orders_before_opening_session(
    orders: Sequence[OrderSeed],
    error_pattern: str,
) -> None:
    factory_called = False

    def _forbidden_factory() -> Session:
        nonlocal factory_called
        factory_called = True
        raise AssertionError("session_factory must not be called on validation failure")

    with pytest.raises(ValueError, match=error_pattern):
        seed_database(_forbidden_factory, products=[], orders=orders)

    assert factory_called is False


def test_seed_database_rejects_naive_reference_time_even_with_custom_orders() -> None:
    factory_called = False

    def _forbidden_factory() -> Session:
        nonlocal factory_called
        factory_called = True
        raise AssertionError("session_factory must not be called on invalid reference_time")

    naive = datetime(2026, 3, 15, 12, 0, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        seed_database(_forbidden_factory, reference_time=naive, products=[], orders=[])

    assert factory_called is False


def test_seed_database_allows_zero_stock_and_equal_delivered_and_created_timestamps() -> None:
    store = FakePostgresStore()
    timestamp = REFERENCE_TIME - timedelta(days=1)

    summary = seed_database(
        store.session_factory,
        products=[_sample_product(stock_qty=0)],
        orders=[_sample_order(created_at=timestamp, delivered_at=timestamp)],
    )

    assert summary == SeedSummary(
        products_total=1,
        products_inserted=1,
        products_skipped=0,
        orders_total=1,
        orders_inserted=1,
        orders_skipped=0,
    )


# ---------------------------------------------------------------------------
# 5. CLI (scripts/seed_db.py)
# ---------------------------------------------------------------------------


def test_cli_main_prints_summary_and_returns_zero(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = SeedSummary(
        products_total=18,
        products_inserted=16,
        products_skipped=2,
        orders_total=10,
        orders_inserted=9,
        orders_skipped=1,
    )
    monkeypatch.setattr(cli_module, "seed_database", lambda: expected)

    exit_code = cli_module.main([])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.strip() == (
        "Database seed complete: "
        "products (inserted=16, skipped=2, total=18), "
        "orders (inserted=9, skipped=1, total=10)"
    )


@pytest.mark.parametrize(
    ("error", "expected_stderr_fragment"),
    [
        (
            DatabaseConfigurationError("DATABASE_URL is required"),
            "Database seeding failed: DATABASE_URL is required",
        ),
        (
            ValueError("Duplicate product sku in seed batch"),
            "Database seeding failed: Duplicate product sku in seed batch",
        ),
    ],
)
def test_cli_main_returns_one_on_configuration_and_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    expected_stderr_fragment: str,
) -> None:
    def _failing_seed() -> SeedSummary:
        raise error

    monkeypatch.setattr(cli_module, "seed_database", _failing_seed)

    exit_code = cli_module.main([])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert expected_stderr_fragment in captured.err


@pytest.mark.parametrize(
    ("error", "expected_type_name"),
    [
        (
            OperationalError(
                "INSERT INTO products ...",
                {},
                Exception(
                    "connection failed for postgresql+psycopg://secret_user:s3cr3t_pw@db.internal:5432/shop"
                ),
            ),
            "OperationalError",
        ),
        (
            ProgrammingError(
                "INSERT INTO orders ...",
                {},
                Exception(
                    "relation orders does not exist (dsn=postgresql://admin:topsecret@10.0.0.5/db)"
                ),
            ),
            "ProgrammingError",
        ),
        (
            SQLAlchemyError("postgresql+psycopg://user:password123@host:5432/dbname"),
            "SQLAlchemyError",
        ),
    ],
)
def test_cli_main_sanitizes_sqlalchemy_errors_and_never_leaks_credentials(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: SQLAlchemyError,
    expected_type_name: str,
) -> None:
    def _failing_seed() -> SeedSummary:
        raise error

    monkeypatch.setattr(cli_module, "seed_database", _failing_seed)

    exit_code = cli_module.main([])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"Database seeding failed ({expected_type_name})." in captured.err
    assert "DATABASE_URL" in captured.err
    for leaked_fragment in (
        "secret_user",
        "s3cr3t_pw",
        "topsecret",
        "password123",
        "postgresql://",
        "postgresql+psycopg://",
        "db.internal",
    ):
        assert leaked_fragment not in captured.err


def test_cli_help_exits_cleanly_with_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_module.main(["--help"])

    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "usage:" in captured.out.lower()
    assert "seed" in captured.out.lower()


def test_cli_unknown_flag_exits_with_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_module.main(["--reset"])

    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "unrecognized arguments" in captured.err


def test_cli_script_runs_directly_with_help_flag() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "seed_db.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert result.stderr == ""
    assert "usage:" in result.stdout.lower()
