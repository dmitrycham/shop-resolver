from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Order, OrderStatus
from app.db.session import SessionLocal

__all__ = [
    "DEFAULT_CUSTOMER_ORDERS_LIMIT",
    "MAX_CUSTOMER_ORDERS_LIMIT",
    "OrderRecord",
    "OrderRepository",
]

DEFAULT_CUSTOMER_ORDERS_LIMIT = 20
MAX_CUSTOMER_ORDERS_LIMIT = 100


@dataclass(frozen=True)
class OrderRecord:
    """Immutable database snapshot of a customer order."""

    id: int
    order_number: str
    customer_id: str
    status: str
    tracking_number: str | None
    total_amount: Decimal
    items: list[dict[str, Any]]
    created_at: datetime
    delivered_at: datetime | None


def _validate_non_blank(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-blank string.")
    return value.strip()


def _validate_limit(limit: int) -> int:
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
        or limit > MAX_CUSTOMER_ORDERS_LIMIT
    ):
        raise ValueError(f"limit must be an integer between 1 and {MAX_CUSTOMER_ORDERS_LIMIT}.")
    return limit


class OrderRepository:
    """Data access layer for customer-scoped ``orders`` queries."""

    def __init__(self, session_factory: Callable[[], Session] = SessionLocal) -> None:
        self._session_factory = session_factory

    @staticmethod
    def _to_record(order: Order) -> OrderRecord:
        status_value = (
            order.status.value if isinstance(order.status, OrderStatus) else str(order.status)
        )
        items_copy = [dict(item) for item in order.items]
        return OrderRecord(
            id=order.id,
            order_number=order.order_number,
            customer_id=order.customer_id,
            status=status_value,
            tracking_number=order.tracking_number,
            total_amount=order.total_amount,
            items=items_copy,
            created_at=order.created_at,
            delivered_at=order.delivered_at,
        )

    def get_by_order_number(
        self,
        *,
        order_number: str,
        customer_id: str,
    ) -> OrderRecord | None:
        """Fetch an order by number strictly scoped to ``customer_id``."""
        normalized_order_number = _validate_non_blank(order_number, field_name="order_number")
        normalized_customer_id = _validate_non_blank(customer_id, field_name="customer_id")

        stmt = select(Order).where(
            func.upper(Order.order_number) == normalized_order_number.upper(),
            Order.customer_id == normalized_customer_id,
        )
        with self._session_factory() as session:
            row = session.scalars(stmt).first()
        return self._to_record(row) if row is not None else None

    def list_by_customer(
        self,
        customer_id: str,
        *,
        limit: int = DEFAULT_CUSTOMER_ORDERS_LIMIT,
    ) -> list[OrderRecord]:
        """List orders belonging to ``customer_id``, newest first."""
        normalized_customer_id = _validate_non_blank(customer_id, field_name="customer_id")
        validated_limit = _validate_limit(limit)

        stmt = (
            select(Order)
            .where(Order.customer_id == normalized_customer_id)
            .order_by(Order.created_at.desc(), Order.id.desc())
            .limit(validated_limit)
        )
        with self._session_factory() as session:
            rows = session.scalars(stmt).all()
        return [self._to_record(row) for row in rows]
