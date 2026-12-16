from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Protocol

from app.repositories.order import (
    DEFAULT_CUSTOMER_ORDERS_LIMIT,
    MAX_CUSTOMER_ORDERS_LIMIT,
    OrderRecord,
)
from app.schemas.order import (
    OrderItemResponse,
    OrderResponse,
    OrderStatusLiteral,
    ReturnEligibility,
)

__all__ = [
    "DEFAULT_CUSTOMER_ORDERS_LIMIT",
    "MAX_CUSTOMER_ORDERS_LIMIT",
    "OPENED_ELECTRONICS_RETURN_WINDOW_DAYS",
    "OrderRepositoryProtocol",
    "OrderService",
    "STANDARD_RETURN_WINDOW_DAYS",
    "evaluate_return_eligibility",
]

STANDARD_RETURN_WINDOW_DAYS = 30
OPENED_ELECTRONICS_RETURN_WINDOW_DAYS = 14

_VALID_ORDER_STATUSES: dict[str, OrderStatusLiteral] = {
    "processing": "processing",
    "shipped": "shipped",
    "delivered": "delivered",
    "cancelled": "cancelled",
    "returned": "returned",
}


class OrderRepositoryProtocol(Protocol):
    """Repository contract required by ``OrderService``."""

    def get_by_order_number(
        self,
        *,
        order_number: str,
        customer_id: str,
    ) -> OrderRecord | None: ...

    def list_by_customer(
        self,
        customer_id: str,
        *,
        limit: int = DEFAULT_CUSTOMER_ORDERS_LIMIT,
    ) -> list[OrderRecord]: ...


def _ensure_aware_utc(value: datetime, *, field_name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be a timezone-aware datetime.")
    return value.astimezone(UTC)


def _resolve_reference_time(
    reference_time: datetime | None,
    clock: Callable[[], datetime],
) -> datetime:
    raw = reference_time if reference_time is not None else clock()
    return _ensure_aware_utc(raw, field_name="reference_time")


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


def _validate_order_status(status: str) -> OrderStatusLiteral:
    normalized = status.strip().lower()
    matched = _VALID_ORDER_STATUSES.get(normalized)
    if matched is None:
        raise ValueError(f"Unsupported order status: {status!r}.")
    return matched


def evaluate_return_eligibility(
    *,
    status: str,
    delivered_at: datetime | None,
    reference_time: datetime | None = None,
) -> ReturnEligibility:
    """Evaluate order return eligibility according to the store returns policy."""
    now_utc = (
        _ensure_aware_utc(reference_time, field_name="reference_time")
        if reference_time is not None
        else datetime.now(UTC)
    )
    delivered_utc = (
        _ensure_aware_utc(delivered_at, field_name="delivered_at")
        if delivered_at is not None
        else None
    )

    normalized_status = status.strip().lower() if isinstance(status, str) else ""

    if normalized_status != "delivered":
        if normalized_status == "processing":
            reason = (
                "Order is still processing and has not been delivered yet; "
                "it may be cancelled prior to shipment rather than returned."
            )
        elif normalized_status == "shipped":
            reason = (
                "Order is currently shipped and in transit; "
                "the return window begins once the order is delivered."
            )
        elif normalized_status == "cancelled":
            reason = "Cancelled orders cannot be returned."
        elif normalized_status == "returned":
            reason = "Order has already been returned."
        else:
            reason = f"Order with status {normalized_status!r} is not eligible for return."

        return ReturnEligibility(
            eligible=False,
            opened_electronics_eligible=False,
            holiday_extension_applied=False,
            days_since_delivery=None,
            standard_return_deadline=None,
            opened_electronics_deadline=None,
            reason=reason,
        )

    if delivered_utc is None:
        return ReturnEligibility(
            eligible=False,
            opened_electronics_eligible=False,
            holiday_extension_applied=False,
            days_since_delivery=None,
            standard_return_deadline=None,
            opened_electronics_deadline=None,
            reason=(
                "Order is marked delivered but has no delivery timestamp; "
                "return eligibility cannot be confirmed."
            ),
        )

    days_since_delivery = max(0, (now_utc - delivered_utc).days)
    standard_base = delivered_utc + timedelta(days=STANDARD_RETURN_WINDOW_DAYS)
    opened_base = delivered_utc + timedelta(days=OPENED_ELECTRONICS_RETURN_WINDOW_DAYS)

    holiday_start = date(delivered_utc.year, 11, 15)
    holiday_end = date(delivered_utc.year, 12, 24)
    if holiday_start <= delivered_utc.date() <= holiday_end:
        holiday_deadline = datetime(
            delivered_utc.year + 1,
            1,
            15,
            23,
            59,
            59,
            999999,
            tzinfo=UTC,
        )
        standard_deadline = max(standard_base, holiday_deadline)
        opened_deadline = max(opened_base, holiday_deadline)
        holiday_extension_applied = (standard_deadline > standard_base) or (
            opened_deadline > opened_base
        )
    else:
        standard_deadline = standard_base
        opened_deadline = opened_base
        holiday_extension_applied = False

    eligible = now_utc <= standard_deadline
    opened_electronics_eligible = now_utc <= opened_deadline

    if eligible and opened_electronics_eligible:
        if holiday_extension_applied:
            reason = (
                "Eligible for return under the Holiday Return Extension through January 15 "
                "(within both the 14-day opened laptops, monitors, and audio window and "
                "the 30-day unopened or defective return window)."
            )
        else:
            reason = (
                "Eligible for return within both the 14-day opened laptops, monitors, and audio "
                "window and the 30-day unopened or defective return window."
            )
    elif eligible:
        if holiday_extension_applied:
            reason = (
                "Eligible for return within the 30-day unopened or defective return window; "
                "past the extended January 15 window for opened laptops, monitors, and audio gear."
            )
        else:
            reason = (
                "Eligible for return within the 30-day unopened or defective return window; "
                "past the 14-day window for opened laptops, monitors, and audio gear."
            )
    else:
        if holiday_extension_applied:
            reason = (
                "Outside the Holiday Return Extension return window; "
                "hardware defects may still be covered under the warranty policy."
            )
        else:
            reason = (
                "Outside the 30-day return window; "
                "hardware defects may still be covered under the warranty policy."
            )

    return ReturnEligibility(
        eligible=eligible,
        opened_electronics_eligible=opened_electronics_eligible,
        holiday_extension_applied=holiday_extension_applied,
        days_since_delivery=days_since_delivery,
        standard_return_deadline=standard_deadline,
        opened_electronics_deadline=opened_deadline,
        reason=reason,
    )


class OrderService:
    """HTTP-agnostic service for customer-scoped order lookups and return eligibility."""

    def __init__(
        self,
        repository: OrderRepositoryProtocol,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._repository = repository
        self._clock: Callable[[], datetime] = (
            clock if clock is not None else (lambda: datetime.now(UTC))
        )

    @staticmethod
    def _to_response(record: OrderRecord, *, reference_time: datetime) -> OrderResponse:
        order_status = _validate_order_status(record.status)
        items = [OrderItemResponse.model_validate(item) for item in record.items]
        eligibility = evaluate_return_eligibility(
            status=order_status,
            delivered_at=record.delivered_at,
            reference_time=reference_time,
        )
        return OrderResponse(
            id=record.id,
            order_number=record.order_number,
            customer_id=record.customer_id,
            status=order_status,
            tracking_number=record.tracking_number,
            total_amount=record.total_amount,
            items=items,
            created_at=record.created_at,
            delivered_at=record.delivered_at,
            return_eligibility=eligibility,
        )

    def get_order_status(
        self,
        *,
        order_number: str,
        customer_id: str,
        reference_time: datetime | None = None,
    ) -> OrderResponse | None:
        """Look up a single customer-owned order and evaluate its return eligibility."""
        normalized_order_number = _validate_non_blank(order_number, field_name="order_number")
        normalized_customer_id = _validate_non_blank(customer_id, field_name="customer_id")
        now = _resolve_reference_time(reference_time, self._clock)

        record = self._repository.get_by_order_number(
            order_number=normalized_order_number,
            customer_id=normalized_customer_id,
        )
        if record is None:
            return None
        return self._to_response(record, reference_time=now)

    def get_customer_orders(
        self,
        customer_id: str,
        *,
        limit: int = DEFAULT_CUSTOMER_ORDERS_LIMIT,
        reference_time: datetime | None = None,
    ) -> list[OrderResponse]:
        """List orders belonging to ``customer_id`` newest-first with return eligibility."""
        normalized_customer_id = _validate_non_blank(customer_id, field_name="customer_id")
        validated_limit = _validate_limit(limit)
        now = _resolve_reference_time(reference_time, self._clock)

        records = self._repository.list_by_customer(
            normalized_customer_id,
            limit=validated_limit,
        )
        return [self._to_response(record, reference_time=now) for record in records]
