from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

__all__ = [
    "OrderItemResponse",
    "OrderResponse",
    "OrderStatusLiteral",
    "ReturnEligibility",
]

OrderStatusLiteral = Literal["processing", "shipped", "delivered", "cancelled", "returned"]


class OrderItemResponse(BaseModel):
    """Line item included in a customer order."""

    model_config = ConfigDict(frozen=True)

    sku: str
    name: str
    qty: int
    unit_price: Decimal


class ReturnEligibility(BaseModel):
    """Evaluated return-window eligibility derived from the store returns policy."""

    model_config = ConfigDict(frozen=True)

    eligible: bool
    opened_electronics_eligible: bool
    holiday_extension_applied: bool
    days_since_delivery: int | None
    standard_return_deadline: datetime | None
    opened_electronics_deadline: datetime | None
    reason: str


class OrderResponse(BaseModel):
    """Domain response representation of a customer order with return eligibility."""

    model_config = ConfigDict(frozen=True)

    id: int
    order_number: str
    customer_id: str
    status: OrderStatusLiteral
    tracking_number: str | None
    total_amount: Decimal
    items: list[OrderItemResponse]
    created_at: datetime
    delivered_at: datetime | None
    return_eligibility: ReturnEligibility
