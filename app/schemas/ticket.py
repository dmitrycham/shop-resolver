from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, field_validator

__all__ = [
    "TicketCategory",
    "TicketCreate",
    "TicketResponse",
    "TicketStatus",
]


class TicketCategory(StrEnum):
    """Allowed support ticket escalation categories."""

    RETURN = "return"
    WARRANTY = "warranty"
    DELIVERY = "delivery"
    OTHER = "other"


class TicketStatus(StrEnum):
    """Allowed support ticket lifecycle statuses."""

    OPEN = "open"
    IN_PROGRESS = "in_progress"
    RESOLVED = "resolved"
    CLOSED = "closed"


class TicketCreate(BaseModel):
    """Validated payload for creating a customer support ticket."""

    model_config = ConfigDict(frozen=True)

    thread_id: str
    customer_id: str
    category: TicketCategory
    summary: str
    order_number: str | None = None

    @field_validator("thread_id")
    @classmethod
    def _validate_thread_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("thread_id must be a non-blank string.")
        if len(stripped) > 128:
            raise ValueError("thread_id must be at most 128 characters.")
        return stripped

    @field_validator("customer_id")
    @classmethod
    def _validate_customer_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("customer_id must be a non-blank string.")
        if len(stripped) > 128:
            raise ValueError("customer_id must be at most 128 characters.")
        return stripped

    @field_validator("summary")
    @classmethod
    def _validate_summary(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("summary must be a non-blank string.")
        return stripped

    @field_validator("category", mode="before")
    @classmethod
    def _normalize_category(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("order_number", mode="before")
    @classmethod
    def _normalize_order_number(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            if len(stripped) > 64:
                raise ValueError("order_number must be at most 64 characters.")
            return stripped
        return value


class TicketResponse(BaseModel):
    """Domain response representation of a persisted support ticket."""

    model_config = ConfigDict(frozen=True)

    id: int
    ticket_code: str
    thread_id: str
    customer_id: str
    order_number: str | None
    category: str
    summary: str
    status: str
    created_at: datetime
