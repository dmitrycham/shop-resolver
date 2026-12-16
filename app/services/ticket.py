from typing import Protocol

from app.repositories.ticket import (
    DEFAULT_TICKETS_LIMIT,
    MAX_TICKETS_LIMIT,
    TicketRecord,
    TicketStorageError,
)
from app.schemas.ticket import TicketCategory, TicketCreate, TicketResponse

__all__ = [
    "DEFAULT_TICKETS_LIMIT",
    "MAX_TICKETS_LIMIT",
    "TicketRepositoryProtocol",
    "TicketService",
    "TicketStorageError",
]


class TicketRepositoryProtocol(Protocol):
    """Repository contract required by ``TicketService``."""

    def create(
        self,
        *,
        thread_id: str,
        customer_id: str,
        category: str,
        summary: str,
        order_number: str | None = None,
        status: str = "open",
    ) -> TicketRecord: ...

    def get_by_code(self, ticket_code: str) -> TicketRecord | None: ...

    def list_tickets(
        self,
        *,
        customer_id: str | None = None,
        limit: int = DEFAULT_TICKETS_LIMIT,
        offset: int = 0,
    ) -> list[TicketRecord]: ...


def _validate_non_blank(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-blank string.")
    return value.strip()


def _validate_limit(limit: int) -> int:
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
        or limit > MAX_TICKETS_LIMIT
    ):
        raise ValueError(f"limit must be an integer between 1 and {MAX_TICKETS_LIMIT}.")
    return limit


def _validate_offset(offset: int) -> int:
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a non-negative integer.")
    return offset


class TicketService:
    """HTTP-agnostic service for creating and querying support tickets."""

    def __init__(self, repository: TicketRepositoryProtocol) -> None:
        self._repository = repository

    @staticmethod
    def _to_response(record: TicketRecord) -> TicketResponse:
        return TicketResponse(
            id=record.id,
            ticket_code=record.ticket_code,
            thread_id=record.thread_id,
            customer_id=record.customer_id,
            order_number=record.order_number,
            category=record.category,
            summary=record.summary,
            status=record.status,
            created_at=record.created_at,
        )

    def create_ticket(
        self,
        *,
        thread_id: str,
        customer_id: str,
        category: TicketCategory | str,
        summary: str,
        order_number: str | None = None,
    ) -> TicketResponse:
        """Validate ticket input, persist a new support ticket, and return its representation."""
        payload = TicketCreate.model_validate(
            {
                "thread_id": thread_id,
                "customer_id": customer_id,
                "category": category,
                "summary": summary,
                "order_number": order_number,
            }
        )
        record = self._repository.create(
            thread_id=payload.thread_id,
            customer_id=payload.customer_id,
            category=payload.category.value,
            summary=payload.summary,
            order_number=payload.order_number,
        )
        return self._to_response(record)

    def get_ticket_by_code(self, ticket_code: str) -> TicketResponse | None:
        """Look up a support ticket by its sequential ticket code."""
        normalized_code = _validate_non_blank(ticket_code, field_name="ticket_code")
        record = self._repository.get_by_code(normalized_code)
        return self._to_response(record) if record is not None else None

    def list_tickets(
        self,
        *,
        customer_id: str | None = None,
        limit: int = DEFAULT_TICKETS_LIMIT,
        offset: int = 0,
    ) -> list[TicketResponse]:
        """List support tickets newest-first with optional customer filtering and pagination."""
        validated_limit = _validate_limit(limit)
        validated_offset = _validate_offset(offset)
        normalized_customer_id = (
            _validate_non_blank(customer_id, field_name="customer_id")
            if customer_id is not None
            else None
        )

        records = self._repository.list_tickets(
            customer_id=normalized_customer_id,
            limit=validated_limit,
            offset=validated_offset,
        )
        return [self._to_response(record) for record in records]
