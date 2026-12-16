import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import cast, func, insert, select
from sqlalchemy.dialects.postgresql import REGCLASS
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import SupportTicket
from app.db.session import DatabaseConfigurationError, SessionLocal

__all__ = [
    "DEFAULT_TICKETS_LIMIT",
    "MAX_TICKETS_LIMIT",
    "TICKET_CODE_PREFIX",
    "TicketRecord",
    "TicketRepository",
    "TicketStorageError",
    "format_ticket_code",
]

logger = logging.getLogger(__name__)

DEFAULT_TICKETS_LIMIT = 50
MAX_TICKETS_LIMIT = 100
TICKET_CODE_PREFIX = "TCK-"


class TicketStorageError(RuntimeError):
    """Raised when support ticket persistence or retrieval fails."""


@dataclass(frozen=True)
class TicketRecord:
    """Immutable database snapshot of a persisted support ticket."""

    id: int
    ticket_code: str
    thread_id: str
    customer_id: str
    order_number: str | None
    category: str
    summary: str
    status: str
    created_at: datetime


def format_ticket_code(sequence_id: int) -> str:
    """Format a positive sequence identifier into a sequential ``TCK-XXXX`` ticket code."""
    if isinstance(sequence_id, bool) or not isinstance(sequence_id, int) or sequence_id <= 0:
        raise ValueError("sequence_id must be a positive integer.")
    return f"{TICKET_CODE_PREFIX}{sequence_id:04d}"


def _validate_non_blank(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-blank string.")
    return value.strip()


def _normalize_optional_order_number(order_number: str | None) -> str | None:
    if order_number is None:
        return None
    if not isinstance(order_number, str):
        raise ValueError("order_number must be a string or None.")
    stripped = order_number.strip()
    return stripped or None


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


class TicketRepository:
    """Data access layer for creating and querying ``support_tickets``."""

    def __init__(self, session_factory: Callable[[], Session] = SessionLocal) -> None:
        self._session_factory = session_factory

    @staticmethod
    def _to_record(ticket: SupportTicket) -> TicketRecord:
        return TicketRecord(
            id=ticket.id,
            ticket_code=ticket.ticket_code,
            thread_id=ticket.thread_id,
            customer_id=ticket.customer_id,
            order_number=ticket.order_number,
            category=ticket.category,
            summary=ticket.summary,
            status=ticket.status,
            created_at=ticket.created_at,
        )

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
        """Atomically allocate a sequential ticket code and insert a new support ticket."""
        normalized_thread_id = _validate_non_blank(thread_id, field_name="thread_id")
        normalized_customer_id = _validate_non_blank(customer_id, field_name="customer_id")
        normalized_category = _validate_non_blank(category, field_name="category")
        normalized_summary = _validate_non_blank(summary, field_name="summary")
        normalized_status = _validate_non_blank(status, field_name="status")
        normalized_order_number = _normalize_optional_order_number(order_number)

        try:
            with self._session_factory() as session, session.begin():
                next_id_stmt = select(
                    func.nextval(
                        cast(
                            func.pg_get_serial_sequence("support_tickets", "id"),
                            REGCLASS,
                        )
                    )
                )
                raw_id = session.execute(next_id_stmt).scalar_one_or_none()
                if not isinstance(raw_id, int) or isinstance(raw_id, bool) or raw_id <= 0:
                    raise TicketStorageError("Failed to allocate a support ticket identifier.")

                ticket_code = format_ticket_code(raw_id)
                insert_stmt = (
                    insert(SupportTicket)
                    .values(
                        id=raw_id,
                        ticket_code=ticket_code,
                        thread_id=normalized_thread_id,
                        customer_id=normalized_customer_id,
                        order_number=normalized_order_number,
                        category=normalized_category,
                        summary=normalized_summary,
                        status=normalized_status,
                    )
                    .returning(SupportTicket)
                )
                ticket = session.scalars(insert_stmt).one()
                return self._to_record(ticket)
        except (SQLAlchemyError, DatabaseConfigurationError) as exc:
            logger.warning("Ticket repository create failed (%s)", type(exc).__name__)
            raise TicketStorageError("Support ticket storage is unavailable.") from exc

    def get_by_code(self, ticket_code: str) -> TicketRecord | None:
        """Fetch a single support ticket by case-insensitive ticket code."""
        normalized_code = _validate_non_blank(ticket_code, field_name="ticket_code")
        stmt = select(SupportTicket).where(
            func.upper(SupportTicket.ticket_code) == normalized_code.upper()
        )
        try:
            with self._session_factory() as session:
                row = session.scalars(stmt).first()
        except (SQLAlchemyError, DatabaseConfigurationError) as exc:
            logger.warning("Ticket repository lookup failed (%s)", type(exc).__name__)
            raise TicketStorageError("Support ticket storage is unavailable.") from exc
        return self._to_record(row) if row is not None else None

    def list_tickets(
        self,
        *,
        customer_id: str | None = None,
        limit: int = DEFAULT_TICKETS_LIMIT,
        offset: int = 0,
    ) -> list[TicketRecord]:
        """List support tickets newest-first with optional customer filter and pagination."""
        validated_limit = _validate_limit(limit)
        validated_offset = _validate_offset(offset)
        normalized_customer_id = (
            _validate_non_blank(customer_id, field_name="customer_id")
            if customer_id is not None
            else None
        )

        stmt = select(SupportTicket)
        if normalized_customer_id is not None:
            stmt = stmt.where(SupportTicket.customer_id == normalized_customer_id)
        stmt = (
            stmt.order_by(SupportTicket.created_at.desc(), SupportTicket.id.desc())
            .offset(validated_offset)
            .limit(validated_limit)
        )

        try:
            with self._session_factory() as session:
                rows = session.scalars(stmt).all()
        except (SQLAlchemyError, DatabaseConfigurationError) as exc:
            logger.warning("Ticket repository list failed (%s)", type(exc).__name__)
            raise TicketStorageError("Support ticket storage is unavailable.") from exc
        return [self._to_record(row) for row in rows]
