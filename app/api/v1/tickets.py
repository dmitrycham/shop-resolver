from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.dependencies import get_ticket_service
from app.schemas.ticket import TicketResponse
from app.services.ticket import (
    DEFAULT_TICKETS_LIMIT,
    MAX_TICKETS_LIMIT,
    TicketService,
    TicketStorageError,
)

__all__ = ["list_tickets", "router"]

router = APIRouter(prefix="/api/v1", tags=["tickets"])


@router.get("/tickets", response_model=list[TicketResponse])
def list_tickets(
    service: Annotated[TicketService, Depends(get_ticket_service)],
    customer_id: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_TICKETS_LIMIT)] = DEFAULT_TICKETS_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[TicketResponse]:
    """List persisted support tickets newest-first."""
    try:
        return service.list_tickets(
            customer_id=customer_id,
            limit=limit,
            offset=offset,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except TicketStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Support tickets service is temporarily unavailable.",
        ) from exc
