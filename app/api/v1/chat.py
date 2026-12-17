from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, status

from app.api.dependencies import get_conversation_history_service
from app.schemas.chat import ConversationMessage
from app.services.chat import (
    MAX_THREAD_ID_LENGTH,
    ConversationHistoryService,
    ConversationStorageError,
)

__all__ = ["get_thread_history", "router"]

router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.get("/threads/{thread_id}/history", response_model=list[ConversationMessage])
def get_thread_history(
    thread_id: Annotated[str, Path(min_length=1, max_length=MAX_THREAD_ID_LENGTH)],
    service: Annotated[
        ConversationHistoryService,
        Depends(get_conversation_history_service),
    ],
) -> list[ConversationMessage]:
    """Retrieve persisted user/assistant conversation history for a thread."""
    try:
        return service.get_thread_history(thread_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except ConversationStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation history service is temporarily unavailable.",
        ) from exc
