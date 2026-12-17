from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, status

from app.api.dependencies import get_chat_service, get_conversation_history_service
from app.schemas.chat import ChatRequest, ChatResponse, ConversationMessage
from app.services.chat import (
    MAX_THREAD_ID_LENGTH,
    ChatExecutionError,
    ChatService,
    ConversationHistoryService,
    ConversationStorageError,
    ThreadOwnershipError,
)

__all__ = ["chat", "get_thread_history", "router"]

router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatResponse:
    """Execute a synchronous multi-turn chat completion."""
    try:
        return service.chat(payload)
    except ThreadOwnershipError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Thread belongs to a different customer.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (ConversationStorageError, ChatExecutionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat assistant service is temporarily unavailable.",
        ) from exc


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
