import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage, ChatMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from app.schemas.chat import ConversationMessage, MessageRole

logger = logging.getLogger(__name__)

__all__ = [
    "CheckpointTupleLike",
    "CheckpointerProtocol",
    "ConversationHistoryService",
    "ConversationStorageError",
    "MAX_THREAD_ID_LENGTH",
    "extract_conversation_messages",
    "validate_thread_id",
]

MAX_THREAD_ID_LENGTH = 128


class ConversationStorageError(RuntimeError):
    """Raised when retrieving conversation history from the checkpointer fails."""


class CheckpointTupleLike(Protocol):
    """Structural protocol representing a checkpoint tuple returned by LangGraph."""

    @property
    def checkpoint(self) -> Mapping[str, Any]: ...


class CheckpointerProtocol(Protocol):
    """Structural protocol for synchronous LangGraph checkpointers."""

    def get_tuple(self, config: RunnableConfig) -> CheckpointTupleLike | None: ...


def validate_thread_id(thread_id: str) -> str:
    """Validate and normalize a conversation thread identifier."""
    if not isinstance(thread_id, str):
        raise ValueError("thread_id must be a non-blank string.")
    normalized = thread_id.strip()
    if not normalized:
        raise ValueError("thread_id must be a non-blank string.")
    if len(normalized) > MAX_THREAD_ID_LENGTH:
        raise ValueError(f"thread_id must not exceed {MAX_THREAD_ID_LENGTH} characters.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in normalized):
        raise ValueError("thread_id must not contain control characters.")
    return normalized


def _extract_content_text(content: object) -> str:
    """Extract normalized plain text from string or multimodal block list message content."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str) and block:
                parts.append(block)
            elif isinstance(block, Mapping) and block.get("type") == "text":
                text_value = block.get("text")
                if isinstance(text_value, str):
                    parts.append(text_value)
        return "".join(parts).strip()
    return ""


def extract_conversation_messages(raw_messages: object) -> list[ConversationMessage]:
    """Filter and convert persisted LangGraph message state into user/assistant DTOs."""
    if isinstance(raw_messages, str | bytes | bytearray) or not isinstance(raw_messages, Sequence):
        return []

    messages: list[ConversationMessage] = []
    for item in raw_messages:
        if isinstance(item, HumanMessage):
            text = _extract_content_text(item.content)
            if text:
                messages.append(ConversationMessage(role=MessageRole.USER, content=text))
        elif isinstance(item, AIMessage):
            if bool(item.tool_calls):
                continue
            text = _extract_content_text(item.content)
            if text:
                messages.append(ConversationMessage(role=MessageRole.ASSISTANT, content=text))
        elif isinstance(item, ChatMessage):
            role_key = item.role.strip().lower()
            if role_key in {"user", "human"}:
                target_role = MessageRole.USER
            elif role_key in {"assistant", "ai"}:
                target_role = MessageRole.ASSISTANT
            else:
                continue
            text = _extract_content_text(item.content)
            if text:
                messages.append(ConversationMessage(role=target_role, content=text))
        elif isinstance(item, BaseMessage):
            continue
        elif isinstance(item, Mapping):
            raw_role = item.get("role") or item.get("type")
            if not isinstance(raw_role, str):
                continue
            role_key = raw_role.strip().lower()
            if role_key in {"user", "human"}:
                target_role = MessageRole.USER
            elif role_key in {"assistant", "ai"}:
                if bool(item.get("tool_calls")):
                    continue
                target_role = MessageRole.ASSISTANT
            else:
                continue
            text = _extract_content_text(item.get("content"))
            if text:
                messages.append(ConversationMessage(role=target_role, content=text))

    return messages


class ConversationHistoryService:
    """Domain service for loading persisted user/assistant conversation history."""

    def __init__(
        self,
        *,
        checkpointer: CheckpointerProtocol | None = None,
        checkpointer_factory: Callable[[], CheckpointerProtocol] | None = None,
    ) -> None:
        if (checkpointer is None) == (checkpointer_factory is None):
            raise ValueError("Provide exactly one of checkpointer or checkpointer_factory.")
        self._checkpointer = checkpointer
        self._checkpointer_factory = checkpointer_factory

    def _get_from_factory(self) -> CheckpointerProtocol:
        assert self._checkpointer_factory is not None
        return self._checkpointer_factory()

    def get_thread_history(self, thread_id: str) -> list[ConversationMessage]:
        """Retrieve chronological user/assistant conversation messages for a thread."""
        normalized_thread_id = validate_thread_id(thread_id)
        config: RunnableConfig = {"configurable": {"thread_id": normalized_thread_id}}

        try:
            saver = (
                self._checkpointer if self._checkpointer is not None else self._get_from_factory()
            )
            checkpoint_tuple = saver.get_tuple(config)
        except Exception as exc:
            logger.warning("Conversation history lookup failed (%s)", type(exc).__name__)
            raise ConversationStorageError("Conversation history storage is unavailable.") from None

        if checkpoint_tuple is None:
            return []

        checkpoint = checkpoint_tuple.checkpoint
        if not isinstance(checkpoint, Mapping):
            return []

        channel_values = checkpoint.get("channel_values")
        if not isinstance(channel_values, Mapping):
            return []

        return extract_conversation_messages(channel_values.get("messages"))
