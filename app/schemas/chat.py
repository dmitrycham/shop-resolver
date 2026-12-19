from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "FORBIDDEN_THREAD_ID_CHARS",
    "MAX_CHAT_MESSAGE_LENGTH",
    "MAX_IDENTIFIER_LENGTH",
    "ChatRequest",
    "ChatResponse",
    "ChatStreamDonePayload",
    "ChatStreamErrorPayload",
    "ChatStreamEvent",
    "ChatStreamMetaPayload",
    "ChatStreamPayload",
    "ChatStreamReplacePayload",
    "ChatStreamTokenPayload",
    "ConversationMessage",
    "IntentClassification",
    "IntentType",
    "MessageRole",
    "StreamEventType",
]

MAX_CHAT_MESSAGE_LENGTH = 4000
MAX_IDENTIFIER_LENGTH = 128
FORBIDDEN_THREAD_ID_CHARS = frozenset("/\\?#%")


def _validate_identifier(value: str, *, field_name: str) -> str:
    """Validate and normalize a non-blank identifier without ASCII control characters."""
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must be a non-blank string.")
    if len(normalized) > MAX_IDENTIFIER_LENGTH:
        raise ValueError(f"{field_name} must not exceed {MAX_IDENTIFIER_LENGTH} characters.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in normalized):
        raise ValueError(f"{field_name} must not contain control characters.")
    return normalized


def _validate_thread_id_value(value: str) -> str:
    """Validate and normalize a URL-path-safe conversation thread identifier."""
    normalized = _validate_identifier(value, field_name="thread_id")
    if any(ch in FORBIDDEN_THREAD_ID_CHARS for ch in normalized):
        raise ValueError(
            "thread_id must be URL-path safe and must not contain '/', '\\', '?', '#', or '%'."
        )
    if normalized in {".", ".."}:
        raise ValueError("thread_id must not be '.' or '..'.")
    return normalized


def _normalize_intent_value(value: object) -> object:
    """Trim and lowercase string intent inputs before enum validation."""
    if isinstance(value, str):
        return value.strip().lower()
    return value


def _normalize_ticket_code_value(value: object) -> str | None:
    """Normalize optional ticket codes, converting blank strings to None."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    raise ValueError("ticket_code must be a string or None.")


def _normalize_sources_value(value: object) -> list[str]:
    """Validate, trim, and deduplicate source labels while preserving order."""
    if value is None:
        return []
    if isinstance(value, str | bytes | bytearray) or not isinstance(value, Sequence):
        raise ValueError("sources must be a sequence of strings.")
    seen: set[str] = set()
    normalized: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError("sources must contain only strings.")
        stripped = item.strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            normalized.append(stripped)
    return normalized


class MessageRole(StrEnum):
    """Public conversation message roles exposed by thread history endpoints."""

    USER = "user"
    ASSISTANT = "assistant"


class IntentType(StrEnum):
    """Supported customer intent classes routed by the chat StateGraph."""

    POLICY_FAQ = "policy_faq"
    ORDER_SUPPORT = "order_support"
    CATALOG_QUERY = "catalog_query"
    OUT_OF_SCOPE = "out_of_scope"


class IntentClassification(BaseModel):
    """Structured output schema produced by the LangGraph intent router."""

    model_config = ConfigDict(frozen=True)

    intent: IntentType = Field(
        description=(
            "Classified customer intent: 'policy_faq' for store policies, shipping, returns, "
            "warranty, payment FAQs, and device manuals; 'order_support' for order status, "
            "tracking, purchase history, return requests, warranty claims, and support tickets; "
            "'catalog_query' for product search, pricing, stock availability, and specs; "
            "'out_of_scope' for unrelated topics outside Shop Resolver Electronics."
        )
    )

    @field_validator("intent", mode="before")
    @classmethod
    def _normalize_intent(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value


class ConversationMessage(BaseModel):
    """Immutable user or assistant message entry in a conversation thread."""

    model_config = ConfigDict(frozen=True)

    role: MessageRole
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("content must not be blank.")
        return stripped


class ChatRequest(BaseModel):
    """Request payload for ``POST /api/v1/chat``."""

    model_config = ConfigDict(frozen=True)

    message: str = Field(min_length=1, max_length=MAX_CHAT_MESSAGE_LENGTH)
    thread_id: str = Field(min_length=1, max_length=MAX_IDENTIFIER_LENGTH)
    customer_id: str = Field(min_length=1, max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("message")
    @classmethod
    def _validate_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must be a non-blank string.")
        if "\x00" in stripped:
            raise ValueError("message must not contain NUL characters.")
        return stripped

    @field_validator("thread_id")
    @classmethod
    def _validate_thread_id(cls, value: str) -> str:
        return _validate_thread_id_value(value)

    @field_validator("customer_id")
    @classmethod
    def _validate_customer_id(cls, value: str) -> str:
        return _validate_identifier(value, field_name="customer_id")


class ChatResponse(BaseModel):
    """Validated response payload returned by ``POST /api/v1/chat``."""

    model_config = ConfigDict(frozen=True)

    thread_id: str = Field(min_length=1, max_length=MAX_IDENTIFIER_LENGTH)
    intent: IntentType
    answer: str = Field(min_length=1)
    ticket_code: str | None = None
    sources: list[str] = Field(default_factory=list)

    @field_validator("thread_id")
    @classmethod
    def _validate_thread_id(cls, value: str) -> str:
        return _validate_thread_id_value(value)

    @field_validator("intent", mode="before")
    @classmethod
    def _normalize_intent(cls, value: object) -> object:
        return _normalize_intent_value(value)

    @field_validator("answer")
    @classmethod
    def _validate_answer(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("answer must not be blank.")
        return stripped

    @field_validator("ticket_code", mode="before")
    @classmethod
    def _normalize_ticket_code(cls, value: object) -> str | None:
        return _normalize_ticket_code_value(value)

    @field_validator("sources", mode="before")
    @classmethod
    def _normalize_sources(cls, value: object) -> list[str]:
        return _normalize_sources_value(value)


class StreamEventType(StrEnum):
    """Server-Sent Events (SSE) event names emitted by ``POST /api/v1/chat/stream``."""

    TOKEN = "token"
    REPLACE = "replace"
    META = "meta"
    DONE = "done"
    ERROR = "error"


class ChatStreamTokenPayload(BaseModel):
    """Incremental assistant text token payload preserving exact whitespace."""

    model_config = ConfigDict(frozen=True)

    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("content must not contain NUL characters.")
        return value


class ChatStreamReplacePayload(BaseModel):
    """Authoritative full assistant answer replacing previously streamed tokens."""

    model_config = ConfigDict(frozen=True)

    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("content must not be blank.")
        if "\x00" in stripped:
            raise ValueError("content must not contain NUL characters.")
        return stripped


class ChatStreamMetaPayload(BaseModel):
    """Final turn metadata payload emitted once after all assistant tokens."""

    model_config = ConfigDict(frozen=True)

    thread_id: str = Field(min_length=1, max_length=MAX_IDENTIFIER_LENGTH)
    intent: IntentType
    ticket_code: str | None = None
    sources: list[str] = Field(default_factory=list)

    @field_validator("thread_id")
    @classmethod
    def _validate_thread_id(cls, value: str) -> str:
        return _validate_thread_id_value(value)

    @field_validator("intent", mode="before")
    @classmethod
    def _normalize_intent(cls, value: object) -> object:
        return _normalize_intent_value(value)

    @field_validator("ticket_code", mode="before")
    @classmethod
    def _normalize_ticket_code(cls, value: object) -> str | None:
        return _normalize_ticket_code_value(value)

    @field_validator("sources", mode="before")
    @classmethod
    def _normalize_sources(cls, value: object) -> list[str]:
        return _normalize_sources_value(value)


class ChatStreamDonePayload(BaseModel):
    """Terminal stream completion payload identifying the completed thread."""

    model_config = ConfigDict(frozen=True)

    thread_id: str = Field(min_length=1, max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("thread_id")
    @classmethod
    def _validate_thread_id(cls, value: str) -> str:
        return _validate_thread_id_value(value)


class ChatStreamErrorPayload(BaseModel):
    """Sanitized mid-stream error payload emitted when generation fails after stream start."""

    model_config = ConfigDict(frozen=True)

    detail: str = Field(min_length=1)

    @field_validator("detail")
    @classmethod
    def _validate_detail(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("detail must not be blank.")
        return stripped


type ChatStreamPayload = (
    ChatStreamTokenPayload
    | ChatStreamReplacePayload
    | ChatStreamMetaPayload
    | ChatStreamDonePayload
    | ChatStreamErrorPayload
)

_STREAM_EVENT_PAYLOAD_TYPES: dict[StreamEventType, type[BaseModel]] = {
    StreamEventType.TOKEN: ChatStreamTokenPayload,
    StreamEventType.REPLACE: ChatStreamReplacePayload,
    StreamEventType.META: ChatStreamMetaPayload,
    StreamEventType.DONE: ChatStreamDonePayload,
    StreamEventType.ERROR: ChatStreamErrorPayload,
}


class ChatStreamEvent(BaseModel):
    """Validated Server-Sent Events (SSE) event envelope for chat streaming."""

    model_config = ConfigDict(frozen=True)

    event: StreamEventType
    data: ChatStreamPayload

    @model_validator(mode="before")
    @classmethod
    def _select_payload_model_for_event(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        raw_event = value.get("event")
        raw_data = value.get("data")
        if isinstance(raw_data, BaseModel) or raw_data is None:
            return value
        if isinstance(raw_event, StreamEventType):
            resolved_event = raw_event
        elif isinstance(raw_event, str):
            try:
                resolved_event = StreamEventType(raw_event)
            except ValueError:
                return value
        else:
            return value
        expected_type = _STREAM_EVENT_PAYLOAD_TYPES.get(resolved_event)
        if expected_type is None:
            return value
        return {
            **value,
            "event": resolved_event,
            "data": expected_type.model_validate(raw_data),
        }

    @model_validator(mode="after")
    def _validate_event_payload_match(self) -> Self:
        expected_type = _STREAM_EVENT_PAYLOAD_TYPES[self.event]
        if not isinstance(self.data, expected_type):
            raise ValueError(
                f"event '{self.event.value}' requires a {expected_type.__name__} payload."
            )
        return self

    def to_sse(self) -> str:
        """Serialize this event into a single spec-compliant SSE frame."""
        return f"event: {self.event.value}\ndata: {self.data.model_dump_json()}\n\n"
