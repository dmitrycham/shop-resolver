from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = [
    "ConversationMessage",
    "MessageRole",
]


class MessageRole(StrEnum):
    """Public conversation message roles exposed by thread history endpoints."""

    USER = "user"
    ASSISTANT = "assistant"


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
