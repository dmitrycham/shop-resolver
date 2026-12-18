from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda

from app.ai.prompts import build_conversation_summary_messages
from app.core.config import Settings, settings

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_SUMMARY_KEEP_MESSAGES",
    "DEFAULT_SUMMARY_TRIGGER_MESSAGES",
    "DEFAULT_SUMMARY_TRIGGER_TOKENS",
    "MAX_SUMMARY_CHARS",
    "MAX_TRANSCRIPT_MESSAGE_CHARS",
    "SummarizationConfig",
    "estimate_message_tokens",
    "estimate_messages_tokens",
    "format_messages_for_summary",
    "normalize_summarized_count",
    "select_messages_to_summarize",
    "should_summarize_messages",
    "summarize_conversation_turn",
    "with_model_fallback",
]

DEFAULT_SUMMARY_TRIGGER_MESSAGES = 12
DEFAULT_SUMMARY_TRIGGER_TOKENS = 3000
DEFAULT_SUMMARY_KEEP_MESSAGES = 6
MAX_SUMMARY_CHARS = 2000
MAX_TRANSCRIPT_MESSAGE_CHARS = 800


def _validate_int_field(name: str, value: object, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


@dataclass(frozen=True)
class SummarizationConfig:
    """Thresholds controlling rolling conversation summarization."""

    trigger_messages: int = DEFAULT_SUMMARY_TRIGGER_MESSAGES
    trigger_tokens: int = DEFAULT_SUMMARY_TRIGGER_TOKENS
    keep_messages: int = DEFAULT_SUMMARY_KEEP_MESSAGES
    max_summary_chars: int = MAX_SUMMARY_CHARS

    def __post_init__(self) -> None:
        _validate_int_field("trigger_messages", self.trigger_messages, minimum=2)
        _validate_int_field("trigger_tokens", self.trigger_tokens, minimum=200)
        _validate_int_field("keep_messages", self.keep_messages, minimum=2)
        _validate_int_field("max_summary_chars", self.max_summary_chars, minimum=200)
        if self.keep_messages >= self.trigger_messages:
            raise ValueError("keep_messages must be smaller than trigger_messages.")

    @classmethod
    def from_settings(cls, app_settings: Settings | None = None) -> SummarizationConfig:
        """Build a ``SummarizationConfig`` from application runtime settings."""
        cfg = app_settings if app_settings is not None else settings
        return cls(
            trigger_messages=cfg.summary_trigger_messages,
            trigger_tokens=cfg.summary_trigger_tokens,
            keep_messages=cfg.summary_keep_messages,
        )


def _extract_message_text(message: BaseMessage) -> str:
    """Extract normalized plain text from string or multimodal list message content."""
    content: object = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str) and block:
                parts.append(block)
            elif isinstance(block, Mapping) and block.get("type") == "text":
                text_value = block.get("text")
                if isinstance(text_value, str) and text_value:
                    parts.append(text_value)
        return "".join(parts).strip()
    return ""


def normalize_summarized_count(value: object, *, upper_bound: int) -> int:
    """Clamp a raw ``summarized_message_count`` state value into ``[0, max(upper_bound, 0)]``."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return 0
    return min(value, max(upper_bound, 0))


def estimate_message_tokens(message: AnyMessage) -> int:
    """Deterministically estimate token count for a single message (~4 chars/token)."""
    char_count = len(_extract_message_text(message))
    if isinstance(message, AIMessage) and message.tool_calls:
        try:
            char_count += len(json.dumps(message.tool_calls, ensure_ascii=False))
        except (TypeError, ValueError):
            char_count += len(str(message.tool_calls))
    return max(1, (char_count + 3) // 4)


def estimate_messages_tokens(messages: Sequence[AnyMessage]) -> int:
    """Estimate total tokens across all non-system messages in ``messages``."""
    return sum(
        estimate_message_tokens(msg) for msg in messages if not isinstance(msg, SystemMessage)
    )


def _find_last_human_index(messages: Sequence[AnyMessage]) -> int | None:
    """Return the index of the latest ``HumanMessage``, or ``None`` if absent."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return index
    return None


def should_summarize_messages(
    messages: Sequence[AnyMessage],
    *,
    summarized_message_count: int = 0,
    config: SummarizationConfig | None = None,
) -> bool:
    """Return True when unsummarized history exceeds configured message or token thresholds."""
    cfg = config if config is not None else SummarizationConfig()
    last_human_idx = _find_last_human_index(messages)
    if last_human_idx is None:
        return False

    start = normalize_summarized_count(summarized_message_count, upper_bound=last_human_idx)
    if start >= last_human_idx:
        return False

    unsummarized = [msg for msg in messages[start:] if not isinstance(msg, SystemMessage)]
    return (
        len(unsummarized) > cfg.trigger_messages
        or estimate_messages_tokens(unsummarized) > cfg.trigger_tokens
    )


def select_messages_to_summarize(
    messages: Sequence[AnyMessage],
    *,
    summarized_message_count: int = 0,
    config: SummarizationConfig | None = None,
) -> tuple[list[AnyMessage], int]:
    """Select completed prior turns to summarize on a clean ``HumanMessage`` boundary."""
    cfg = config if config is not None else SummarizationConfig()
    last_human_idx = _find_last_human_index(messages)
    if last_human_idx is None:
        return ([], 0)

    start = normalize_summarized_count(summarized_message_count, upper_bound=last_human_idx)
    if start >= last_human_idx:
        return ([], start)

    human_positions = [
        idx for idx in range(start, last_human_idx) if isinstance(messages[idx], HumanMessage)
    ]
    if not human_positions:
        turn_spans: list[tuple[int, int]] = [(start, last_human_idx)]
    else:
        boundaries = [start, *human_positions[1:], last_human_idx]
        turn_spans = [(boundaries[pos], boundaries[pos + 1]) for pos in range(len(boundaries) - 1)]

    if not turn_spans:
        return ([], start)

    kept_non_system = 0
    oldest_kept_start: int | None = None
    for span_start, span_end in reversed(turn_spans[1:]):
        span_non_system = sum(
            1 for msg in messages[span_start:span_end] if not isinstance(msg, SystemMessage)
        )
        if kept_non_system + span_non_system <= cfg.keep_messages:
            kept_non_system += span_non_system
            oldest_kept_start = span_start
        else:
            break

    cut_idx = oldest_kept_start if oldest_kept_start is not None else last_human_idx
    to_summarize: list[AnyMessage] = [
        msg for msg in messages[start:cut_idx] if not isinstance(msg, SystemMessage)
    ]
    return (to_summarize, cut_idx)


def format_messages_for_summary(
    messages: Sequence[AnyMessage],
    *,
    max_chars_per_message: int = MAX_TRANSCRIPT_MESSAGE_CHARS,
) -> str:
    """Format completed turn messages into a compact transcript for rolling summarization."""
    if isinstance(max_chars_per_message, bool) or max_chars_per_message < 4:
        raise ValueError("max_chars_per_message must be an integer >= 4.")

    lines: list[str] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            continue
        text = _extract_message_text(msg)
        if not text:
            continue

        if isinstance(msg, HumanMessage):
            entry = f"User: {text}"
        elif isinstance(msg, AIMessage):
            entry = f"Assistant: {text}"
        elif isinstance(msg, ToolMessage):
            raw_name = msg.name.strip() if isinstance(msg.name, str) else ""
            tool_name = raw_name or "tool"
            entry = f"Tool ({tool_name}): {text}"
        else:
            continue

        if len(entry) > max_chars_per_message:
            entry = entry[: max_chars_per_message - 3].rstrip() + "..."
        lines.append(entry)

    return "\n".join(lines)


def summarize_conversation_turn(
    *,
    messages: Sequence[AnyMessage],
    existing_summary: str = "",
    summarized_message_count: int = 0,
    summarizer: Runnable[LanguageModelInput, BaseMessage],
    config: SummarizationConfig | None = None,
    runnable_config: RunnableConfig | None = None,
) -> tuple[str, int]:
    """Incrementally summarize older completed turns when thresholds are exceeded."""
    cfg = config if config is not None else SummarizationConfig()
    start = normalize_summarized_count(summarized_message_count, upper_bound=len(messages))
    prior_summary = existing_summary.strip()

    if not should_summarize_messages(messages, summarized_message_count=start, config=cfg):
        return (prior_summary, start)

    to_summarize, new_count = select_messages_to_summarize(
        messages,
        summarized_message_count=start,
        config=cfg,
    )
    if not to_summarize or new_count <= start:
        return (prior_summary, start)

    transcript = format_messages_for_summary(to_summarize)
    if not transcript:
        return (prior_summary, new_count)

    prompt_messages = build_conversation_summary_messages(
        transcript=transcript,
        existing_summary=prior_summary,
    )
    response = (
        summarizer.invoke(prompt_messages, config=runnable_config)
        if runnable_config is not None
        else summarizer.invoke(prompt_messages)
    )
    summary_text = _extract_message_text(response)
    if not summary_text:
        raise ValueError("Summarization model returned an empty summary.")

    if len(summary_text) > cfg.max_summary_chars:
        summary_text = summary_text[: cfg.max_summary_chars - 3].rstrip() + "..."
    return (summary_text, new_count)


def with_model_fallback[T](
    primary: Runnable[Any, T],
    fallback: Runnable[Any, T] | None,
    *,
    operation: str = "chat",
    fallback_exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Runnable[Any, T]:
    """Wrap a primary runnable with an optional fallback runnable and sanitized warning log."""
    if fallback is None:
        return primary

    operation_name = operation.strip() or "chat"

    def _log_fallback_activation(payload: Any) -> Any:
        logger.warning(
            "Primary LLM failed during %s; activating fallback model",
            operation_name,
        )
        return payload

    log_step: Runnable[Any, Any] = RunnableLambda(_log_fallback_activation)
    fallback_chain: Runnable[Any, T] = log_step | fallback
    return primary.with_fallbacks(
        [fallback_chain],
        exceptions_to_handle=fallback_exceptions,
    )
