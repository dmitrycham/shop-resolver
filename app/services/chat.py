import json
import logging
import math
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from threading import Condition, Event, Lock
from typing import Any, Protocol

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig

from app.schemas.chat import (
    FORBIDDEN_THREAD_ID_CHARS,
    ChatRequest,
    ChatResponse,
    ChatStreamDonePayload,
    ChatStreamErrorPayload,
    ChatStreamEvent,
    ChatStreamMetaPayload,
    ChatStreamReplacePayload,
    ChatStreamTokenPayload,
    ConversationMessage,
    MessageRole,
    StreamEventType,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_CHAT_RECURSION_LIMIT",
    "DEFAULT_TURN_LOCK_TIMEOUT_SECONDS",
    "MAX_CLAIMED_THREAD_OWNERS",
    "MAX_THREAD_ID_LENGTH",
    "STREAMABLE_GRAPH_NODES",
    "ChatExecutionError",
    "ChatGraphProtocol",
    "ChatService",
    "CheckpointTupleLike",
    "CheckpointerProtocol",
    "ConversationHistoryService",
    "ConversationStorageError",
    "ThreadOwnershipError",
    "TraceConfigFactory",
    "extract_conversation_messages",
    "validate_chat_thread_id",
    "validate_customer_id",
    "validate_thread_id",
]

MAX_THREAD_ID_LENGTH = 128
DEFAULT_CHAT_RECURSION_LIMIT = 25
DEFAULT_TURN_LOCK_TIMEOUT_SECONDS = 30.0
MAX_CLAIMED_THREAD_OWNERS = 4096
STREAMABLE_GRAPH_NODES: frozenset[str] = frozenset({"rag_answer", "support_agent"})
_SANITIZED_CHAT_ERROR_DETAIL = "Chat assistant service is temporarily unavailable."


class ConversationStorageError(RuntimeError):
    """Raised when retrieving conversation history from the checkpointer fails."""


class ChatExecutionError(RuntimeError):
    """Raised when chat graph invocation or response construction fails."""


class ThreadOwnershipError(PermissionError):
    """Raised when a conversation thread belongs to a different customer."""


class CheckpointTupleLike(Protocol):
    """Structural protocol representing a checkpoint tuple returned by LangGraph."""

    @property
    def checkpoint(self) -> Mapping[str, Any]: ...


class CheckpointerProtocol(Protocol):
    """Structural protocol for synchronous LangGraph checkpointers."""

    def get_tuple(self, config: RunnableConfig) -> CheckpointTupleLike | None: ...


class ChatGraphProtocol(Protocol):
    """Structural protocol for a compiled synchronous LangGraph chat graph."""

    def invoke(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any: ...


class TraceConfigFactory(Protocol):
    """Structural protocol building optional observability callbacks/metadata per chat turn."""

    def __call__(self, *, thread_id: str, customer_id: str) -> Mapping[str, Any] | None: ...


def _validate_identifier(value: str, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a non-blank string.")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must be a non-blank string.")
    if len(normalized) > MAX_THREAD_ID_LENGTH:
        raise ValueError(f"{field_name} must not exceed {MAX_THREAD_ID_LENGTH} characters.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in normalized):
        raise ValueError(f"{field_name} must not contain control characters.")
    return normalized


def validate_thread_id(thread_id: str) -> str:
    """Validate and normalize a conversation thread identifier (backward-compatible for reads)."""
    return _validate_identifier(thread_id, field_name="thread_id")


def validate_chat_thread_id(thread_id: str) -> str:
    """Validate and normalize a URL-path-safe thread identifier for chat write requests."""
    normalized = validate_thread_id(thread_id)
    if any(ch in FORBIDDEN_THREAD_ID_CHARS for ch in normalized):
        raise ValueError(
            "thread_id must be URL-path safe and must not contain '/', '\\', '?', '#', or '%'."
        )
    if normalized in {".", ".."}:
        raise ValueError("thread_id must not be '.' or '..'.")
    return normalized


def validate_customer_id(customer_id: str) -> str:
    """Validate and normalize a customer identifier."""
    return _validate_identifier(customer_id, field_name="customer_id")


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


def _extract_stream_chunk_text(content: object) -> str:
    """Extract raw text from string or multimodal block list chunks without stripping whitespace."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str) and block:
                parts.append(block)
            elif isinstance(block, Mapping) and block.get("type") == "text":
                text_value = block.get("text")
                if isinstance(text_value, str):
                    parts.append(text_value)
        return "".join(parts)
    return ""


def _is_streamable_ai_chunk(message: object, metadata: object) -> bool:
    """Return True only for customer-facing assistant text chunks from streamable graph nodes."""
    if not isinstance(metadata, Mapping):
        return False
    node_name = metadata.get("langgraph_node")
    if not isinstance(node_name, str) or node_name not in STREAMABLE_GRAPH_NODES:
        return False
    if isinstance(message, AIMessageChunk):
        pass
    elif isinstance(message, AIMessage):
        # LangGraph's "messages" stream mode re-emits full AIMessage objects returned in
        # node state updates (tagged with ls_integration="langgraph"), which would duplicate
        # already-streamed tokens or bypass final reconciliation.
        if metadata.get("ls_integration") == "langgraph":
            return False
    else:
        return False
    if bool(getattr(message, "tool_calls", None)) or bool(
        getattr(message, "tool_call_chunks", None)
    ):
        return False
    return True


def _reconcile_streamed_tokens(
    *,
    emitted_text: str,
    final_answer: str,
) -> ChatStreamEvent | None:
    """Build a token or replace event when streamed text diverges from final_answer."""
    if not emitted_text:
        return ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content=final_answer),
        )
    if final_answer == emitted_text:
        return None
    if final_answer.startswith(emitted_text):
        suffix = final_answer[len(emitted_text) :]
        if suffix:
            return ChatStreamEvent(
                event=StreamEventType.TOKEN,
                data=ChatStreamTokenPayload(content=suffix),
            )
        return None
    return ChatStreamEvent(
        event=StreamEventType.REPLACE,
        data=ChatStreamReplacePayload(content=final_answer),
    )


def _record_tool_call_names(
    raw_messages: object,
    tool_call_names: dict[str, str],
) -> None:
    """Record tool_call_id -> tool_name mappings from AI tool-call messages."""
    if isinstance(raw_messages, str | bytes | bytearray) or not isinstance(raw_messages, Sequence):
        return
    for msg in raw_messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                if isinstance(tc, Mapping):
                    tc_id = tc.get("id")
                    tc_name = tc.get("name")
                    if isinstance(tc_id, str) and tc_id and isinstance(tc_name, str) and tc_name:
                        tool_call_names[tc_id] = tc_name


def _is_create_support_ticket_tool_message(
    msg: ToolMessage,
    tool_call_names: Mapping[str, str],
) -> bool:
    mapped_name = tool_call_names.get(msg.tool_call_id)
    if mapped_name is not None:
        return mapped_name == "create_support_ticket" and (
            not msg.name or msg.name == "create_support_ticket"
        )
    return msg.name == "create_support_ticket"


def _inspect_ticket_tool_outcome(
    raw_messages: object,
    *,
    tool_call_names: Mapping[str, str],
    has_verified_ticket: bool,
    saw_ticket_tool_failure: bool,
) -> tuple[bool, bool]:
    """Update current-turn ticket tool outcome flags from ToolMessage updates."""
    if isinstance(raw_messages, str | bytes | bytearray) or not isinstance(raw_messages, Sequence):
        return has_verified_ticket, saw_ticket_tool_failure

    for msg in raw_messages:
        if not isinstance(msg, ToolMessage):
            continue
        if not _is_create_support_ticket_tool_message(msg, tool_call_names):
            continue
        payload: Any = None
        if isinstance(msg.content, str):
            try:
                payload = json.loads(msg.content)
            except ValueError:
                payload = None
        if isinstance(payload, Mapping) and payload.get("status") == "ok":
            raw_code = payload.get("ticket_code")
            if isinstance(raw_code, str) and raw_code.strip():
                has_verified_ticket = True
                continue
        saw_ticket_tool_failure = True

    return has_verified_ticket, saw_ticket_tool_failure


def _extract_current_turn_messages(
    checkpoint_tuple: CheckpointTupleLike | None,
) -> Sequence[Any]:
    """Extract persisted messages belonging to the active turn after the latest HumanMessage."""
    if checkpoint_tuple is None:
        return ()
    checkpoint = checkpoint_tuple.checkpoint
    if not isinstance(checkpoint, Mapping):
        return ()
    channel_values = checkpoint.get("channel_values")
    if not isinstance(channel_values, Mapping):
        return ()
    raw_messages = channel_values.get("messages")
    if isinstance(raw_messages, str | bytes | bytearray) or not isinstance(raw_messages, Sequence):
        return ()
    for idx in range(len(raw_messages) - 1, -1, -1):
        if isinstance(raw_messages[idx], HumanMessage):
            return raw_messages[idx + 1 :]
    return ()


class _ManagedStreamIterator(Iterator[ChatStreamEvent]):
    """Iterator wrapper guaranteeing cleanup even if closed before first iteration."""

    def __init__(
        self,
        inner: Iterator[ChatStreamEvent],
        on_close: Callable[[], None],
        cancel_event: Event | None = None,
    ) -> None:
        self._inner = inner
        self._on_close = on_close
        self._cancel_event = cancel_event if cancel_event is not None else Event()
        self._closed = False

    def cancel(self) -> None:
        """Thread-safely signal the stream to stop advancing downstream graph nodes."""
        self._cancel_event.set()

    def __iter__(self) -> Iterator[ChatStreamEvent]:
        return self

    def __next__(self) -> ChatStreamEvent:
        if self._closed:
            raise StopIteration
        if self._cancel_event.is_set():
            self.close()
            raise StopIteration
        try:
            return next(self._inner)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._cancel_event.set()
        if self._closed:
            return
        self._closed = True
        try:
            close_fn = getattr(self._inner, "close", None)
            if callable(close_fn):
                close_fn()
        finally:
            self._on_close()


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


class _ThreadSlot:
    """Per-thread coordination slot tracking verified active owner and turn exclusion."""

    __slots__ = ("busy", "condition", "owner", "waiters")

    def __init__(self, lock: Lock) -> None:
        self.owner: str | None = None
        self.busy: bool = False
        self.waiters: int = 0
        self.condition = Condition(lock)


class _ThreadClaimCoordinator:
    """Process-local coordinator fast-failing cross-customer claims and serializing turns."""

    def __init__(self, *, max_claimed_owners: int = MAX_CLAIMED_THREAD_OWNERS) -> None:
        self._meta_lock = Lock()
        self._slots: dict[tuple[int, str], _ThreadSlot] = {}
        self._claimed_owners: OrderedDict[tuple[int, str], str] = OrderedDict()
        self._max_claimed_owners = max_claimed_owners

    def _record_owner_locked(self, key: tuple[int, str], customer_id: str) -> None:
        self._claimed_owners[key] = customer_id
        self._claimed_owners.move_to_end(key)
        while len(self._claimed_owners) > self._max_claimed_owners:
            self._claimed_owners.popitem(last=False)

    def acquire_turn(
        self,
        key: tuple[int, str],
        customer_id: str,
        *,
        timeout: float = DEFAULT_TURN_LOCK_TIMEOUT_SECONDS,
    ) -> None:
        deadline = time.monotonic() + timeout
        with self._meta_lock:
            slot = self._slots.get(key)
            if slot is None:
                slot = _ThreadSlot(self._meta_lock)
                self._slots[key] = slot
            slot.waiters += 1
            try:
                while True:
                    known_owner = slot.owner or self._claimed_owners.get(key)
                    if known_owner is not None and known_owner != customer_id:
                        raise ThreadOwnershipError("Thread belongs to a different customer.")
                    if not slot.busy:
                        slot.busy = True
                        slot.owner = customer_id
                        self._record_owner_locked(key, customer_id)
                        return
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        logger.warning("Timed out waiting for local conversation turn slot")
                        raise ChatExecutionError(
                            "Chat assistant service is temporarily unavailable."
                        )
                    slot.condition.wait(timeout=remaining)
            except BaseException:
                slot.waiters -= 1
                if slot.waiters == 0 and not slot.busy:
                    self._slots.pop(key, None)
                raise

    def set_verified_owner(self, key: tuple[int, str], customer_id: str) -> None:
        with self._meta_lock:
            self._record_owner_locked(key, customer_id)
            slot = self._slots.get(key)
            if slot is not None:
                slot.owner = customer_id
                slot.condition.notify_all()

    def release_turn(self, key: tuple[int, str]) -> None:
        with self._meta_lock:
            slot = self._slots.get(key)
            if slot is None:
                return
            slot.busy = False
            slot.owner = None
            slot.waiters = max(slot.waiters - 1, 0)
            if slot.waiters == 0:
                self._slots.pop(key, None)
            else:
                slot.condition.notify_all()


_thread_claim_coordinator = _ThreadClaimCoordinator()


def _extract_checkpoint_customer_id(checkpoint_tuple: CheckpointTupleLike | None) -> str | None:
    if checkpoint_tuple is None:
        return None
    checkpoint = checkpoint_tuple.checkpoint
    if not isinstance(checkpoint, Mapping):
        return None
    channel_values = checkpoint.get("channel_values")
    if not isinstance(channel_values, Mapping):
        return None
    persisted_customer = channel_values.get("customer_id")
    if isinstance(persisted_customer, str) and persisted_customer.strip():
        return persisted_customer.strip()
    return None


def _has_incomplete_checkpoint(checkpoint_tuple: CheckpointTupleLike | None) -> bool:
    """Return True when a checkpoint has uncommitted writes or active LangGraph branches."""
    if checkpoint_tuple is None:
        return False
    pending_writes = getattr(checkpoint_tuple, "pending_writes", None)
    if not isinstance(pending_writes, str | bytes | bytearray) and isinstance(
        pending_writes, Sequence
    ):
        for entry in pending_writes:
            if (
                not isinstance(entry, str | bytes | bytearray)
                and isinstance(entry, Sequence)
                and len(entry) >= 2
            ):
                return True
    checkpoint = checkpoint_tuple.checkpoint
    if isinstance(checkpoint, Mapping):
        channel_values = checkpoint.get("channel_values")
        if isinstance(channel_values, Mapping) and any(
            isinstance(key, str) and key.startswith("branch:") for key in channel_values
        ):
            return True
    return False


def _should_resume_interrupted_turn(
    checkpoint_tuple: CheckpointTupleLike | None,
    *,
    message: str,
) -> bool:
    """Return True when retrying the exact same message after an incomplete graph turn."""
    if not _has_incomplete_checkpoint(checkpoint_tuple) or checkpoint_tuple is None:
        return False
    checkpoint = checkpoint_tuple.checkpoint
    if not isinstance(checkpoint, Mapping):
        return False
    channel_values = checkpoint.get("channel_values")
    if not isinstance(channel_values, Mapping):
        return False
    raw_messages = channel_values.get("messages")
    if isinstance(raw_messages, str | bytes | bytearray) or not isinstance(raw_messages, Sequence):
        return False

    last_human_idx: int | None = None
    for idx in range(len(raw_messages) - 1, -1, -1):
        if isinstance(raw_messages[idx], HumanMessage):
            last_human_idx = idx
            break
    if last_human_idx is None:
        return False

    latest_human = raw_messages[last_human_idx]
    assert isinstance(latest_human, HumanMessage)
    if _extract_content_text(latest_human.content) != message:
        return False

    has_active_branch = any(
        isinstance(key, str) and key.startswith("branch:") for key in channel_values
    )
    if has_active_branch:
        return True

    has_final_ai = any(
        isinstance(msg, AIMessage)
        and not msg.tool_calls
        and bool(_extract_content_text(msg.content))
        for msg in raw_messages[last_human_idx + 1 :]
    )
    has_final_response = bool(str(channel_values.get("final_response", "")).strip())
    return (not has_final_ai) or (not has_final_response)


class ChatService:
    """HTTP-agnostic orchestration service for synchronous multi-turn chat."""

    def __init__(
        self,
        *,
        graph: ChatGraphProtocol | None = None,
        graph_factory: Callable[[], ChatGraphProtocol] | None = None,
        checkpointer: CheckpointerProtocol | None = None,
        checkpointer_factory: Callable[[], CheckpointerProtocol] | None = None,
        trace_config_factory: TraceConfigFactory | None = None,
        turn_lock_timeout_seconds: float = DEFAULT_TURN_LOCK_TIMEOUT_SECONDS,
        recursion_limit: int = DEFAULT_CHAT_RECURSION_LIMIT,
    ) -> None:
        if (graph is None) == (graph_factory is None):
            raise ValueError("Provide exactly one of graph or graph_factory.")
        if checkpointer is not None and checkpointer_factory is not None:
            raise ValueError("Provide at most one of checkpointer or checkpointer_factory.")
        if isinstance(recursion_limit, bool) or recursion_limit < 1:
            raise ValueError("recursion_limit must be a positive integer.")
        if (
            isinstance(turn_lock_timeout_seconds, bool)
            or not math.isfinite(turn_lock_timeout_seconds)
            or turn_lock_timeout_seconds <= 0
        ):
            raise ValueError("turn_lock_timeout_seconds must be a finite positive number.")

        self._graph = graph
        self._graph_factory = graph_factory
        self._checkpointer = checkpointer
        self._checkpointer_factory = checkpointer_factory
        self._trace_config_factory = trace_config_factory
        self._turn_lock_timeout_seconds = float(turn_lock_timeout_seconds)
        self._recursion_limit = recursion_limit

    def _get_graph_from_factory(self) -> ChatGraphProtocol:
        assert self._graph_factory is not None
        return self._graph_factory()

    def _get_checkpointer_from_factory(self) -> CheckpointerProtocol:
        assert self._checkpointer_factory is not None
        return self._checkpointer_factory()

    def _resolve_checkpointer(self) -> CheckpointerProtocol | None:
        if self._checkpointer is not None:
            return self._checkpointer
        if self._checkpointer_factory is not None:
            try:
                return self._get_checkpointer_from_factory()
            except Exception as exc:
                logger.warning("Thread ownership verification failed (%s)", type(exc).__name__)
                raise ConversationStorageError(
                    "Conversation history storage is unavailable."
                ) from None
        return None

    def _load_and_verify_checkpoint(
        self,
        *,
        saver: CheckpointerProtocol,
        thread_id: str,
        customer_id: str,
        claim_key: tuple[int, str],
    ) -> CheckpointTupleLike | None:
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        try:
            checkpoint_tuple = saver.get_tuple(config)
        except Exception as exc:
            logger.warning("Thread ownership verification failed (%s)", type(exc).__name__)
            raise ConversationStorageError("Conversation history storage is unavailable.") from None

        persisted_customer = _extract_checkpoint_customer_id(checkpoint_tuple)
        if persisted_customer is not None:
            _thread_claim_coordinator.set_verified_owner(claim_key, persisted_customer)
            if persisted_customer != customer_id:
                raise ThreadOwnershipError("Thread belongs to a different customer.")
        return checkpoint_tuple

    @contextmanager
    def _turn_claim_context(
        self,
        *,
        thread_id: str,
        customer_id: str,
    ) -> Iterator[CheckpointTupleLike | None]:
        """Fast-fail cross-customer claims, serialize same-customer turns, and verify ownership."""
        saver = self._resolve_checkpointer()
        if saver is None:
            yield None
            return

        claim_key = (id(saver), thread_id)
        # Read-only pre-check so cross-customer callers on established threads fail immediately
        # with HTTP 403 before waiting on any active turn lock.
        self._load_and_verify_checkpoint(
            saver=saver,
            thread_id=thread_id,
            customer_id=customer_id,
            claim_key=claim_key,
        )

        _thread_claim_coordinator.acquire_turn(
            claim_key,
            customer_id,
            timeout=self._turn_lock_timeout_seconds,
        )
        try:
            checkpoint_tuple = self._load_and_verify_checkpoint(
                saver=saver,
                thread_id=thread_id,
                customer_id=customer_id,
                claim_key=claim_key,
            )
            yield checkpoint_tuple
        finally:
            _thread_claim_coordinator.release_turn(claim_key)

    @staticmethod
    def _validate_chat_request(request: ChatRequest) -> tuple[str, str, str]:
        thread_id = validate_chat_thread_id(request.thread_id)
        customer_id = validate_customer_id(request.customer_id)
        if not isinstance(request.message, str):
            raise ValueError("message must be a non-blank string.")
        message = request.message.strip()
        if not message:
            raise ValueError("message must be a non-blank string.")
        if "\x00" in message:
            raise ValueError("message must not contain NUL characters.")
        return thread_id, customer_id, message

    def _resolve_trace_config(
        self,
        *,
        thread_id: str,
        customer_id: str,
    ) -> tuple[list[Any], dict[str, Any]]:
        if self._trace_config_factory is None:
            return [], {}

        try:
            raw = self._trace_config_factory(thread_id=thread_id, customer_id=customer_id)
        except Exception as exc:
            logger.warning("Observability trace config setup failed (%s)", type(exc).__name__)
            return [], {}

        if not isinstance(raw, Mapping):
            return [], {}

        callbacks: list[Any] = []
        raw_callbacks = raw.get("callbacks")
        if not isinstance(raw_callbacks, str | bytes | bytearray) and isinstance(
            raw_callbacks, Sequence
        ):
            callbacks = [cb for cb in raw_callbacks if cb is not None]

        metadata: dict[str, Any] = {}
        raw_metadata = raw.get("metadata")
        if isinstance(raw_metadata, Mapping):
            metadata = {str(key): value for key, value in raw_metadata.items()}

        return callbacks, metadata

    def _build_turn_execution_args(
        self,
        *,
        thread_id: str,
        customer_id: str,
        message: str,
        checkpoint_tuple: CheckpointTupleLike | None,
    ) -> tuple[RunnableConfig, dict[str, Any] | None]:
        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "customer_id": customer_id,
            },
            "recursion_limit": self._recursion_limit,
        }
        callbacks, metadata = self._resolve_trace_config(
            thread_id=thread_id,
            customer_id=customer_id,
        )
        if callbacks:
            config["callbacks"] = callbacks
        if metadata:
            config["metadata"] = metadata
        resume_interrupted = _should_resume_interrupted_turn(
            checkpoint_tuple,
            message=message,
        )
        graph_input: dict[str, Any] | None = (
            None
            if resume_interrupted
            else {
                "messages": [HumanMessage(content=message)],
                "customer_id": customer_id,
                "thread_id": thread_id,
            }
        )
        return config, graph_input

    @staticmethod
    def _validate_graph_response(*, thread_id: str, raw_state: object) -> ChatResponse:
        if not isinstance(raw_state, Mapping):
            logger.warning(
                "Chat graph returned an unexpected state type (%s)",
                type(raw_state).__name__,
            )
            raise ChatExecutionError(_SANITIZED_CHAT_ERROR_DETAIL)

        try:
            return ChatResponse(
                thread_id=thread_id,
                intent=raw_state["intent"],
                answer=raw_state["final_response"],
                ticket_code=raw_state.get("ticket_code"),
                sources=raw_state.get("sources") or [],
            )
        except Exception as exc:
            logger.warning("Chat response validation failed (%s)", type(exc).__name__)
            raise ChatExecutionError(_SANITIZED_CHAT_ERROR_DETAIL) from None

    def chat(self, request: ChatRequest) -> ChatResponse:
        """Execute a single synchronous customer chat turn with ownership enforcement."""
        thread_id, customer_id, message = self._validate_chat_request(request)

        with self._turn_claim_context(
            thread_id=thread_id,
            customer_id=customer_id,
        ) as checkpoint_tuple:
            config, graph_input = self._build_turn_execution_args(
                thread_id=thread_id,
                customer_id=customer_id,
                message=message,
                checkpoint_tuple=checkpoint_tuple,
            )

            try:
                compiled_graph = (
                    self._graph if self._graph is not None else self._get_graph_from_factory()
                )
                raw_state = compiled_graph.invoke(graph_input, config=config)
            except (ThreadOwnershipError, ConversationStorageError):
                raise
            except Exception as exc:
                logger.warning("Chat graph execution failed (%s)", type(exc).__name__)
                raise ChatExecutionError(_SANITIZED_CHAT_ERROR_DETAIL) from None

        return self._validate_graph_response(thread_id=thread_id, raw_state=raw_state)

    def stream_chat(
        self,
        request: ChatRequest,
        *,
        cancel_event: Event | None = None,
    ) -> Iterator[ChatStreamEvent]:
        """Execute a multi-turn chat completion and yield incremental SSE events."""
        effective_cancel_event = cancel_event if cancel_event is not None else Event()
        thread_id, customer_id, message = self._validate_chat_request(request)
        saver = self._resolve_checkpointer()

        claim_key: tuple[int, str] | None = None
        checkpoint_tuple: CheckpointTupleLike | None = None
        lock_acquired = False

        if saver is not None:
            claim_key = (id(saver), thread_id)
            self._load_and_verify_checkpoint(
                saver=saver,
                thread_id=thread_id,
                customer_id=customer_id,
                claim_key=claim_key,
            )
            _thread_claim_coordinator.acquire_turn(
                claim_key,
                customer_id,
                timeout=self._turn_lock_timeout_seconds,
            )
            lock_acquired = True

        try:
            if saver is not None and claim_key is not None:
                checkpoint_tuple = self._load_and_verify_checkpoint(
                    saver=saver,
                    thread_id=thread_id,
                    customer_id=customer_id,
                    claim_key=claim_key,
                )

            try:
                compiled_graph = (
                    self._graph if self._graph is not None else self._get_graph_from_factory()
                )
            except (ThreadOwnershipError, ConversationStorageError):
                raise
            except Exception as exc:
                logger.warning("Chat graph initialization failed (%s)", type(exc).__name__)
                raise ChatExecutionError(_SANITIZED_CHAT_ERROR_DETAIL) from None

            config, graph_input = self._build_turn_execution_args(
                thread_id=thread_id,
                customer_id=customer_id,
                message=message,
                checkpoint_tuple=checkpoint_tuple,
            )
        except BaseException:
            if lock_acquired and claim_key is not None:
                _thread_claim_coordinator.release_turn(claim_key)
            raise

        def _emit_error() -> ChatStreamEvent:
            return ChatStreamEvent(
                event=StreamEventType.ERROR,
                data=ChatStreamErrorPayload(detail=_SANITIZED_CHAT_ERROR_DETAIL),
            )

        lock_released = False
        lock_release_guard = Lock()

        def _release_lock() -> None:
            nonlocal lock_released
            with lock_release_guard:
                if lock_released:
                    return
                lock_released = True
            if lock_acquired and claim_key is not None:
                _thread_claim_coordinator.release_turn(claim_key)

        def _generate_events() -> Iterator[ChatStreamEvent]:
            try:
                if effective_cancel_event.is_set():
                    return
                stream_fn = getattr(compiled_graph, "stream", None)
                if callable(stream_fn):
                    emitted_parts: list[str] = []
                    final_state: Mapping[str, Any] | None = None
                    turn_tool_call_names: dict[str, str] = {}
                    has_verified_ticket = False
                    saw_ticket_tool_failure = False
                    if graph_input is None:
                        resumed_turn_messages = _extract_current_turn_messages(checkpoint_tuple)
                        _record_tool_call_names(resumed_turn_messages, turn_tool_call_names)
                        has_verified_ticket, saw_ticket_tool_failure = _inspect_ticket_tool_outcome(
                            resumed_turn_messages,
                            tool_call_names=turn_tool_call_names,
                            has_verified_ticket=has_verified_ticket,
                            saw_ticket_tool_failure=saw_ticket_tool_failure,
                        )
                    suppress_support_agent_tokens = (
                        saw_ticket_tool_failure and not has_verified_ticket
                    )
                    if effective_cancel_event.is_set():
                        return
                    raw_stream = stream_fn(
                        graph_input,
                        config=config,
                        stream_mode=["messages", "updates"],
                    )
                    stream_iter = iter(raw_stream)
                    try:
                        while True:
                            if effective_cancel_event.is_set():
                                return
                            try:
                                item = next(stream_iter)
                            except StopIteration:
                                break
                            if effective_cancel_event.is_set():
                                return
                            if not isinstance(item, tuple) or len(item) != 2:
                                continue
                            mode, payload = item
                            if (
                                mode == "messages"
                                and isinstance(payload, tuple)
                                and len(payload) == 2
                            ):
                                msg_chunk, metadata = payload
                                if _is_streamable_ai_chunk(msg_chunk, metadata):
                                    if (
                                        suppress_support_agent_tokens
                                        and isinstance(metadata, Mapping)
                                        and metadata.get("langgraph_node") == "support_agent"
                                    ):
                                        continue
                                    text = _extract_stream_chunk_text(msg_chunk.content)
                                    if text:
                                        try:
                                            token_event = ChatStreamEvent(
                                                event=StreamEventType.TOKEN,
                                                data=ChatStreamTokenPayload(content=text),
                                            )
                                        except ValueError:
                                            logger.warning(
                                                "Skipping invalid provisional stream token chunk"
                                            )
                                            continue
                                        emitted_parts.append(text)
                                        yield token_event
                            elif mode == "updates" and isinstance(payload, Mapping):
                                support_update = payload.get("support_agent")
                                if isinstance(support_update, Mapping):
                                    _record_tool_call_names(
                                        support_update.get("messages"),
                                        turn_tool_call_names,
                                    )
                                tools_update = payload.get("tools")
                                if isinstance(tools_update, Mapping):
                                    has_verified_ticket, saw_ticket_tool_failure = (
                                        _inspect_ticket_tool_outcome(
                                            tools_update.get("messages"),
                                            tool_call_names=turn_tool_call_names,
                                            has_verified_ticket=has_verified_ticket,
                                            saw_ticket_tool_failure=saw_ticket_tool_failure,
                                        )
                                    )
                                    suppress_support_agent_tokens = (
                                        saw_ticket_tool_failure and not has_verified_ticket
                                    )
                                format_update = payload.get("format_response")
                                if isinstance(format_update, Mapping):
                                    final_state = format_update
                    finally:
                        close_targets = (
                            (stream_iter,)
                            if raw_stream is stream_iter
                            else (stream_iter, raw_stream)
                        )
                        for target in close_targets:
                            close_stream = getattr(target, "close", None)
                            if callable(close_stream):
                                try:
                                    close_stream()
                                except Exception as exc:
                                    logger.warning(
                                        "Chat graph stream cleanup failed (%s)",
                                        type(exc).__name__,
                                    )

                    if effective_cancel_event.is_set():
                        return

                    if final_state is None:
                        logger.warning("Chat graph stream completed without format_response state")
                        yield _emit_error()
                        return

                    validated = self._validate_graph_response(
                        thread_id=thread_id,
                        raw_state=final_state,
                    )
                    reconciliation_event = _reconcile_streamed_tokens(
                        emitted_text="".join(emitted_parts),
                        final_answer=validated.answer,
                    )
                    if reconciliation_event is not None:
                        yield reconciliation_event
                else:
                    if effective_cancel_event.is_set():
                        return
                    raw_state = compiled_graph.invoke(graph_input, config=config)
                    if effective_cancel_event.is_set():
                        return
                    validated = self._validate_graph_response(
                        thread_id=thread_id,
                        raw_state=raw_state,
                    )
                    yield ChatStreamEvent(
                        event=StreamEventType.TOKEN,
                        data=ChatStreamTokenPayload(content=validated.answer),
                    )

                if effective_cancel_event.is_set():
                    return
                yield ChatStreamEvent(
                    event=StreamEventType.META,
                    data=ChatStreamMetaPayload(
                        thread_id=validated.thread_id,
                        intent=validated.intent,
                        ticket_code=validated.ticket_code,
                        sources=list(validated.sources),
                    ),
                )
                if effective_cancel_event.is_set():
                    return
                yield ChatStreamEvent(
                    event=StreamEventType.DONE,
                    data=ChatStreamDonePayload(thread_id=validated.thread_id),
                )
            except Exception as exc:
                logger.warning("Chat stream execution failed (%s)", type(exc).__name__)
                if effective_cancel_event.is_set():
                    return
                yield _emit_error()

        return _ManagedStreamIterator(
            _generate_events(),
            on_close=_release_lock,
            cancel_event=effective_cancel_event,
        )
