import logging
import math
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from threading import Condition, Lock
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage, ChatMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from app.schemas.chat import (
    FORBIDDEN_THREAD_ID_CHARS,
    ChatRequest,
    ChatResponse,
    ConversationMessage,
    MessageRole,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_CHAT_RECURSION_LIMIT",
    "DEFAULT_TURN_LOCK_TIMEOUT_SECONDS",
    "MAX_CLAIMED_THREAD_OWNERS",
    "MAX_THREAD_ID_LENGTH",
    "ChatExecutionError",
    "ChatGraphProtocol",
    "ChatService",
    "CheckpointTupleLike",
    "CheckpointerProtocol",
    "ConversationHistoryService",
    "ConversationStorageError",
    "ThreadOwnershipError",
    "extract_conversation_messages",
    "validate_chat_thread_id",
    "validate_customer_id",
    "validate_thread_id",
]

MAX_THREAD_ID_LENGTH = 128
DEFAULT_CHAT_RECURSION_LIMIT = 25
DEFAULT_TURN_LOCK_TIMEOUT_SECONDS = 30.0
MAX_CLAIMED_THREAD_OWNERS = 4096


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


def _has_pending_error(checkpoint_tuple: CheckpointTupleLike | None) -> bool:
    if checkpoint_tuple is None:
        return False
    pending_writes = getattr(checkpoint_tuple, "pending_writes", None)
    if isinstance(pending_writes, str | bytes | bytearray) or not isinstance(
        pending_writes, Sequence
    ):
        return False
    for entry in pending_writes:
        if (
            not isinstance(entry, str | bytes | bytearray)
            and isinstance(entry, Sequence)
            and len(entry) >= 2
            and entry[1] == "__error__"
        ):
            return True
    return False


def _should_resume_interrupted_turn(
    checkpoint_tuple: CheckpointTupleLike | None,
    *,
    message: str,
) -> bool:
    """Return True when retrying the exact same message after an interrupted graph turn."""
    if not _has_pending_error(checkpoint_tuple) or checkpoint_tuple is None:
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

    def chat(self, request: ChatRequest) -> ChatResponse:
        """Execute a single synchronous customer chat turn with ownership enforcement."""
        thread_id = validate_chat_thread_id(request.thread_id)
        customer_id = validate_customer_id(request.customer_id)
        if not isinstance(request.message, str):
            raise ValueError("message must be a non-blank string.")
        message = request.message.strip()
        if not message:
            raise ValueError("message must be a non-blank string.")
        if "\x00" in message:
            raise ValueError("message must not contain NUL characters.")

        with self._turn_claim_context(
            thread_id=thread_id,
            customer_id=customer_id,
        ) as checkpoint_tuple:
            config: RunnableConfig = {
                "configurable": {
                    "thread_id": thread_id,
                    "customer_id": customer_id,
                },
                "recursion_limit": self._recursion_limit,
            }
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

            try:
                compiled_graph = (
                    self._graph if self._graph is not None else self._get_graph_from_factory()
                )
                raw_state = compiled_graph.invoke(graph_input, config=config)
            except (ThreadOwnershipError, ConversationStorageError):
                raise
            except Exception as exc:
                logger.warning("Chat graph execution failed (%s)", type(exc).__name__)
                raise ChatExecutionError(
                    "Chat assistant service is temporarily unavailable."
                ) from None

        if not isinstance(raw_state, Mapping):
            logger.warning(
                "Chat graph returned an unexpected state type (%s)",
                type(raw_state).__name__,
            )
            raise ChatExecutionError("Chat assistant service is temporarily unavailable.")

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
            raise ChatExecutionError("Chat assistant service is temporarily unavailable.") from None
