import logging
import math
from collections.abc import AsyncGenerator, Callable, Iterator, Mapping
from threading import Lock, Thread
from typing import Annotated

import anyio
import anyio.from_thread
import anyio.lowlevel
import anyio.to_thread
from fastapi import APIRouter, Depends, HTTPException, Path, status
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from app.api.dependencies import get_chat_service, get_conversation_history_service
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ChatStreamErrorPayload,
    ChatStreamEvent,
    ConversationMessage,
    StreamEventType,
)
from app.services.chat import (
    MAX_THREAD_ID_LENGTH,
    ChatExecutionError,
    ChatService,
    ConversationHistoryService,
    ConversationStorageError,
    ThreadOwnershipError,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_MAX_CONCURRENT_STREAMS",
    "DEFAULT_STREAM_CHUNK_TIMEOUT_SECONDS",
    "DEFAULT_STREAM_DISCONNECT_GRACE_SECONDS",
    "chat",
    "chat_stream",
    "get_thread_history",
    "router",
]

router = APIRouter(prefix="/api/v1", tags=["chat"])

DEFAULT_MAX_CONCURRENT_STREAMS = 32
DEFAULT_STREAM_CHUNK_TIMEOUT_SECONDS = 60.0
DEFAULT_STREAM_DISCONNECT_GRACE_SECONDS = 5.0
_SANITIZED_CHAT_ERROR_DETAIL = "Chat assistant service is temporarily unavailable."

_SSE_RESPONSE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}

_STREAM_END = object()
_STREAM_TIMED_OUT = object()


class _StreamAdmissionGate:
    """Process-wide cap bounding concurrent active and draining SSE streams."""

    def __init__(self, max_concurrent_streams: int = DEFAULT_MAX_CONCURRENT_STREAMS) -> None:
        if isinstance(max_concurrent_streams, bool) or max_concurrent_streams < 1:
            raise ValueError("max_concurrent_streams must be a positive integer.")
        self._lock = Lock()
        self._max_concurrent_streams = max_concurrent_streams
        self._active_streams = 0

    @property
    def max_concurrent_streams(self) -> int:
        return self._max_concurrent_streams

    @property
    def active_streams(self) -> int:
        with self._lock:
            return self._active_streams

    def try_acquire(self) -> bool:
        with self._lock:
            if self._active_streams >= self._max_concurrent_streams:
                return False
            self._active_streams += 1
            return True

    def release(self) -> None:
        with self._lock:
            self._active_streams = max(self._active_streams - 1, 0)


_stream_admission_gate = _StreamAdmissionGate()
_stream_worker_limiter_var: anyio.lowlevel.RunVar[anyio.CapacityLimiter] = anyio.lowlevel.RunVar(
    "chat_stream_worker_limiter"
)


def _get_stream_worker_limiter() -> anyio.CapacityLimiter:
    """Return the shared event-loop CapacityLimiter sized to the process stream admission cap."""
    limit = _stream_admission_gate.max_concurrent_streams
    try:
        limiter = _stream_worker_limiter_var.get()
    except LookupError:
        limiter = anyio.CapacityLimiter(limit)
        _stream_worker_limiter_var.set(limiter)
        return limiter
    if limiter.total_tokens != limit:
        limiter.total_tokens = limit
    return limiter


def _next_stream_chunk(iterator: Iterator[str]) -> str | object:
    """Advance a synchronous SSE frame iterator, returning a sentinel on exhaustion."""
    try:
        return next(iterator)
    except StopIteration:
        return _STREAM_END


class _StreamWorkerController:
    """Coordinate single-flight sync iteration with race-free cleanup on exit or timeout."""

    def __init__(
        self,
        iterator: Iterator[str],
        *,
        on_close: Callable[[], None],
        on_cancel: Callable[[], None] | None = None,
    ) -> None:
        self._iterator = iterator
        self._on_close = on_close
        self._on_cancel = on_cancel
        self._lock = Lock()
        self._in_flight = False
        self._close_requested = False
        self._closed = False
        self._closed_event: anyio.Event | None = None

    def attach_closed_event(self, event: anyio.Event) -> None:
        """Attach an AnyIO event signaled once stream resources have been closed."""
        with self._lock:
            self._closed_event = event
            already_closed = self._closed
        if already_closed:
            event.set()

    def _signal_closed_from_worker(self) -> None:
        with self._lock:
            event = self._closed_event
        if event is not None:
            try:
                anyio.from_thread.run_sync(event.set)
            except BaseException:
                # Event loop already exited after the disconnect or timeout grace period.
                pass

    def _trigger_cancel(self) -> None:
        if self._on_cancel is not None:
            try:
                self._on_cancel()
            except Exception as exc:
                logger.warning(
                    "Stream cancellation callback failed (%s)",
                    type(exc).__name__,
                )

    def _run_close_from_worker(self) -> None:
        try:
            self._on_close()
        except Exception as exc:
            logger.warning(
                "Deferred stream cleanup failed (%s)",
                type(exc).__name__,
            )
        finally:
            self._signal_closed_from_worker()

    def advance(self) -> str | object:
        """Advance the iterator once, closing on exhaustion, error, or mid-call abandonment."""
        should_close_immediately = False
        with self._lock:
            if self._closed:
                return _STREAM_END
            if self._close_requested:
                self._closed = True
                should_close_immediately = True
            else:
                self._in_flight = True

        if should_close_immediately:
            self._run_close_from_worker()
            return _STREAM_END

        exhausted_or_failed = True
        try:
            chunk = _next_stream_chunk(self._iterator)
            exhausted_or_failed = chunk is _STREAM_END
            return chunk
        finally:
            should_close = False
            with self._lock:
                self._in_flight = False
                if (self._close_requested or exhausted_or_failed) and not self._closed:
                    self._closed = True
                    should_close = True
            if should_close:
                self._run_close_from_worker()

    def request_close(self) -> None:
        """Mark the stream as closing and signal cancellation to any active worker."""
        with self._lock:
            self._close_requested = True
            already_closed = self._closed
        if not already_closed:
            self._trigger_cancel()

    def begin_close(self) -> bool:
        """Signal cancellation and claim cleanup if idle; return False if a worker owns it."""
        with self._lock:
            self._close_requested = True
            already_closed = self._closed
            if self._closed or self._in_flight:
                should_claim = False
            else:
                self._closed = True
                should_claim = True
        if not already_closed:
            self._trigger_cancel()
        return should_claim


async def _iterate_in_isolated_thread(
    controller: _StreamWorkerController,
    *,
    read_timeout_seconds: float,
) -> AsyncGenerator[str, None]:
    """Iterate a sync SSE stream on the shared stream worker limiter with a read deadline."""
    limiter = _get_stream_worker_limiter()
    while True:
        chunk: str | object = _STREAM_TIMED_OUT
        with anyio.move_on_after(read_timeout_seconds) as cancel_scope:
            chunk = await anyio.to_thread.run_sync(
                controller.advance,
                abandon_on_cancel=True,
                limiter=limiter,
            )
        if cancel_scope.cancelled_caught:
            controller.request_close()
            logger.warning("Chat stream chunk read timed out")
            yield ChatStreamEvent(
                event=StreamEventType.ERROR,
                data=ChatStreamErrorPayload(detail=_SANITIZED_CHAT_ERROR_DETAIL),
            ).to_sse()
            break
        if chunk is _STREAM_END:
            break
        assert isinstance(chunk, str)
        yield chunk


def _close_iterator(iterator: object) -> None:
    """Invoke ``close()`` on an iterator if available."""
    close_fn = getattr(iterator, "close", None)
    if callable(close_fn):
        close_fn()


def _cancel_iterator(iterator: object) -> None:
    """Invoke ``cancel()`` on an iterator if available."""
    cancel_fn = getattr(iterator, "cancel", None)
    if callable(cancel_fn):
        cancel_fn()


def _encode_sse_stream(events: Iterator[ChatStreamEvent]) -> Iterator[str]:
    """Encode validated stream events into SSE frames and always close the upstream iterator."""
    try:
        for event in events:
            yield event.to_sse()
    finally:
        _close_iterator(events)


class _ClosableStreamingResponse(StreamingResponse):
    """StreamingResponse that deterministically closes stream resources on exit or disconnect."""

    def __init__(
        self,
        content: Iterator[str],
        *,
        on_close: Callable[[], None],
        on_cancel: Callable[[], None] | None = None,
        status_code: int = 200,
        headers: Mapping[str, str] | None = None,
        media_type: str | None = None,
        read_timeout_seconds: float = DEFAULT_STREAM_CHUNK_TIMEOUT_SECONDS,
        disconnect_grace_seconds: float = DEFAULT_STREAM_DISCONNECT_GRACE_SECONDS,
    ) -> None:
        if (
            isinstance(read_timeout_seconds, bool)
            or not math.isfinite(read_timeout_seconds)
            or read_timeout_seconds <= 0
        ):
            raise ValueError("read_timeout_seconds must be a finite positive number.")
        if (
            isinstance(disconnect_grace_seconds, bool)
            or not math.isfinite(disconnect_grace_seconds)
            or disconnect_grace_seconds < 0
        ):
            raise ValueError("disconnect_grace_seconds must be a finite non-negative number.")
        self._on_close = on_close
        self._disconnect_grace_seconds = float(disconnect_grace_seconds)
        self._controller = _StreamWorkerController(
            content,
            on_close=on_close,
            on_cancel=on_cancel,
        )
        self._async_stream = _iterate_in_isolated_thread(
            self._controller,
            read_timeout_seconds=float(read_timeout_seconds),
        )
        super().__init__(
            self._async_stream,
            status_code=status_code,
            headers=headers,
            media_type=media_type,
        )

    def _start_idle_close(self, closed_event: anyio.Event) -> bool:
        token = anyio.lowlevel.current_token()

        def _run_idle_close() -> None:
            try:
                self._on_close()
            except Exception as exc:
                logger.warning(
                    "Deferred stream cleanup failed (%s)",
                    type(exc).__name__,
                )
            finally:
                try:
                    anyio.from_thread.run_sync(closed_event.set, token=token)
                except BaseException:
                    # Event loop already exited after the disconnect grace period.
                    pass

        try:
            Thread(
                target=_run_idle_close,
                name="chat-stream-cleanup",
                daemon=True,
            ).start()
        except Exception as exc:
            logger.warning("Failed to start stream cleanup thread (%s)", type(exc).__name__)
            return False
        return True

    async def _fallback_idle_close(self, closed_event: anyio.Event) -> None:
        """Hand off idle cleanup to a bounded AnyIO stream worker thread off the event loop."""
        limiter = _get_stream_worker_limiter()
        token = anyio.lowlevel.current_token()

        def _run_on_worker() -> None:
            try:
                self._on_close()
            except Exception as exc:
                logger.warning(
                    "Deferred stream cleanup failed (%s)",
                    type(exc).__name__,
                )
            finally:
                try:
                    anyio.from_thread.run_sync(closed_event.set, token=token)
                except BaseException:
                    # Event loop already exited after the disconnect grace period.
                    pass

        if self._disconnect_grace_seconds > 0:
            try:
                with anyio.move_on_after(self._disconnect_grace_seconds):
                    await anyio.to_thread.run_sync(
                        _run_on_worker,
                        abandon_on_cancel=True,
                        limiter=limiter,
                    )
            except Exception as exc:
                logger.warning(
                    "Fallback stream cleanup dispatch failed (%s)",
                    type(exc).__name__,
                )
            return

        dispatched = anyio.Event()

        def _run_zero_grace() -> None:
            try:
                anyio.from_thread.run_sync(dispatched.set, token=token)
            except BaseException:
                pass
            _run_on_worker()

        async def _dispatch_worker() -> None:
            await anyio.to_thread.run_sync(
                _run_zero_grace,
                abandon_on_cancel=True,
                limiter=limiter,
            )

        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(_dispatch_worker)
                with anyio.move_on_after(0.1):
                    await dispatched.wait()
                tg.cancel_scope.cancel()
        except Exception as exc:
            logger.warning(
                "Fallback stream cleanup dispatch failed (%s)",
                type(exc).__name__,
            )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        closed_event = anyio.Event()
        self._controller.attach_closed_event(closed_event)
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self._async_stream.aclose()
                if self._controller.begin_close():
                    if self._start_idle_close(closed_event):
                        with anyio.move_on_after(self._disconnect_grace_seconds):
                            await closed_event.wait()
                    else:
                        await self._fallback_idle_close(closed_event)
                else:
                    with anyio.move_on_after(self._disconnect_grace_seconds):
                        await closed_event.wait()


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


@router.post(
    "/chat/stream",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {"text/event-stream": {}},
            "description": "Server-Sent Events stream",
        }
    },
)
def chat_stream(
    payload: ChatRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> StreamingResponse:
    """Execute a multi-turn chat completion streamed over Server-Sent Events (SSE)."""
    if not _stream_admission_gate.try_acquire():
        logger.warning("Chat stream rejected: concurrent stream limit reached")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_SANITIZED_CHAT_ERROR_DETAIL,
        )

    slot_released = False
    slot_lock = Lock()

    def _release_admission_slot() -> None:
        nonlocal slot_released
        with slot_lock:
            if not slot_released:
                slot_released = True
                _stream_admission_gate.release()

    try:
        events = service.stream_chat(payload)
    except ThreadOwnershipError as exc:
        _release_admission_slot()
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Thread belongs to a different customer.",
        ) from exc
    except ValueError as exc:
        _release_admission_slot()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (ConversationStorageError, ChatExecutionError) as exc:
        _release_admission_slot()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_SANITIZED_CHAT_ERROR_DETAIL,
        ) from exc
    except BaseException:
        _release_admission_slot()
        raise

    sse_stream = _encode_sse_stream(events)

    def _close_stream_resources() -> None:
        try:
            try:
                _close_iterator(sse_stream)
            finally:
                _close_iterator(events)
        finally:
            _release_admission_slot()

    def _cancel_stream_resources() -> None:
        _cancel_iterator(events)

    try:
        return _ClosableStreamingResponse(
            sse_stream,
            on_close=_close_stream_resources,
            on_cancel=_cancel_stream_resources,
            media_type="text/event-stream",
            headers=_SSE_RESPONSE_HEADERS,
        )
    except BaseException:
        _close_stream_resources()
        raise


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
