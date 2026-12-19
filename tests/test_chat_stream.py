import ast
import asyncio
import inspect
import json
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from threading import Event
from typing import Any
from uuid import uuid4

import anyio
import anyio.from_thread
import anyio.to_thread
import pytest
from fastapi import HTTPException
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from psycopg.conninfo import conninfo_to_dict
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from starlette.requests import ClientDisconnect

from app.ai import checkpointer as checkpointer_module
from app.ai.checkpointer import (
    CheckpointerConfigurationError,
    close_checkpointer,
    get_checkpointer,
    normalize_postgres_conninfo,
)
from app.ai.graph import build_chat_graph
from app.ai.middleware import SummarizationConfig
from app.ai.prompts import (
    OUT_OF_SCOPE_FALLBACK_RESPONSE,
    RAG_NO_CONTEXT_REFUSAL,
    TICKET_CREATION_FAILURE_RESPONSE,
)
from app.api.dependencies import (
    get_chat_service,
    get_conversation_history_service,
    get_order_service,
    get_product_service,
    get_ticket_service,
)
from app.api.v1 import chat as chat_api
from app.core.config import Settings, settings
from app.db.session import SessionLocal, dispose_engine
from app.main import create_app
from app.repositories.knowledge import RetrievedChunk
from app.schemas import chat as chat_schema_module
from app.schemas.chat import (
    ChatRequest,
    ChatStreamDonePayload,
    ChatStreamErrorPayload,
    ChatStreamEvent,
    ChatStreamMetaPayload,
    ChatStreamReplacePayload,
    ChatStreamTokenPayload,
    IntentClassification,
    IntentType,
    StreamEventType,
)
from app.schemas.order import OrderItemResponse, OrderResponse, ReturnEligibility
from app.schemas.product import ProductResponse
from app.schemas.ticket import TicketCategory, TicketResponse
from app.services import chat as chat_service_module
from app.services.chat import (
    STREAMABLE_GRAPH_NODES,
    ChatService,
    ConversationHistoryService,
)
from app.services.rag import RAGService

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _reset_runtime_state(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    # Earlier Alembic tests call fileConfig() with disable_existing_loggers=True.
    monkeypatch.setattr(checkpointer_module.logger, "disabled", False)
    monkeypatch.setattr(chat_service_module.logger, "disabled", False)
    monkeypatch.setattr(chat_api.logger, "disabled", False)
    monkeypatch.setattr(chat_api, "_stream_admission_gate", chat_api._StreamAdmissionGate())
    chat_service_module._thread_claim_coordinator._claimed_owners.clear()
    chat_service_module._thread_claim_coordinator._slots.clear()
    close_checkpointer()
    dispose_engine()
    yield
    chat_service_module._thread_claim_coordinator._claimed_owners.clear()
    chat_service_module._thread_claim_coordinator._slots.clear()
    close_checkpointer()
    dispose_engine()


# ---------------------------------------------------------------------------
# Offline Fakes & SSE Helpers
# ---------------------------------------------------------------------------


def _parse_sse_frames(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse SSE text into (event_name, json_payload) pairs, enforcing valid framing."""
    normalized = raw_text.replace("\r\n", "\n")
    if normalized:
        assert normalized.endswith("\n\n"), (
            f"SSE payload must end with a terminating blank line, got {normalized!r}"
        )
    raw_frames = [frame for frame in normalized.split("\n\n") if frame]
    parsed: list[tuple[str, dict[str, Any]]] = []
    for frame in raw_frames:
        lines = frame.split("\n")
        assert len(lines) == 2, f"Expected 2 lines per SSE frame, got {lines!r}"
        assert lines[0].startswith("event: "), f"Invalid event line: {lines[0]!r}"
        assert lines[1].startswith("data: "), f"Invalid data line: {lines[1]!r}"
        event_name = lines[0][len("event: ") :]
        payload = json.loads(lines[1][len("data: ") :])
        assert isinstance(payload, dict)
        parsed.append((event_name, payload))
    return parsed


class _FakeEmbeddings(Embeddings):
    def __init__(self, dim: int = 1536) -> None:
        self._dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text_item) for text_item in texts]

    def embed_query(self, text: str) -> list[float]:
        _ = text
        return [0.1] + [0.0] * (self._dim - 1)


class _FakeKnowledgeRepository:
    def __init__(self, chunks: Sequence[RetrievedChunk] = ()) -> None:
        self._chunks = list(chunks)

    def search_similar(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = 4,
        similarity_threshold: float = 0.0,
        expected_space: Any = None,
    ) -> list[RetrievedChunk]:
        _ = (query_embedding, top_k, similarity_threshold, expected_space)
        return list(self._chunks)


@dataclass(frozen=True)
class _FakeChunk:
    content: str
    chunk_metadata: Mapping[str, Any]
    similarity: float


@dataclass(frozen=True)
class _FakeRAGResponse:
    answer: str
    sources: list[str]
    retrieved_chunks: list[_FakeChunk]
    is_grounded: bool


class _FakeRAGService:
    def __init__(
        self,
        *,
        chunks: Sequence[_FakeChunk] = (),
        rag_response: _FakeRAGResponse | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self._rag_response = rag_response

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> Sequence[_FakeChunk]:
        _ = (query, top_k, similarity_threshold)
        return list(self._chunks)

    def answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        config: RunnableConfig | None = None,
    ) -> _FakeRAGResponse:
        _ = (query, top_k, similarity_threshold, config)
        if self._rag_response is not None:
            return self._rag_response
        return _FakeRAGResponse(
            answer=RAG_NO_CONTEXT_REFUSAL,
            sources=[],
            retrieved_chunks=[],
            is_grounded=False,
        )


class _FakeProductService:
    def __init__(self, products: Sequence[ProductResponse] = ()) -> None:
        self._products = list(products)

    def search_products(
        self,
        query: str | None = None,
        *,
        category: str | None = None,
        max_price: Decimal | float | int | None = None,
        in_stock_only: bool = False,
        limit: int = 10,
    ) -> list[ProductResponse]:
        _ = (query, category, max_price, in_stock_only, limit)
        return list(self._products)


class _FakeOrderService:
    def __init__(
        self,
        *,
        order: OrderResponse | None = None,
        orders: Sequence[OrderResponse] = (),
    ) -> None:
        self._order = order
        self._orders = list(orders)

    def get_order_status(
        self,
        *,
        order_number: str,
        customer_id: str,
        reference_time: datetime | None = None,
    ) -> OrderResponse | None:
        _ = (order_number, customer_id, reference_time)
        return self._order

    def get_customer_orders(
        self,
        customer_id: str,
        *,
        limit: int = 5,
        reference_time: datetime | None = None,
    ) -> list[OrderResponse]:
        _ = (customer_id, limit, reference_time)
        return list(self._orders)


class _FakeTicketService:
    def __init__(
        self,
        *,
        ticket_code: str = "TCK-0001",
        error: Exception | None = None,
    ) -> None:
        self._ticket_code = ticket_code
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def create_ticket(
        self,
        *,
        thread_id: str,
        customer_id: str,
        category: TicketCategory | str,
        summary: str,
        order_number: str | None = None,
    ) -> TicketResponse:
        self.calls.append(
            {
                "thread_id": thread_id,
                "customer_id": customer_id,
                "category": category,
                "summary": summary,
                "order_number": order_number,
            }
        )
        if self._error is not None:
            raise self._error
        return TicketResponse(
            id=len(self.calls),
            ticket_code=self._ticket_code,
            thread_id=thread_id,
            customer_id=customer_id,
            order_number=order_number,
            category=str(category),
            summary=summary,
            status="open",
            created_at=datetime(2026, 12, 16, 12, 0, tzinfo=UTC),
        )


def _make_product() -> ProductResponse:
    return ProductResponse(
        id=1,
        sku="MON-27-4K",
        name="UltraView 27 4K Monitor",
        category="monitors",
        price=Decimal("449.99"),
        stock_qty=12,
        in_stock=True,
        warranty_months=24,
        specs={"panel": "IPS", "refresh_hz": 144},
    )


def _make_order(
    *,
    order_number: str = "SR-2026-1001",
    customer_id: str = "cust-101",
) -> OrderResponse:
    return OrderResponse(
        id=10,
        order_number=order_number,
        customer_id=customer_id,
        status="delivered",
        tracking_number="1Z999AA10123456784",
        total_amount=Decimal("249.50"),
        items=[
            OrderItemResponse(
                sku="AUD-ANC-01",
                name="StudioPro ANC Headphones",
                qty=1,
                unit_price=Decimal("249.50"),
            )
        ],
        created_at=datetime(2026, 12, 5, 9, 0, tzinfo=UTC),
        delivered_at=datetime(2026, 12, 10, 14, 30, tzinfo=UTC),
        return_eligibility=ReturnEligibility(
            eligible=True,
            opened_electronics_eligible=True,
            holiday_extension_applied=False,
            days_since_delivery=6,
            standard_return_deadline=datetime(2027, 1, 9, 14, 30, tzinfo=UTC),
            opened_electronics_deadline=datetime(2026, 12, 25, 14, 30, tzinfo=UTC),
            reason="Within standard 30-day return window.",
        ),
    )


class _StreamingFakeChatModel(BaseChatModel):
    """Offline streaming BaseChatModel that emits real AIMessageChunks through LangGraph."""

    model_label: str = "streaming-fake"
    stream_handler: Callable[[list[BaseMessage]], Iterator[AIMessageChunk]]
    structured_handler: Callable[[Any], Any] | None = None

    @property
    def _llm_type(self) -> str:
        return f"streaming-fake-{self.model_label}"

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        _ = (stop, kwargs)
        for chunk in self.stream_handler(messages):
            gen_chunk = ChatGenerationChunk(message=chunk)
            if run_manager is not None:
                text = chunk.content if isinstance(chunk.content, str) else ""
                run_manager.on_llm_new_token(text, chunk=gen_chunk)
            yield gen_chunk

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        accumulated: AIMessageChunk | None = None
        for gen_chunk in self._stream(
            messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        ):
            msg_chunk = gen_chunk.message
            assert isinstance(msg_chunk, AIMessageChunk)
            accumulated = msg_chunk if accumulated is None else accumulated + msg_chunk
        if accumulated is None:
            final_msg = AIMessage(content="")
        else:
            final_msg = AIMessage(
                content=accumulated.content,
                tool_calls=list(accumulated.tool_calls),
            )
        return ChatResult(generations=[ChatGeneration(message=final_msg)])

    def with_structured_output(  # type: ignore[override]
        self,
        schema: Any,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        _ = (schema, kwargs)
        handler = self.structured_handler

        def _call(messages: Any) -> Any:
            if handler is None:
                raise RuntimeError(f"{self.model_label} structured output failed")
            return handler(messages)

        return RunnableLambda(_call)

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        _ = (tools, tool_choice, kwargs)
        return self


def _chunks_from_strings(parts: Sequence[str]) -> Iterator[AIMessageChunk]:
    for part in parts:
        yield AIMessageChunk(content=part)


def _make_classifier(intent: IntentType) -> Runnable[LanguageModelInput, Any]:
    return RunnableLambda(lambda _msgs: IntentClassification(intent=intent))


def _make_offline_rag_service(
    *,
    chunks: Sequence[RetrievedChunk],
    chat_model: BaseChatModel,
) -> RAGService:
    app_settings = Settings(
        _env_file=None,
        embedding_provider="openai",
        openai_embedding_model="text-embedding-3-small",
        similarity_threshold=0.0,
    )
    return RAGService(
        repository=_FakeKnowledgeRepository(chunks),  # type: ignore[arg-type]
        embeddings_model=_FakeEmbeddings(dim=1536),
        chat_model=chat_model,
        app_settings=app_settings,
    )


class _InvokeOnlyStubGraph:
    """ChatGraphProtocol implementation exposing only .invoke() (no .stream())."""

    def __init__(self, result: Mapping[str, Any]) -> None:
        self._result = dict(result)
        self.invocations: list[tuple[Any, RunnableConfig | None]] = []

    def invoke(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any:
        _ = kwargs
        self.invocations.append((input, config))
        return dict(self._result)


class _CustomStreamGraph:
    """Graph stub yielding arbitrary LangGraph stream tuples for edge-case testing."""

    def __init__(self, events: Sequence[tuple[str, Any]]) -> None:
        self._events = list(events)

    def invoke(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any:
        _ = (input, config, kwargs)
        raise AssertionError("invoke() should not be called when stream() is present.")

    def stream(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[tuple[str, Any]]:
        _ = (input, config, kwargs)
        yield from self._events


# ---------------------------------------------------------------------------
# 1. SSE Schemas & Frame Serialization (app/schemas/chat.py)
# ---------------------------------------------------------------------------


def test_chat_stream_public_exports() -> None:
    expected_schema_symbols = {
        "StreamEventType",
        "ChatStreamTokenPayload",
        "ChatStreamReplacePayload",
        "ChatStreamMetaPayload",
        "ChatStreamDonePayload",
        "ChatStreamErrorPayload",
        "ChatStreamPayload",
        "ChatStreamEvent",
    }
    assert expected_schema_symbols.issubset(set(chat_schema_module.__all__))
    assert "STREAMABLE_GRAPH_NODES" in chat_service_module.__all__
    assert STREAMABLE_GRAPH_NODES == frozenset({"rag_answer", "support_agent"})
    assert "chat_stream" in chat_api.__all__
    assert {
        "DEFAULT_MAX_CONCURRENT_STREAMS",
        "DEFAULT_STREAM_CHUNK_TIMEOUT_SECONDS",
        "DEFAULT_STREAM_DISCONNECT_GRACE_SECONDS",
    }.issubset(set(chat_api.__all__))
    assert chat_api.DEFAULT_MAX_CONCURRENT_STREAMS == 32
    assert chat_api.DEFAULT_STREAM_CHUNK_TIMEOUT_SECONDS == 60.0
    assert chat_api.DEFAULT_STREAM_DISCONNECT_GRACE_SECONDS == 5.0


@pytest.mark.parametrize(
    "content",
    [" ", " world", "hello ", "\n- item", "\t\n  ", "Line 1\nLine 2"],
)
def test_chat_stream_token_payload_preserves_whitespace(content: str) -> None:
    payload = ChatStreamTokenPayload(content=content)
    assert payload.content == content
    with pytest.raises(ValidationError):
        payload.content = "mutated"  # type: ignore[misc]


@pytest.mark.parametrize("bad_content", ["", "bad\x00token", "\x00"])
def test_chat_stream_token_payload_rejects_empty_and_nul(bad_content: str) -> None:
    with pytest.raises(ValidationError):
        ChatStreamTokenPayload(content=bad_content)


def test_chat_stream_replace_payload_strips_and_rejects_blank_and_nul() -> None:
    payload = ChatStreamReplacePayload(content="  Authoritative answer.  ")
    assert payload.content == "Authoritative answer."
    with pytest.raises(ValidationError):
        payload.content = "mutated"  # type: ignore[misc]

    for bad_content in ("", "   \n\t ", "bad\x00replace", "\x00"):
        with pytest.raises(ValidationError):
            ChatStreamReplacePayload(content=bad_content)


def test_chat_stream_meta_payload_validation_and_normalization() -> None:
    payload = ChatStreamMetaPayload(
        thread_id="  thread-123  ",
        intent="  POLICY_FAQ ",  # type: ignore[arg-type]
        ticket_code="   ",
        sources=[" returns.md ", "returns.md", "", "  ", "warranty.md"],
    )
    assert payload.thread_id == "thread-123"
    assert payload.intent is IntentType.POLICY_FAQ
    assert payload.ticket_code is None
    assert payload.sources == ["returns.md", "warranty.md"]

    with_ticket = ChatStreamMetaPayload(
        thread_id="thread-123",
        intent=IntentType.ORDER_SUPPORT,
        ticket_code="  TCK-0001  ",
        sources=[],
    )
    assert with_ticket.ticket_code == "TCK-0001"


def test_chat_stream_meta_payload_rejects_invalid_ticket_code_and_sources_types() -> None:
    none_sources = ChatStreamMetaPayload(
        thread_id="thread-123",
        intent=IntentType.POLICY_FAQ,
        sources=None,  # type: ignore[arg-type]
    )
    assert none_sources.sources == []

    with pytest.raises(ValidationError):
        ChatStreamMetaPayload(
            thread_id="thread-123",
            intent=IntentType.ORDER_SUPPORT,
            ticket_code=123,  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError):
        ChatStreamMetaPayload(
            thread_id="thread-123",
            intent=IntentType.POLICY_FAQ,
            sources="returns.md",  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError):
        ChatStreamMetaPayload(
            thread_id="thread-123",
            intent=IntentType.POLICY_FAQ,
            sources=[123],  # type: ignore[list-item]
        )


@pytest.mark.parametrize(
    "bad_thread_id",
    ["", "   ", "a/b", "a\\b", "a?b", "a#b", "a%20b", ".", "..", "t\x001", "x" * 129],
)
def test_chat_stream_meta_and_done_reject_invalid_thread_id(bad_thread_id: str) -> None:
    with pytest.raises(ValidationError):
        ChatStreamMetaPayload(
            thread_id=bad_thread_id,
            intent=IntentType.POLICY_FAQ,
        )
    with pytest.raises(ValidationError):
        ChatStreamDonePayload(thread_id=bad_thread_id)


def test_chat_stream_error_payload_strips_and_rejects_blank() -> None:
    payload = ChatStreamErrorPayload(detail="  Service unavailable.  ")
    assert payload.detail == "Service unavailable."

    with pytest.raises(ValidationError):
        ChatStreamErrorPayload(detail="")
    with pytest.raises(ValidationError):
        ChatStreamErrorPayload(detail="   \n\t ")


@pytest.mark.parametrize(
    ("event_type", "payload"),
    [
        (StreamEventType.TOKEN, ChatStreamTokenPayload(content="Hello ")),
        (StreamEventType.REPLACE, ChatStreamReplacePayload(content="Authoritative answer.")),
        (
            StreamEventType.META,
            ChatStreamMetaPayload(
                thread_id="t-1",
                intent=IntentType.CATALOG_QUERY,
                ticket_code=None,
                sources=["catalog.md"],
            ),
        ),
        (StreamEventType.DONE, ChatStreamDonePayload(thread_id="t-1")),
        (StreamEventType.ERROR, ChatStreamErrorPayload(detail="Unavailable.")),
    ],
)
def test_chat_stream_event_valid_payloads_and_to_sse(
    event_type: StreamEventType,
    payload: Any,
) -> None:
    event = ChatStreamEvent(event=event_type, data=payload)
    sse = event.to_sse()
    assert sse.endswith("\n\n")
    frames = _parse_sse_frames(sse)
    assert len(frames) == 1
    assert frames[0][0] == event_type.value
    assert frames[0][1] == json.loads(payload.model_dump_json())


@pytest.mark.parametrize(
    ("event_type", "wrong_payload"),
    [
        (StreamEventType.TOKEN, ChatStreamDonePayload(thread_id="t-1")),
        (StreamEventType.TOKEN, ChatStreamReplacePayload(content="hi")),
        (StreamEventType.REPLACE, ChatStreamTokenPayload(content="hi")),
        (StreamEventType.META, ChatStreamTokenPayload(content="hi")),
        (StreamEventType.DONE, ChatStreamErrorPayload(detail="err")),
        (
            StreamEventType.ERROR,
            ChatStreamMetaPayload(thread_id="t-1", intent=IntentType.OUT_OF_SCOPE),
        ),
    ],
)
def test_chat_stream_event_rejects_mismatched_payload_type(
    event_type: StreamEventType,
    wrong_payload: Any,
) -> None:
    with pytest.raises(ValidationError):
        ChatStreamEvent(event=event_type, data=wrong_payload)


def test_chat_stream_event_to_sse_escapes_embedded_newlines() -> None:
    token_event = ChatStreamEvent(
        event=StreamEventType.TOKEN,
        data=ChatStreamTokenPayload(content="Line 1\nLine 2\r\n- item"),
    )
    assert _parse_sse_frames(token_event.to_sse()) == [
        ("token", {"content": "Line 1\nLine 2\r\n- item"})
    ]

    replace_event = ChatStreamEvent(
        event=StreamEventType.REPLACE,
        data=ChatStreamReplacePayload(content="Line 1\nLine 2"),
    )
    assert _parse_sse_frames(replace_event.to_sse()) == [("replace", {"content": "Line 1\nLine 2"})]


@pytest.mark.parametrize(
    ("event_type", "payload", "expected_cls"),
    [
        (
            StreamEventType.TOKEN,
            ChatStreamTokenPayload(content="  spaced  "),
            ChatStreamTokenPayload,
        ),
        (
            StreamEventType.REPLACE,
            ChatStreamReplacePayload(content="Updated answer."),
            ChatStreamReplacePayload,
        ),
        (
            StreamEventType.META,
            ChatStreamMetaPayload(
                thread_id="t-rt",
                intent=IntentType.POLICY_FAQ,
                ticket_code="TCK-0001",
                sources=["returns.md"],
            ),
            ChatStreamMetaPayload,
        ),
        (StreamEventType.DONE, ChatStreamDonePayload(thread_id="t-rt"), ChatStreamDonePayload),
        (
            StreamEventType.ERROR,
            ChatStreamErrorPayload(detail="Unavailable."),
            ChatStreamErrorPayload,
        ),
    ],
)
def test_chat_stream_event_dump_and_validate_round_trip(
    event_type: StreamEventType,
    payload: Any,
    expected_cls: type[Any],
) -> None:
    original = ChatStreamEvent(event=event_type, data=payload)

    from_dict = ChatStreamEvent.model_validate(original.model_dump())
    assert from_dict == original
    assert isinstance(from_dict.data, expected_cls)

    from_json = ChatStreamEvent.model_validate_json(original.model_dump_json())
    assert from_json == original
    assert isinstance(from_json.data, expected_cls)


def test_chat_stream_event_before_validator_disambiguates_replace_and_token_raw_data() -> None:
    replace_ev = ChatStreamEvent.model_validate(
        {"event": "replace", "data": {"content": "  Updated answer.  "}}
    )
    assert replace_ev.event is StreamEventType.REPLACE
    assert isinstance(replace_ev.data, ChatStreamReplacePayload)
    assert replace_ev.data.content == "Updated answer."

    replace_enum_ev = ChatStreamEvent.model_validate(
        {"event": StreamEventType.REPLACE, "data": {"content": "Authoritative."}}
    )
    assert isinstance(replace_enum_ev.data, ChatStreamReplacePayload)
    assert replace_enum_ev.data.content == "Authoritative."

    token_ev = ChatStreamEvent.model_validate({"event": "token", "data": {"content": "   "}})
    assert token_ev.event is StreamEventType.TOKEN
    assert isinstance(token_ev.data, ChatStreamTokenPayload)
    assert token_ev.data.content == "   "

    # REPLACE rejects blank content even though ChatStreamTokenPayload would accept it.
    with pytest.raises(ValidationError):
        ChatStreamEvent.model_validate({"event": "replace", "data": {"content": "   "}})

    # Non-mapping, unknown event, missing data, or wrong raw payload keys still fail validation.
    for invalid_input in (
        "not-a-mapping",
        {"event": "unknown", "data": {"content": "x"}},
        {"event": 123, "data": {"content": "x"}},
        {"event": "replace", "data": None},
        {"event": "replace", "data": {"detail": "wrong-field"}},
    ):
        with pytest.raises(ValidationError):
            ChatStreamEvent.model_validate(invalid_input)


def test_chat_stream_event_constructor_and_typed_mismatch_dict_validation() -> None:
    replace_ev = ChatStreamEvent(
        event="replace",  # type: ignore[arg-type]
        data={"content": "  Updated answer.  "},  # type: ignore[arg-type]
    )
    assert replace_ev.event is StreamEventType.REPLACE
    assert isinstance(replace_ev.data, ChatStreamReplacePayload)
    assert replace_ev.data.content == "Updated answer."

    token_ev = ChatStreamEvent(
        event="token",  # type: ignore[arg-type]
        data={"content": "  "},  # type: ignore[arg-type]
    )
    assert token_ev.event is StreamEventType.TOKEN
    assert isinstance(token_ev.data, ChatStreamTokenPayload)
    assert token_ev.data.content == "  "

    # Re-validating an existing event instance preserves identity of schema and payload type.
    revalidated = ChatStreamEvent.model_validate(replace_ev)
    assert revalidated == replace_ev
    assert isinstance(revalidated.data, ChatStreamReplacePayload)

    # Already-typed mismatched payload inside a mapping must still be rejected.
    with pytest.raises(ValidationError):
        ChatStreamEvent.model_validate(
            {"event": "replace", "data": ChatStreamTokenPayload(content="hi")}
        )
    with pytest.raises(ValidationError):
        ChatStreamEvent.model_validate(
            {"event": "token", "data": ChatStreamReplacePayload(content="hi")}
        )


# ---------------------------------------------------------------------------
# 2. True Real-Time Incremental Streaming Proof (No Buffering)
# ---------------------------------------------------------------------------


def test_stream_chat_yields_tokens_incrementally_before_generation_finishes() -> None:
    allow_second_chunk = Event()
    saver = InMemorySaver()

    def _gated_stream(_msgs: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        yield AIMessageChunk(content="First ")
        assert allow_second_chunk.wait(timeout=5.0), "Gate was never released."
        yield AIMessageChunk(content="second")

    streaming_model = _StreamingFakeChatModel(stream_handler=_gated_stream)
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.CATALOG_QUERY),
        agent_model=streaming_model,
    )
    service = ChatService(graph=graph, checkpointer=saver)
    events = service.stream_chat(
        ChatRequest(message="Show monitors", thread_id="t-incremental", customer_id="cust-1")
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        first_future = pool.submit(next, events)
        try:
            first_event = first_future.result(timeout=3.0)
            assert not allow_second_chunk.is_set()
            assert first_event == ChatStreamEvent(
                event=StreamEventType.TOKEN,
                data=ChatStreamTokenPayload(content="First "),
            )
        finally:
            allow_second_chunk.set()

        remaining = list(events)

    assert remaining == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="second"),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-incremental",
                intent=IntentType.CATALOG_QUERY,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-incremental"),
        ),
    ]


def test_stream_chat_extracts_multimodal_chunk_text_preserving_whitespace() -> None:
    saver = InMemorySaver()

    def _multimodal_stream(_msgs: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        yield AIMessageChunk(
            content=[
                {"type": "text", "text": "Hello"},
                {"type": "image_url", "image_url": {"url": "https://example.invalid/img.png"}},
                " ",
            ]
        )
        yield AIMessageChunk(content=[{"type": "text", "text": "world!"}])

    model = _StreamingFakeChatModel(stream_handler=_multimodal_stream)
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.CATALOG_QUERY),
        agent_model=model,
    )
    service = ChatService(graph=graph, checkpointer=saver)
    events = list(
        service.stream_chat(
            ChatRequest(message="Hi", thread_id="t-multimodal", customer_id="cust-1")
        )
    )

    tokens = [
        e.data.content
        for e in events
        if e.event is StreamEventType.TOKEN and isinstance(e.data, ChatStreamTokenPayload)
    ]
    assert tokens == ["Hello ", "world!"]
    assert events[-2].event is StreamEventType.META
    assert events[-1].event is StreamEventType.DONE


def test_chat_stream_http_endpoint_streams_first_frame_incrementally_over_asgi() -> None:
    allow_second_chunk = Event()
    saver = InMemorySaver()

    def _gated_stream(_msgs: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        yield AIMessageChunk(content="First ")
        assert allow_second_chunk.wait(timeout=5.0), "Gate was never released."
        yield AIMessageChunk(content="second")

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.CATALOG_QUERY),
        agent_model=_StreamingFakeChatModel(model_label="asgi-gated", stream_handler=_gated_stream),
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )

    body_bytes = json.dumps(
        {"message": "Show monitors", "thread_id": "t-asgi-incremental", "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run_asgi_request() -> tuple[int, list[bytes]]:
        request_sent = False
        status_code = 0
        body_chunks: list[bytes] = []

        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await asyncio.Future()
            return {"type": "http.disconnect"}  # pragma: no cover

        async def send(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            elif message["type"] == "http.response.body":
                chunk = bytes(message.get("body", b""))
                if chunk:
                    body_chunks.append(chunk)
                    if len(body_chunks) == 1:
                        # First complete SSE frame (ending with blank line) must arrive over ASGI
                        # while generation is still blocked.
                        assert not allow_second_chunk.is_set()
                        first_chunk_text = chunk.decode("utf-8")
                        assert first_chunk_text.endswith("\n\n"), (
                            f"First ASGI chunk did not terminate SSE event: {first_chunk_text!r}"
                        )
                        assert _parse_sse_frames(first_chunk_text) == [
                            ("token", {"content": "First "})
                        ]
                        allow_second_chunk.set()

        try:
            await app(scope, receive, send)
        finally:
            allow_second_chunk.set()
        return status_code, body_chunks

    status_code, body_chunks = asyncio.run(_run_asgi_request())
    assert status_code == 200
    assert len(body_chunks) >= 2
    frames = _parse_sse_frames(b"".join(body_chunks).decode("utf-8"))
    assert frames == [
        ("token", {"content": "First "}),
        ("token", {"content": "second"}),
        (
            "meta",
            {
                "thread_id": "t-asgi-incremental",
                "intent": "catalog_query",
                "ticket_code": None,
                "sources": [],
            },
        ),
        ("done", {"thread_id": "t-asgi-incremental"}),
    ]


# ---------------------------------------------------------------------------
# 3. All 4 Intent Routes Over POST /api/v1/chat/stream
# ---------------------------------------------------------------------------


def _collect_api_routes(app: Any) -> list[tuple[str, set[str], APIRoute]]:
    """Collect ``(path, methods, APIRoute)`` across both FastAPI >=0.137.2 and older releases."""
    try:
        from fastapi.routing import iter_route_contexts
    except ImportError:
        return [
            (route.path, set(route.methods), route)
            for route in app.routes
            if isinstance(route, APIRoute)
        ]
    return [
        (ctx.path, set(ctx.methods), ctx.route)
        for ctx in iter_route_contexts(app.routes)
        if isinstance(ctx.route, APIRoute)
    ]


def test_chat_stream_route_registration_synchronous_and_sse_headers() -> None:
    app = create_app()
    matching_routes = [
        route
        for path, methods, route in _collect_api_routes(app)
        if path == "/api/v1/chat/stream" and "POST" in methods
    ]
    assert len(matching_routes) == 1
    assert matching_routes[0].endpoint is chat_api.chat_stream
    assert not inspect.iscoroutinefunction(chat_api.chat_stream)

    openapi_schema = app.openapi()
    stream_200_response = openapi_schema["paths"]["/api/v1/chat/stream"]["post"]["responses"]["200"]
    assert stream_200_response["description"] == "Server-Sent Events stream"
    assert "text/event-stream" in stream_200_response["content"]
    assert "application/json" not in stream_200_response["content"]

    saver = InMemorySaver()
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.OUT_OF_SCOPE),
    )
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat/stream",
            json={"message": "Tell me a joke", "thread_id": "t-headers", "customer_id": "cust-1"},
        )

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "text/event-stream; charset=utf-8"
    assert resp.headers["cache-control"] == "no-cache"
    assert "connection" not in resp.headers
    assert resp.headers["x-accel-buffering"] == "no"


def test_chat_stream_policy_faq_grounded_streams_rag_tokens_and_filters_classifier() -> None:
    saver = InMemorySaver()
    rag_model = _StreamingFakeChatModel(
        model_label="rag",
        stream_handler=lambda _msgs: _chunks_from_strings(["You have ", "30 days ", "to return."]),
    )
    rag_service = _make_offline_rag_service(
        chunks=[
            RetrievedChunk(
                chunk_id=1,
                content_hash="returns-policy-hash",
                content="Standard returns are accepted within 30 days of delivery.",
                chunk_metadata={"source": "returns_policy.md"},
                distance=0.08,
                similarity=0.92,
            )
        ],
        chat_model=rag_model,
    )

    # Classifier invokes a streaming model to confirm classify_intent tokens are filtered.
    classifier_stream_model = _StreamingFakeChatModel(
        model_label="classifier",
        stream_handler=lambda _msgs: _chunks_from_strings(["INTERNAL_CLASSIFIER_OUTPUT"]),
    )

    def _run_classifier(messages: Any, config: RunnableConfig) -> IntentClassification:
        classifier_stream_model.invoke(messages, config=config)
        return IntentClassification(intent=IntentType.POLICY_FAQ)

    graph = build_chat_graph(
        rag_service=rag_service,
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=RunnableLambda(_run_classifier),
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat/stream",
            json={
                "message": "What is your return window?",
                "thread_id": "t-rag-grounded",
                "customer_id": "cust-1",
            },
        )

    assert resp.status_code == 200
    assert "INTERNAL_CLASSIFIER_OUTPUT" not in resp.text
    frames = _parse_sse_frames(resp.text)
    assert frames == [
        ("token", {"content": "You have "}),
        ("token", {"content": "30 days "}),
        ("token", {"content": "to return."}),
        (
            "meta",
            {
                "thread_id": "t-rag-grounded",
                "intent": "policy_faq",
                "ticket_code": None,
                "sources": ["returns_policy.md"],
            },
        ),
        ("done", {"thread_id": "t-rag-grounded"}),
    ]


def test_chat_stream_policy_faq_ungrounded_emits_no_context_refusal() -> None:
    saver = InMemorySaver()
    rag_model = _StreamingFakeChatModel(
        model_label="rag-unused",
        stream_handler=lambda _msgs: _chunks_from_strings(["Should not be called"]),
    )
    rag_service = _make_offline_rag_service(chunks=[], chat_model=rag_model)
    graph = build_chat_graph(
        rag_service=rag_service,
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.POLICY_FAQ),
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat/stream",
            json={
                "message": "Do you sell submarines?",
                "thread_id": "t-rag-empty",
                "customer_id": "cust-1",
            },
        )

    assert resp.status_code == 200
    frames = _parse_sse_frames(resp.text)
    assert frames == [
        ("token", {"content": RAG_NO_CONTEXT_REFUSAL}),
        (
            "meta",
            {
                "thread_id": "t-rag-empty",
                "intent": "policy_faq",
                "ticket_code": None,
                "sources": [],
            },
        ),
        ("done", {"thread_id": "t-rag-empty"}),
    ]


def test_chat_stream_order_support_filters_tools_and_streams_final_answer() -> None:
    saver = InMemorySaver()
    order = _make_order(order_number="SR-2026-1001", customer_id="cust-101")
    ticket_service = _FakeTicketService(ticket_code="TCK-0001")
    rag_service = _FakeRAGService(
        chunks=[
            _FakeChunk(
                content="Opened electronics may be returned within 15 days.",
                chunk_metadata={"source": "returns_policy.md"},
                similarity=0.9,
            )
        ]
    )

    def _agent_stream(messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        tool_msgs = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if not tool_msgs:
            # Emit tool-call chunks (must NEVER be streamed to SSE clients).
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "get_order_status",
                        "args": '{"order_number": "SR-2026-1001"}',
                        "id": "call_order_1",
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "search_knowledge_base",
                        "args": '{"query": "return policy"}',
                        "id": "call_kb_1",
                        "index": 1,
                        "type": "tool_call_chunk",
                    }
                ],
            )
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "create_support_ticket",
                        "args": json.dumps(
                            {
                                "category": "return",
                                "order_number": "SR-2026-1001",
                                "summary": "Return headphones from order SR-2026-1001.",
                            }
                        ),
                        "id": "call_ticket_1",
                        "index": 2,
                        "type": "tool_call_chunk",
                    }
                ],
            )
            return
        yield from _chunks_from_strings(["Return ", "ticket TCK-0001 ", "is open."])

    agent_model = _StreamingFakeChatModel(model_label="agent", stream_handler=_agent_stream)
    graph = build_chat_graph(
        rag_service=rag_service,
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(order=order),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.ORDER_SUPPORT),
        agent_model=agent_model,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat/stream",
            json={
                "message": "Please open a return for SR-2026-1001.",
                "thread_id": "t-order-support",
                "customer_id": "cust-101",
            },
        )

    assert resp.status_code == 200
    # ToolMessage JSON and tool names must never leak into the SSE stream.
    assert "1Z999AA10123456784" not in resp.text
    assert "get_order_status" not in resp.text
    assert "create_support_ticket" not in resp.text
    frames = _parse_sse_frames(resp.text)
    assert frames == [
        ("token", {"content": "Return "}),
        ("token", {"content": "ticket TCK-0001 "}),
        ("token", {"content": "is open."}),
        (
            "meta",
            {
                "thread_id": "t-order-support",
                "intent": "order_support",
                "ticket_code": "TCK-0001",
                "sources": ["returns_policy.md"],
            },
        ),
        ("done", {"thread_id": "t-order-support"}),
    ]
    assert len(ticket_service.calls) == 1


def test_chat_stream_catalog_query_streams_product_answer_after_search_products() -> None:
    saver = InMemorySaver()
    product = _make_product()

    def _catalog_stream(messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        tool_msgs = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if not tool_msgs:
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "search_products",
                        "args": '{"query": "4K monitor"}',
                        "id": "call_prod_1",
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
            return
        yield from _chunks_from_strings(["We have ", "UltraView 27 4K Monitor ", "for $449.99."])

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(products=[product]),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.CATALOG_QUERY),
        agent_model=_StreamingFakeChatModel(model_label="catalog", stream_handler=_catalog_stream),
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat/stream",
            json={
                "message": "Do you have any 4K monitors?",
                "thread_id": "t-catalog",
                "customer_id": "cust-1",
            },
        )

    assert resp.status_code == 200
    assert "search_products" not in resp.text
    frames = _parse_sse_frames(resp.text)
    assert frames == [
        ("token", {"content": "We have "}),
        ("token", {"content": "UltraView 27 4K Monitor "}),
        ("token", {"content": "for $449.99."}),
        (
            "meta",
            {
                "thread_id": "t-catalog",
                "intent": "catalog_query",
                "ticket_code": None,
                "sources": [],
            },
        ),
        ("done", {"thread_id": "t-catalog"}),
    ]


def test_chat_stream_out_of_scope_emits_fallback_response() -> None:
    saver = InMemorySaver()
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.OUT_OF_SCOPE),
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat/stream",
            json={
                "message": "Who won the 1998 World Cup?",
                "thread_id": "t-oos",
                "customer_id": "cust-1",
            },
        )

    assert resp.status_code == 200
    frames = _parse_sse_frames(resp.text)
    assert frames == [
        ("token", {"content": OUT_OF_SCOPE_FALLBACK_RESPONSE}),
        (
            "meta",
            {
                "thread_id": "t-oos",
                "intent": "out_of_scope",
                "ticket_code": None,
                "sources": [],
            },
        ),
        ("done", {"thread_id": "t-oos"}),
    ]


def test_chat_stream_long_thread_filters_summarize_conversation_tokens() -> None:
    saver = InMemorySaver()
    summarizer_calls: list[list[BaseMessage]] = []

    def _summarizer_stream(messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        summarizer_calls.append(list(messages))
        yield from _chunks_from_strings(["INTERNAL_SUMMARY_", "SHOULD_NOT_STREAM"])

    summarizer_model = _StreamingFakeChatModel(
        model_label="summarizer",
        stream_handler=_summarizer_stream,
    )
    agent_model = _StreamingFakeChatModel(
        model_label="agent",
        stream_handler=lambda _msgs: _chunks_from_strings(["Visible ", "reply."]),
    )
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.CATALOG_QUERY),
        agent_model=agent_model,
        summarizer_model=summarizer_model,
        summarization_config=SummarizationConfig(
            trigger_messages=12,
            keep_messages=4,
        ),
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )

    with TestClient(app) as client:
        # 6 prior turns = 12 messages; turn 7 enters summarize_conversation with 13 messages (> 12).
        for turn in range(1, 8):
            resp = client.post(
                "/api/v1/chat/stream",
                json={
                    "message": f"Question {turn}",
                    "thread_id": "t-long-summary",
                    "customer_id": "cust-1",
                },
            )
            assert resp.status_code == 200
            assert "INTERNAL_SUMMARY_" not in resp.text
            assert "SHOULD_NOT_STREAM" not in resp.text
            frames = _parse_sse_frames(resp.text)
            assert frames[0] == ("token", {"content": "Visible "})
            assert frames[1] == ("token", {"content": "reply."})

    assert len(summarizer_calls) >= 1
    checkpoint_tuple = saver.get_tuple({"configurable": {"thread_id": "t-long-summary"}})
    assert checkpoint_tuple is not None
    channel_values = checkpoint_tuple.checkpoint["channel_values"]
    assert channel_values["summary"] == "INTERNAL_SUMMARY_SHOULD_NOT_STREAM"


# ---------------------------------------------------------------------------
# 4. Reconciliation & Fallback Edge Cases
# ---------------------------------------------------------------------------


def test_chat_stream_reconciles_ticket_gate_suffix_append() -> None:
    saver = InMemorySaver()
    ticket_service = _FakeTicketService(ticket_code="TCK-0001")

    def _agent_stream(messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        tool_msgs = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if not tool_msgs:
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "create_support_ticket",
                        "args": json.dumps(
                            {
                                "category": "return",
                                "order_number": "SR-2026-1001",
                                "summary": "Return request.",
                            }
                        ),
                        "id": "call_tck_append",
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
            return
        # Intentionally omit TCK-0001 so _gate_final_agent_message appends the confirmation suffix.
        yield from _chunks_from_strings(["I have ", "started your return."])

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.ORDER_SUPPORT),
        agent_model=_StreamingFakeChatModel(
            model_label="gate-append", stream_handler=_agent_stream
        ),
    )
    service = ChatService(graph=graph, checkpointer=saver)
    events = list(
        service.stream_chat(
            ChatRequest(
                message="Start a return",
                thread_id="t-gate-append",
                customer_id="cust-1",
            )
        )
    )

    assert events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="I have "),
        ),
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="started your return."),
        ),
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(
                content="\n\nYour support ticket TCK-0001 has been created."
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-gate-append",
                intent=IntentType.ORDER_SUPPORT,
                ticket_code="TCK-0001",
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-gate-append"),
        ),
    ]


def test_chat_stream_reconciles_ticket_gate_failure_override() -> None:
    saver = InMemorySaver()
    ticket_service = _FakeTicketService(error=RuntimeError("database write failed"))

    def _agent_stream(messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        tool_msgs = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if not tool_msgs:
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "create_support_ticket",
                        "args": json.dumps(
                            {
                                "category": "return",
                                "order_number": "SR-2026-1001",
                                "summary": "Return request.",
                            }
                        ),
                        "id": "call_tck_fail",
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
            return
        # Model wrongly claims ticket succeeded; _gate_final_agent_message must override it.
        yield from _chunks_from_strings(["Your ticket TCK-9999 is ready."])

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.ORDER_SUPPORT),
        agent_model=_StreamingFakeChatModel(model_label="gate-fail", stream_handler=_agent_stream),
    )
    service = ChatService(graph=graph, checkpointer=saver)
    events = list(
        service.stream_chat(
            ChatRequest(
                message="Start a return",
                thread_id="t-gate-fail",
                customer_id="cust-1",
            )
        )
    )

    assert events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content=TICKET_CREATION_FAILURE_RESPONSE),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-gate-fail",
                intent=IntentType.ORDER_SUPPORT,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-gate-fail"),
        ),
    ]
    assert all("TCK-9999" not in event.to_sse() for event in events)


def test_chat_stream_pre_first_token_primary_failure_falls_back_to_secondary_model() -> None:
    saver = InMemorySaver()

    def _failing_primary(_msgs: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        raise RuntimeError("primary provider 503")
        yield  # pragma: no cover

    primary_model = _StreamingFakeChatModel(
        model_label="primary",
        stream_handler=_failing_primary,
        structured_handler=lambda _msgs: IntentClassification(intent=IntentType.CATALOG_QUERY),
    )
    fallback_model = _StreamingFakeChatModel(
        model_label="fallback",
        stream_handler=lambda _msgs: _chunks_from_strings(["Fallback ", "answer."]),
        structured_handler=lambda _msgs: IntentClassification(intent=IntentType.CATALOG_QUERY),
    )

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        chat_model=primary_model,
        fallback_chat_model=fallback_model,
        intent_classifier=_make_classifier(IntentType.CATALOG_QUERY),
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat/stream",
            json={
                "message": "Any keyboards?",
                "thread_id": "t-fallback",
                "customer_id": "cust-1",
            },
        )

    assert resp.status_code == 200
    frames = _parse_sse_frames(resp.text)
    assert frames == [
        ("token", {"content": "Fallback "}),
        ("token", {"content": "answer."}),
        (
            "meta",
            {
                "thread_id": "t-fallback",
                "intent": "catalog_query",
                "ticket_code": None,
                "sources": [],
            },
        ),
        ("done", {"thread_id": "t-fallback"}),
    ]


def test_chat_stream_invoke_only_graph_protocol_stub() -> None:
    stub = _InvokeOnlyStubGraph(
        {
            "intent": IntentType.POLICY_FAQ.value,
            "final_response": "Invoke-only answer.",
            "ticket_code": None,
            "sources": ["faq.md"],
        }
    )
    service = ChatService(graph=stub)
    events = list(
        service.stream_chat(
            ChatRequest(message="Question", thread_id="t-invoke-stub", customer_id="cust-1")
        )
    )

    assert len(stub.invocations) == 1
    assert events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Invoke-only answer."),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-invoke-stub",
                intent=IntentType.POLICY_FAQ,
                ticket_code=None,
                sources=["faq.md"],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-invoke-stub"),
        ),
    ]


def test_chat_stream_filters_tool_call_text_chunks_and_langgraph_reemitted_ai_messages() -> None:
    stream_events: list[tuple[str, Any]] = [
        # Chunk carrying both text and tool_call_chunks must never be streamed.
        (
            "messages",
            (
                AIMessageChunk(
                    content="INTERNAL_TOOL_PREAMBLE",
                    tool_call_chunks=[
                        {
                            "name": "get_order_status",
                            "args": '{"order_number": "SR-2026-1001"}',
                            "id": "call_1",
                            "index": 0,
                            "type": "tool_call_chunk",
                        }
                    ],
                ),
                {"langgraph_node": "support_agent"},
            ),
        ),
        # Tool-call AIMessage and ToolMessage must never be streamed even under support_agent.
        (
            "messages",
            (
                AIMessage(
                    content="TOOL_CALL_AI_TEXT",
                    tool_calls=[
                        {
                            "name": "get_order_status",
                            "args": {"order_number": "SR-2026-1001"},
                            "id": "call_1",
                        }
                    ],
                ),
                {"langgraph_node": "support_agent"},
            ),
        ),
        (
            "messages",
            (
                ToolMessage(content='{"internal_tool_json": true}', tool_call_id="call_1"),
                {"langgraph_node": "support_agent"},
            ),
        ),
        # Round 1 plain text emitted before a tools round is kept in emitted_parts so final
        # reconciliation emits an authoritative replace event with only Round 2's final answer.
        (
            "messages",
            (AIMessageChunk(content="Checking now..."), {"langgraph_node": "support_agent"}),
        ),
        ("updates", {"tools": {"messages": []}}),
        # Round 2 final streamed chunks + LangGraph's re-emitted full AIMessage (must be skipped).
        ("messages", (AIMessageChunk(content="Order "), {"langgraph_node": "support_agent"})),
        ("messages", (AIMessageChunk(content="delivered."), {"langgraph_node": "support_agent"})),
        (
            "messages",
            (
                AIMessage(content="Order delivered."),
                {"langgraph_node": "support_agent", "ls_integration": "langgraph"},
            ),
        ),
        (
            "updates",
            {
                "format_response": {
                    "intent": IntentType.ORDER_SUPPORT.value,
                    "final_response": "Order delivered.",
                    "ticket_code": None,
                    "sources": [],
                }
            },
        ),
    ]
    service = ChatService(graph=_CustomStreamGraph(stream_events))
    events = list(
        service.stream_chat(
            ChatRequest(message="Check order", thread_id="t-filter-dedup", customer_id="cust-1")
        )
    )

    assert events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Checking now..."),
        ),
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Order "),
        ),
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="delivered."),
        ),
        ChatStreamEvent(
            event=StreamEventType.REPLACE,
            data=ChatStreamReplacePayload(content="Order delivered."),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-filter-dedup",
                intent=IntentType.ORDER_SUPPORT,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-filter-dedup"),
        ),
    ]


def test_chat_stream_exact_suffix_avoids_duplicate_space_and_replaces_trailing_mismatch() -> None:
    suffix_graph = _CustomStreamGraph(
        [
            ("messages", (AIMessageChunk(content="Return "), {"langgraph_node": "support_agent"})),
            (
                "updates",
                {
                    "format_response": {
                        "intent": IntentType.POLICY_FAQ.value,
                        "final_response": "Return to the store.",
                        "ticket_code": None,
                        "sources": [],
                    }
                },
            ),
        ]
    )
    suffix_events = list(
        ChatService(graph=suffix_graph).stream_chat(
            ChatRequest(message="How to return?", thread_id="t-exact-suffix", customer_id="cust-1")
        )
    )
    assert suffix_events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Return "),
        ),
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="to the store."),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-exact-suffix",
                intent=IntentType.POLICY_FAQ,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-exact-suffix"),
        ),
    ]

    mismatch_graph = _CustomStreamGraph(
        [
            ("messages", (AIMessageChunk(content="Return "), {"langgraph_node": "support_agent"})),
            (
                "updates",
                {
                    "format_response": {
                        "intent": IntentType.POLICY_FAQ.value,
                        "final_response": "Return",
                        "ticket_code": None,
                        "sources": [],
                    }
                },
            ),
        ]
    )
    mismatch_events = list(
        ChatService(graph=mismatch_graph).stream_chat(
            ChatRequest(message="Short answer", thread_id="t-trailing-space", customer_id="cust-1")
        )
    )
    assert mismatch_events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Return "),
        ),
        ChatStreamEvent(
            event=StreamEventType.REPLACE,
            data=ChatStreamReplacePayload(content="Return"),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-trailing-space",
                intent=IntentType.POLICY_FAQ,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-trailing-space"),
        ),
    ]


def test_chat_stream_replaces_hallucinated_ticket_code_over_http_sse() -> None:
    saver = InMemorySaver()
    ticket_service = _FakeTicketService(ticket_code="TCK-0001")

    def _agent_stream(messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        tool_msgs = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if not tool_msgs:
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "create_support_ticket",
                        "args": json.dumps(
                            {
                                "category": "return",
                                "order_number": "SR-2026-1001",
                                "summary": "Return request.",
                            }
                        ),
                        "id": "call_tck_hallucinated",
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
            return
        # Model hallucinates the wrong ticket code even though TCK-0001 succeeded.
        yield from _chunks_from_strings(["Your ticket ", "TCK-9999 is ready."])

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.ORDER_SUPPORT),
        agent_model=_StreamingFakeChatModel(
            model_label="hallucinated-ticket",
            stream_handler=_agent_stream,
        ),
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat/stream",
            json={
                "message": "Open a return ticket",
                "thread_id": "t-replace-http",
                "customer_id": "cust-1",
            },
        )

    assert resp.status_code == 200
    assert _parse_sse_frames(resp.text) == [
        ("token", {"content": "Your ticket "}),
        ("token", {"content": "TCK-9999 is ready."}),
        ("replace", {"content": "Your support ticket TCK-0001 has been created."}),
        (
            "meta",
            {
                "thread_id": "t-replace-http",
                "intent": "order_support",
                "ticket_code": "TCK-0001",
                "sources": [],
            },
        ),
        ("done", {"thread_id": "t-replace-http"}),
    ]


def test_chat_stream_preamble_before_failed_ticket_suppresses_false_claim_and_emits_replace() -> (
    None
):
    stream_events: list[tuple[str, Any]] = [
        (
            "messages",
            (
                AIMessageChunk(content="Let me open a ticket..."),
                {"langgraph_node": "support_agent"},
            ),
        ),
        (
            "updates",
            {
                "support_agent": {
                    "messages": [
                        AIMessage(
                            content="Let me open a ticket...",
                            tool_calls=[
                                {
                                    "id": "call_tck_preamble_fail",
                                    "name": "create_support_ticket",
                                    "args": {"category": "return", "summary": "Return."},
                                }
                            ],
                        )
                    ]
                }
            },
        ),
        (
            "updates",
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content=json.dumps({"status": "error", "error": "db down"}),
                            tool_call_id="call_tck_preamble_fail",
                        )
                    ]
                }
            },
        ),
        # Suppressed because create_support_ticket failed without any verified ticket.
        (
            "messages",
            (
                AIMessageChunk(content="Your ticket TCK-9999 is ready."),
                {"langgraph_node": "support_agent"},
            ),
        ),
        (
            "updates",
            {
                "format_response": {
                    "intent": IntentType.ORDER_SUPPORT.value,
                    "final_response": TICKET_CREATION_FAILURE_RESPONSE,
                    "ticket_code": None,
                    "sources": [],
                }
            },
        ),
    ]

    events = list(
        ChatService(graph=_CustomStreamGraph(stream_events)).stream_chat(
            ChatRequest(message="Open ticket", thread_id="t-preamble-fail", customer_id="cust-1")
        )
    )
    assert events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Let me open a ticket..."),
        ),
        ChatStreamEvent(
            event=StreamEventType.REPLACE,
            data=ChatStreamReplacePayload(content=TICKET_CREATION_FAILURE_RESPONSE),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-preamble-fail",
                intent=IntentType.ORDER_SUPPORT,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-preamble-fail"),
        ),
    ]
    assert all("TCK-9999" not in event.to_sse() for event in events)


def test_chat_stream_ticket_failure_then_retry_success_lifts_suppression() -> None:
    stream_events: list[tuple[str, Any]] = [
        (
            "updates",
            {
                "support_agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "call_tck_1",
                                    "name": "create_support_ticket",
                                    "args": {"category": "return", "summary": "Attempt 1"},
                                }
                            ],
                        )
                    ]
                }
            },
        ),
        (
            "updates",
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content=json.dumps({"status": "error", "error": "transient"}),
                            name="create_support_ticket",
                            tool_call_id="call_tck_1",
                        )
                    ]
                }
            },
        ),
        # Suppressed between failed attempt and retry.
        (
            "messages",
            (AIMessageChunk(content="SUPPRESSED_RETRY_TEXT"), {"langgraph_node": "support_agent"}),
        ),
        (
            "updates",
            {
                "support_agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "call_tck_2",
                                    "name": "create_support_ticket",
                                    "args": {"category": "return", "summary": "Attempt 2"},
                                }
                            ],
                        )
                    ]
                }
            },
        ),
        (
            "updates",
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content=json.dumps({"status": "ok", "ticket_code": "TCK-0002"}),
                            name="create_support_ticket",
                            tool_call_id="call_tck_2",
                        )
                    ]
                }
            },
        ),
        # Verified ticket succeeded: suppression is lifted and final tokens stream normally.
        ("messages", (AIMessageChunk(content="Ticket "), {"langgraph_node": "support_agent"})),
        (
            "messages",
            (AIMessageChunk(content="TCK-0002 is open."), {"langgraph_node": "support_agent"}),
        ),
        (
            "updates",
            {
                "format_response": {
                    "intent": IntentType.ORDER_SUPPORT.value,
                    "final_response": "Ticket TCK-0002 is open.",
                    "ticket_code": "TCK-0002",
                    "sources": [],
                }
            },
        ),
    ]

    events = list(
        ChatService(graph=_CustomStreamGraph(stream_events)).stream_chat(
            ChatRequest(message="Open ticket", thread_id="t-retry-ok", customer_id="cust-1")
        )
    )
    assert events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Ticket "),
        ),
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="TCK-0002 is open."),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-retry-ok",
                intent=IntentType.ORDER_SUPPORT,
                ticket_code="TCK-0002",
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-retry-ok"),
        ),
    ]
    assert all("SUPPRESSED_RETRY_TEXT" not in event.to_sse() for event in events)


def test_chat_stream_resumed_turn_after_failed_ticket_suppresses_support_agent_tokens() -> None:
    @dataclass(frozen=True)
    class _InterruptedCheckpointTuple:
        checkpoint: Mapping[str, Any]
        pending_writes: list[tuple[str, str, Any]]

    class _InterruptedCheckpointer:
        def __init__(self, cp_tuple: _InterruptedCheckpointTuple) -> None:
            self._cp_tuple = cp_tuple

        def get_tuple(self, config: RunnableConfig) -> _InterruptedCheckpointTuple:
            _ = config
            return self._cp_tuple

    checkpoint_tuple = _InterruptedCheckpointTuple(
        checkpoint={
            "channel_values": {
                "customer_id": "cust-1",
                "messages": [
                    HumanMessage(content="Start a return"),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "call_resumed_fail",
                                "name": "create_support_ticket",
                                "args": {"category": "return", "summary": "Return."},
                            }
                        ],
                    ),
                    ToolMessage(
                        content=json.dumps({"status": "error", "error": "db write failed"}),
                        tool_call_id="call_resumed_fail",
                    ),
                ],
                "final_response": "",
            }
        },
        pending_writes=[("task-1", "__error__", "interrupted")],
    )

    received_inputs: list[Any] = []

    class _ResumeCapturingGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            _ = (config, kwargs)
            received_inputs.append(input)
            yield (
                "messages",
                (
                    AIMessageChunk(content="Your ticket TCK-9999 is ready."),
                    {"langgraph_node": "support_agent"},
                ),
            )
            yield (
                "updates",
                {
                    "format_response": {
                        "intent": IntentType.ORDER_SUPPORT.value,
                        "final_response": TICKET_CREATION_FAILURE_RESPONSE,
                        "ticket_code": None,
                        "sources": [],
                    }
                },
            )

    service = ChatService(
        graph=_ResumeCapturingGraph(),
        checkpointer=_InterruptedCheckpointer(checkpoint_tuple),
    )
    events = list(
        service.stream_chat(
            ChatRequest(
                message="Start a return",
                thread_id="t-resumed-fail",
                customer_id="cust-1",
            )
        )
    )

    assert received_inputs == [None]
    assert events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content=TICKET_CREATION_FAILURE_RESPONSE),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-resumed-fail",
                intent=IntentType.ORDER_SUPPORT,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-resumed-fail"),
        ),
    ]
    assert all("TCK-9999" not in event.to_sse() for event in events)


def test_chat_stream_mid_attempt_primary_failure_with_fallback_emits_replace() -> None:
    saver = InMemorySaver()

    def _partial_then_fail_primary(_msgs: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        yield AIMessageChunk(content="Stale primary ")
        raise RuntimeError("primary stream interrupted")

    primary_model = _StreamingFakeChatModel(
        model_label="primary-mid-fail",
        stream_handler=_partial_then_fail_primary,
        structured_handler=lambda _msgs: IntentClassification(intent=IntentType.CATALOG_QUERY),
    )
    fallback_model = _StreamingFakeChatModel(
        model_label="fallback-clean",
        stream_handler=lambda _msgs: _chunks_from_strings(["Fallback ", "answer."]),
        structured_handler=lambda _msgs: IntentClassification(intent=IntentType.CATALOG_QUERY),
    )

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        chat_model=primary_model,
        fallback_chat_model=fallback_model,
        intent_classifier=_make_classifier(IntentType.CATALOG_QUERY),
    )
    service = ChatService(graph=graph, checkpointer=saver)
    events = list(
        service.stream_chat(
            ChatRequest(
                message="Any keyboards?",
                thread_id="t-fallback-replace",
                customer_id="cust-1",
            )
        )
    )

    assert events[-3:] == [
        ChatStreamEvent(
            event=StreamEventType.REPLACE,
            data=ChatStreamReplacePayload(content="Fallback answer."),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-fallback-replace",
                intent=IntentType.CATALOG_QUERY,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-fallback-replace"),
        ),
    ]


def test_chat_stream_invoke_only_stub_failure_emits_sanitized_error_and_releases_lock(
    caplog: pytest.LogCaptureFixture,
) -> None:
    saver = InMemorySaver()
    should_fail = True
    secret_detail = "boom sk-secret-invoke https://internal.invoke.local"

    class _FlakyInvokeOnlyGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            if should_fail:
                raise RuntimeError(secret_detail)
            return {
                "intent": IntentType.POLICY_FAQ.value,
                "final_response": "Recovered invoke answer.",
                "ticket_code": None,
                "sources": [],
            }

    service = ChatService(
        graph=_FlakyInvokeOnlyGraph(),
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )

    with caplog.at_level(logging.WARNING, logger="app.services.chat"):
        failed_events = list(
            service.stream_chat(
                ChatRequest(message="Hi", thread_id="t-invoke-fail", customer_id="cust-1")
            )
        )

    assert failed_events == [
        ChatStreamEvent(
            event=StreamEventType.ERROR,
            data=ChatStreamErrorPayload(
                detail="Chat assistant service is temporarily unavailable."
            ),
        )
    ]
    assert "sk-secret-invoke" not in caplog.text
    assert "internal.invoke.local" not in caplog.text

    should_fail = False
    ok_events = list(
        service.stream_chat(
            ChatRequest(message="Hi again", thread_id="t-invoke-fail", customer_id="cust-1")
        )
    )
    assert ok_events[0] == ChatStreamEvent(
        event=StreamEventType.TOKEN,
        data=ChatStreamTokenPayload(content="Recovered invoke answer."),
    )
    assert ok_events[-1] == ChatStreamEvent(
        event=StreamEventType.DONE,
        data=ChatStreamDonePayload(thread_id="t-invoke-fail"),
    )


def test_chat_stream_skips_invalid_provisional_nul_chunk_and_reconciles_final_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stream_events: list[tuple[str, Any]] = [
        ("messages", (AIMessageChunk(content="Hello "), {"langgraph_node": "support_agent"})),
        (
            "messages",
            (AIMessageChunk(content="corrupt\x00chunk"), {"langgraph_node": "support_agent"}),
        ),
        ("messages", (AIMessageChunk(content="world."), {"langgraph_node": "support_agent"})),
        (
            "updates",
            {
                "format_response": {
                    "intent": IntentType.CATALOG_QUERY.value,
                    "final_response": "Hello world.",
                    "ticket_code": None,
                    "sources": [],
                }
            },
        ),
    ]
    service = ChatService(graph=_CustomStreamGraph(stream_events))

    with caplog.at_level(logging.WARNING, logger="app.services.chat"):
        events = list(
            service.stream_chat(
                ChatRequest(message="Hi", thread_id="t-nul-skip", customer_id="cust-1")
            )
        )

    assert "Skipping invalid provisional stream token chunk" in caplog.text
    assert events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Hello "),
        ),
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="world."),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-nul-skip",
                intent=IntentType.CATALOG_QUERY,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-nul-skip"),
        ),
    ]

    # When every provisional chunk is invalid, reconciliation still emits the clean final answer.
    all_invalid_events: list[tuple[str, Any]] = [
        ("messages", (AIMessageChunk(content="bad\x00only"), {"langgraph_node": "rag_answer"})),
        (
            "updates",
            {
                "format_response": {
                    "intent": IntentType.POLICY_FAQ.value,
                    "final_response": "Clean final answer.",
                    "ticket_code": None,
                    "sources": ["returns.md"],
                }
            },
        ),
    ]
    reconciled = list(
        ChatService(graph=_CustomStreamGraph(all_invalid_events)).stream_chat(
            ChatRequest(message="Policy?", thread_id="t-nul-all", customer_id="cust-1")
        )
    )
    assert reconciled == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Clean final answer."),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-nul-all",
                intent=IntentType.POLICY_FAQ,
                ticket_code=None,
                sources=["returns.md"],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-nul-all"),
        ),
    ]

    # When a NUL chunk is skipped mid-answer, final reconciliation appends the missing clean suffix.
    suffix_events: list[tuple[str, Any]] = [
        ("messages", (AIMessageChunk(content="Hello "), {"langgraph_node": "support_agent"})),
        ("messages", (AIMessageChunk(content="bad\x00tail"), {"langgraph_node": "support_agent"})),
        (
            "updates",
            {
                "format_response": {
                    "intent": IntentType.CATALOG_QUERY.value,
                    "final_response": "Hello clean world.",
                    "ticket_code": None,
                    "sources": [],
                }
            },
        ),
    ]
    reconciled_suffix = list(
        ChatService(graph=_CustomStreamGraph(suffix_events)).stream_chat(
            ChatRequest(message="Hi", thread_id="t-nul-suffix", customer_id="cust-1")
        )
    )
    assert reconciled_suffix == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Hello "),
        ),
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="clean world."),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-nul-suffix",
                intent=IntentType.CATALOG_QUERY,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-nul-suffix"),
        ),
    ]


def test_chat_stream_early_disconnect_after_ticket_commit_resumes_without_duplicate_ticket() -> (
    None
):
    saver = InMemorySaver()
    ticket_service = _FakeTicketService(ticket_code="TCK-0001")

    def _agent_stream(messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        tool_msgs = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if not tool_msgs:
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "create_support_ticket",
                        "args": json.dumps(
                            {
                                "category": "return",
                                "order_number": "SR-2026-1001",
                                "summary": "Return headphones from SR-2026-1001.",
                            }
                        ),
                        "id": "call_tck_disconnect",
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
            return
        yield from _chunks_from_strings(["Ticket ", "TCK-0001 ", "created."])

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.ORDER_SUPPORT),
        agent_model=_StreamingFakeChatModel(
            model_label="disconnect-ticket", stream_handler=_agent_stream
        ),
    )
    service = ChatService(graph=graph, checkpointer=saver)
    request = ChatRequest(
        message="Please open a return for SR-2026-1001.",
        thread_id="t-ticket-disconnect-resume",
        customer_id="cust-101",
    )

    # Disconnect after the ticket tool has committed and the first token is emitted,
    # before format_response completes.
    first_stream = service.stream_chat(request)
    first_event = next(first_stream)
    assert first_event == ChatStreamEvent(
        event=StreamEventType.TOKEN,
        data=ChatStreamTokenPayload(content="Ticket "),
    )
    assert len(ticket_service.calls) == 1
    close_fn = getattr(first_stream, "close", None)
    assert callable(close_fn)
    close_fn()

    incomplete_cp = saver.get_tuple({"configurable": {"thread_id": "t-ticket-disconnect-resume"}})
    assert incomplete_cp is not None
    assert chat_service_module._has_incomplete_checkpoint(incomplete_cp) is True
    assert (
        chat_service_module._should_resume_interrupted_turn(
            incomplete_cp,
            message=request.message,
        )
        is True
    )

    # Retrying the same request resumes the incomplete checkpoint without a second ticket.
    retry_events = list(service.stream_chat(request))
    assert len(ticket_service.calls) == 1
    assert retry_events[-2:] == [
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-ticket-disconnect-resume",
                intent=IntentType.ORDER_SUPPORT,
                ticket_code="TCK-0001",
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-ticket-disconnect-resume"),
        ),
    ]
    emitted_text = "".join(
        ev.data.content
        for ev in retry_events
        if ev.event is StreamEventType.TOKEN and isinstance(ev.data, ChatStreamTokenPayload)
    )
    assert emitted_text == "Ticket TCK-0001 created."

    # Once completed, the checkpoint is finished and retrying the same text starts a fresh turn.
    completed_cp = saver.get_tuple({"configurable": {"thread_id": "t-ticket-disconnect-resume"}})
    assert completed_cp is not None
    assert chat_service_module._has_incomplete_checkpoint(completed_cp) is False
    assert (
        chat_service_module._should_resume_interrupted_turn(
            completed_cp,
            message=request.message,
        )
        is False
    )


def test_chat_stream_active_branch_channel_without_pending_writes_resumes_same_message_only() -> (
    None
):
    @dataclass(frozen=True)
    class _BranchCheckpointTuple:
        checkpoint: Mapping[str, Any]
        pending_writes: list[tuple[str, str, Any]]

    class _StaticCheckpointer:
        def __init__(self, cp_tuple: _BranchCheckpointTuple) -> None:
            self._cp_tuple = cp_tuple

        def get_tuple(self, config: RunnableConfig) -> _BranchCheckpointTuple:
            _ = config
            return self._cp_tuple

    branch_cp = _BranchCheckpointTuple(
        checkpoint={
            "channel_values": {
                "customer_id": "cust-1",
                "messages": [HumanMessage(content="Same message")],
                "final_response": "",
                "branch:to:format_response": None,
            }
        },
        pending_writes=[],
    )

    received_inputs: list[Any] = []

    class _InputCapturingGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            _ = (config, kwargs)
            received_inputs.append(input)
            yield (
                "updates",
                {
                    "format_response": {
                        "intent": IntentType.ORDER_SUPPORT.value,
                        "final_response": "Resumed answer.",
                        "ticket_code": None,
                        "sources": [],
                    }
                },
            )

    service = ChatService(
        graph=_InputCapturingGraph(),
        checkpointer=_StaticCheckpointer(branch_cp),
    )

    same_events = list(
        service.stream_chat(
            ChatRequest(message="Same message", thread_id="t-branch-cp", customer_id="cust-1")
        )
    )
    assert received_inputs[-1] is None
    assert same_events[-1] == ChatStreamEvent(
        event=StreamEventType.DONE,
        data=ChatStreamDonePayload(thread_id="t-branch-cp"),
    )

    # A different message must NOT resume the prior incomplete turn.
    diff_events = list(
        service.stream_chat(
            ChatRequest(message="Different message", thread_id="t-branch-cp", customer_id="cust-1")
        )
    )
    assert isinstance(received_inputs[-1], dict)
    assert received_inputs[-1]["thread_id"] == "t-branch-cp"
    assert diff_events[-1] == ChatStreamEvent(
        event=StreamEventType.DONE,
        data=ChatStreamDonePayload(thread_id="t-branch-cp"),
    )


def test_chat_stream_filters_chunk_tool_calls_non_mapping_metadata_and_malformed_items() -> None:
    stream_events: list[Any] = [
        # Malformed stream items must be ignored safely.
        "not-a-tuple",
        ("only-one",),
        ("too", "many", "items"),
        ("unknown_mode", {"payload": "ignored"}),
        ("messages", "not-a-pair"),
        # AIMessageChunk carrying tool_calls (not just tool_call_chunks) must never stream.
        (
            "messages",
            (
                AIMessageChunk(
                    content="SHOULD_NOT_STREAM_TOOL_CALL_CHUNK",
                    tool_calls=[
                        {
                            "name": "get_order_status",
                            "args": {"order_number": "SR-2026-1001"},
                            "id": "call_chunk_tc",
                        }
                    ],
                ),
                {"langgraph_node": "support_agent"},
            ),
        ),
        # Non-mapping metadata, missing node, and HumanMessage must never stream.
        ("messages", (AIMessageChunk(content="NO_META"), None)),
        ("messages", (AIMessageChunk(content="MISSING_NODE"), {})),
        ("messages", (HumanMessage(content="USER_ECHO"), {"langgraph_node": "support_agent"})),
        # Multimodal chunk with invalid text block types and non-text blocks yields empty/ignored.
        (
            "messages",
            (
                AIMessageChunk(
                    content=[
                        {"type": "text", "text": 123},  # type: ignore[list-item]
                        {"type": "image_url", "image_url": {"url": "https://example.invalid/a"}},
                    ]
                ),
                {"langgraph_node": "support_agent"},
            ),
        ),
        # Non-langgraph AIMessage without tool_calls from a streamable node IS streamed.
        (
            "messages",
            (AIMessage(content="Hello "), {"langgraph_node": "support_agent"}),
        ),
        (
            "messages",
            (AIMessageChunk(content="there."), {"langgraph_node": "support_agent"}),
        ),
        (
            "updates",
            {
                "format_response": {
                    "intent": IntentType.CATALOG_QUERY.value,
                    "final_response": "Hello there.",
                    "ticket_code": None,
                    "sources": [],
                }
            },
        ),
    ]

    events = list(
        ChatService(graph=_CustomStreamGraph(stream_events)).stream_chat(
            ChatRequest(message="Hi", thread_id="t-malformed-filter", customer_id="cust-1")
        )
    )
    assert events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Hello "),
        ),
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="there."),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-malformed-filter",
                intent=IntentType.CATALOG_QUERY,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-malformed-filter"),
        ),
    ]


@pytest.mark.parametrize(
    "bad_node_value",
    [
        ["support_agent"],
        {"node": "support_agent"},
        {"support_agent"},
        ("support_agent",),
        123,
        None,
    ],
)
def test_chat_stream_ignores_unhashable_and_non_str_langgraph_node_metadata(
    bad_node_value: Any,
) -> None:
    stream_events: list[tuple[str, Any]] = [
        (
            "messages",
            (
                AIMessageChunk(content="UNHASHABLE_CHUNK_IGNORED"),
                {"langgraph_node": bad_node_value},
            ),
        ),
        (
            "messages",
            (
                AIMessage(content="UNHASHABLE_AI_IGNORED"),
                {"langgraph_node": bad_node_value},
            ),
        ),
        ("messages", (AIMessageChunk(content="Hello "), {"langgraph_node": "support_agent"})),
        (
            "messages",
            (
                AIMessageChunk(content="MID_UNHASHABLE_IGNORED"),
                {"langgraph_node": bad_node_value},
            ),
        ),
        ("messages", (AIMessageChunk(content="world."), {"langgraph_node": "support_agent"})),
        (
            "updates",
            {
                "format_response": {
                    "intent": IntentType.CATALOG_QUERY.value,
                    "final_response": "Hello world.",
                    "ticket_code": None,
                    "sources": [],
                }
            },
        ),
    ]

    events = list(
        ChatService(graph=_CustomStreamGraph(stream_events)).stream_chat(
            ChatRequest(message="Hi", thread_id="t-unhashable-meta", customer_id="cust-1")
        )
    )
    assert events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Hello "),
        ),
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="world."),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-unhashable-meta",
                intent=IntentType.CATALOG_QUERY,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-unhashable-meta"),
        ),
    ]
    assert all("UNHASHABLE" not in ev.to_sse() for ev in events)


def test_chat_stream_nul_skip_with_divergent_final_answer_emits_replace_and_sanitizes_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_nul_chunk = "sk-secret\x00leaked"
    stream_events: list[tuple[str, Any]] = [
        ("messages", (AIMessageChunk(content="Hello "), {"langgraph_node": "support_agent"})),
        (
            "messages",
            (AIMessageChunk(content=secret_nul_chunk), {"langgraph_node": "support_agent"}),
        ),
        ("messages", (AIMessageChunk(content="world."), {"langgraph_node": "support_agent"})),
        (
            "updates",
            {
                "format_response": {
                    "intent": IntentType.CATALOG_QUERY.value,
                    "final_response": "Hello clean world.",
                    "ticket_code": None,
                    "sources": [],
                }
            },
        ),
    ]

    with caplog.at_level(logging.WARNING, logger="app.services.chat"):
        events = list(
            ChatService(graph=_CustomStreamGraph(stream_events)).stream_chat(
                ChatRequest(message="Hi", thread_id="t-nul-replace", customer_id="cust-1")
            )
        )

    assert "Skipping invalid provisional stream token chunk" in caplog.text
    assert "sk-secret" not in caplog.text
    assert events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Hello "),
        ),
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="world."),
        ),
        ChatStreamEvent(
            event=StreamEventType.REPLACE,
            data=ChatStreamReplacePayload(content="Hello clean world."),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-nul-replace",
                intent=IntentType.CATALOG_QUERY,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-nul-replace"),
        ),
    ]


def test_chat_stream_final_answer_containing_nul_emits_sanitized_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stream_events: list[tuple[str, Any]] = [
        (
            "updates",
            {
                "format_response": {
                    "intent": IntentType.CATALOG_QUERY.value,
                    "final_response": "bad\x00sk-secret-final",
                    "ticket_code": None,
                    "sources": [],
                }
            },
        ),
    ]

    with caplog.at_level(logging.WARNING, logger="app.services.chat"):
        events = list(
            ChatService(graph=_CustomStreamGraph(stream_events)).stream_chat(
                ChatRequest(message="Hi", thread_id="t-nul-final", customer_id="cust-1")
            )
        )

    assert events == [
        ChatStreamEvent(
            event=StreamEventType.ERROR,
            data=ChatStreamErrorPayload(
                detail="Chat assistant service is temporarily unavailable."
            ),
        )
    ]
    assert "sk-secret-final" not in caplog.text


@pytest.mark.parametrize(
    ("tool_name", "tool_content", "expect_suppressed"),
    [
        ("create_support_ticket", "not-valid-json", True),
        ("create_support_ticket", json.dumps({"status": "ok", "ticket_code": "   "}), True),
        ("get_order_status", json.dumps({"status": "error", "error": "not found"}), False),
    ],
)
def test_chat_stream_ticket_tool_outcome_edge_cases(
    tool_name: str,
    tool_content: str,
    expect_suppressed: bool,
) -> None:
    stream_events: list[tuple[str, Any]] = [
        (
            "updates",
            {
                "support_agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "call_edge_1",
                                    "name": tool_name,
                                    "args": {},
                                }
                            ],
                        )
                    ]
                }
            },
        ),
        (
            "updates",
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content=tool_content,
                            name=tool_name,
                            tool_call_id="call_edge_1",
                        )
                    ]
                }
            },
        ),
        (
            "messages",
            (AIMessageChunk(content="Agent reply."), {"langgraph_node": "support_agent"}),
        ),
        (
            "updates",
            {
                "format_response": {
                    "intent": IntentType.ORDER_SUPPORT.value,
                    "final_response": (
                        TICKET_CREATION_FAILURE_RESPONSE if expect_suppressed else "Agent reply."
                    ),
                    "ticket_code": None,
                    "sources": [],
                }
            },
        ),
    ]

    events = list(
        ChatService(graph=_CustomStreamGraph(stream_events)).stream_chat(
            ChatRequest(message="Help", thread_id="t-tool-edge", customer_id="cust-1")
        )
    )
    if expect_suppressed:
        assert events[0] == ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content=TICKET_CREATION_FAILURE_RESPONSE),
        )
        assert all("Agent reply." not in ev.to_sse() for ev in events)
    else:
        assert events[0] == ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Agent reply."),
        )
    assert events[-2].event is StreamEventType.META
    assert events[-1].event is StreamEventType.DONE


def test_chat_stream_disconnect_after_support_agent_before_format_response_resumes_cleanly() -> (
    None
):
    saver = InMemorySaver()
    ticket_service = _FakeTicketService(ticket_code="TCK-0001")

    def _agent_stream(messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        tool_msgs = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if not tool_msgs:
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "create_support_ticket",
                        "args": json.dumps(
                            {
                                "category": "return",
                                "order_number": "SR-2026-1001",
                                "summary": "Return headphones.",
                            }
                        ),
                        "id": "call_tck_pre_format",
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
            return
        yield from _chunks_from_strings(["Ticket ", "TCK-0001 ", "is open."])

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.ORDER_SUPPORT),
        agent_model=_StreamingFakeChatModel(
            model_label="pre-format-disconnect", stream_handler=_agent_stream
        ),
    )

    thread_id = "t-pre-format-resume"
    message = "Open return for SR-2026-1001"
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id, "customer_id": "cust-101"},
        "recursion_limit": 25,
    }

    # Drive the real graph up to the exact checkpoint committed after support_agent's final
    # AIMessage and before format_response executes, then close the stream.
    graph_iter = graph.stream(
        {
            "messages": [HumanMessage(content=message)],
            "customer_id": "cust-101",
            "thread_id": thread_id,
        },
        config=config,
        stream_mode=["updates"],
    )
    try:
        for _mode, payload in graph_iter:
            if isinstance(payload, Mapping) and "support_agent" in payload:
                sa_messages = payload["support_agent"].get("messages", [])
                if any(isinstance(msg, AIMessage) and not msg.tool_calls for msg in sa_messages):
                    break
    finally:
        graph_iter.close()

    assert len(ticket_service.calls) == 1
    cp = saver.get_tuple({"configurable": {"thread_id": thread_id}})
    assert cp is not None
    assert cp.checkpoint["channel_values"].get("final_response") == ""
    assert chat_service_module._has_incomplete_checkpoint(cp) is True
    assert chat_service_module._should_resume_interrupted_turn(cp, message=message) is True

    # Retrying the same request over HTTP resumes directly into format_response without creating
    # a second support ticket.
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat/stream",
            json={"message": message, "thread_id": thread_id, "customer_id": "cust-101"},
        )

    assert resp.status_code == 200
    assert len(ticket_service.calls) == 1
    assert _parse_sse_frames(resp.text) == [
        ("token", {"content": "Ticket TCK-0001 is open."}),
        (
            "meta",
            {
                "thread_id": thread_id,
                "intent": "order_support",
                "ticket_code": "TCK-0001",
                "sources": [],
            },
        ),
        ("done", {"thread_id": thread_id}),
    ]


def test_chat_stream_multi_turn_active_branch_resumes_without_duplicate_ticket() -> None:
    saver = InMemorySaver()
    ticket_service = _FakeTicketService()
    turn_intents = iter([IntentType.CATALOG_QUERY, IntentType.ORDER_SUPPORT])

    def _agent_stream(messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        last_human_idx = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        human_text = str(messages[last_human_idx].content)
        if human_text == "Do you sell headphones?":
            yield from _chunks_from_strings(["Yes, ", "we carry headphones."])
            return
        tool_msgs = [m for m in messages[last_human_idx + 1 :] if isinstance(m, ToolMessage)]
        if not tool_msgs:
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "create_support_ticket",
                        "args": json.dumps(
                            {
                                "category": "return",
                                "order_number": "SR-2026-1001",
                                "summary": "Turn B return request",
                            }
                        ),
                        "id": "call_turn_b_ticket",
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
            return
        yield from _chunks_from_strings(["Return ticket ", "TCK-0001 ", "created."])

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=RunnableLambda(
            lambda _msgs: IntentClassification(intent=next(turn_intents))
        ),
        agent_model=_StreamingFakeChatModel(
            model_label="multi-turn-branch-resume",
            stream_handler=_agent_stream,
        ),
    )

    thread_id = "t-multi-turn-branch-resume"
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )
    app.dependency_overrides[get_conversation_history_service] = lambda: ConversationHistoryService(
        checkpointer=saver
    )

    # Complete Turn A first so the thread already holds a persisted non-empty final_response.
    with TestClient(app) as client:
        turn_a = client.post(
            "/api/v1/chat/stream",
            json={
                "message": "Do you sell headphones?",
                "thread_id": thread_id,
                "customer_id": "cust-101",
            },
        )
        assert turn_a.status_code == 200
        assert _parse_sse_frames(turn_a.text)[-1] == ("done", {"thread_id": thread_id})

    cp_after_a = saver.get_tuple({"configurable": {"thread_id": thread_id}})
    assert cp_after_a is not None
    assert cp_after_a.checkpoint["channel_values"].get("final_response") == (
        "Yes, we carry headphones."
    )

    # Run Turn B on the same thread up to support_agent's final AIMessage and interrupt before
    # format_response executes.
    turn_b_message = "Open return for SR-2026-1001"
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id, "customer_id": "cust-101"},
        "recursion_limit": 25,
    }
    graph_iter = graph.stream(
        {
            "messages": [HumanMessage(content=turn_b_message)],
            "customer_id": "cust-101",
            "thread_id": thread_id,
        },
        config=config,
        stream_mode=["updates"],
    )
    try:
        for _mode, payload in graph_iter:
            if isinstance(payload, Mapping) and "support_agent" in payload:
                sa_messages = payload["support_agent"].get("messages", [])
                if any(isinstance(msg, AIMessage) and not msg.tool_calls for msg in sa_messages):
                    break
    finally:
        graph_iter.close()

    assert len(ticket_service.calls) == 1
    cp_after_b_interrupt = saver.get_tuple({"configurable": {"thread_id": thread_id}})
    assert cp_after_b_interrupt is not None
    assert any(
        isinstance(k, str) and k.startswith("branch:")
        for k in cp_after_b_interrupt.checkpoint["channel_values"]
    )
    assert (
        chat_service_module._should_resume_interrupted_turn(
            cp_after_b_interrupt,
            message=turn_b_message,
        )
        is True
    )

    # Retrying Turn B must resume directly into format_response without creating a second ticket.
    with TestClient(app) as client:
        turn_b_retry = client.post(
            "/api/v1/chat/stream",
            json={
                "message": turn_b_message,
                "thread_id": thread_id,
                "customer_id": "cust-101",
            },
        )
        assert turn_b_retry.status_code == 200
        assert len(ticket_service.calls) == 1
        assert _parse_sse_frames(turn_b_retry.text) == [
            ("token", {"content": "Return ticket TCK-0001 created."}),
            (
                "meta",
                {
                    "thread_id": thread_id,
                    "intent": "order_support",
                    "ticket_code": "TCK-0001",
                    "sources": [],
                },
            ),
            ("done", {"thread_id": thread_id}),
        ]

        history_resp = client.get(f"/api/v1/threads/{thread_id}/history")
        assert history_resp.status_code == 200
        assert history_resp.json() == [
            {"role": "user", "content": "Do you sell headphones?"},
            {"role": "assistant", "content": "Yes, we carry headphones."},
            {"role": "user", "content": turn_b_message},
            {"role": "assistant", "content": "Return ticket TCK-0001 created."},
        ]


def test_should_resume_interrupted_turn_active_branch_overrides_stale_final_response() -> None:
    @dataclass(frozen=True)
    class _SyntheticCheckpointTuple:
        checkpoint: Mapping[str, Any]
        pending_writes: Sequence[Any] = ()

    stale_branch_cp = _SyntheticCheckpointTuple(
        checkpoint={
            "channel_values": {
                "customer_id": "cust-1",
                "messages": [
                    HumanMessage(content="Turn A question"),
                    AIMessage(content="Turn A completed answer."),
                    HumanMessage(content="Turn B question"),
                    AIMessage(content="Turn B final agent answer."),
                ],
                # Simulate a stale non-empty final_response retained from Turn A while Turn B still
                # has an active branch pending format_response.
                "final_response": "Turn A completed answer.",
                "branch:to:format_response": None,
            }
        },
    )

    assert (
        chat_service_module._should_resume_interrupted_turn(
            stale_branch_cp,
            message="Turn B question",
        )
        is True
    )
    assert (
        chat_service_module._should_resume_interrupted_turn(
            stale_branch_cp,
            message="Turn C different message",
        )
        is False
    )

    completed_cp = _SyntheticCheckpointTuple(
        checkpoint={
            "channel_values": {
                "customer_id": "cust-1",
                "messages": [
                    HumanMessage(content="Turn B question"),
                    AIMessage(content="Turn B final agent answer."),
                ],
                "final_response": "Turn B final agent answer.",
            }
        },
    )
    assert (
        chat_service_module._should_resume_interrupted_turn(
            completed_cp,
            message="Turn B question",
        )
        is False
    )

    class _StaticCheckpointSaver:
        def get_tuple(self, config: RunnableConfig) -> Any:
            _ = config
            return stale_branch_cp

    received_inputs: list[Any] = []

    class _RecordingStreamGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            _ = (config, kwargs)
            received_inputs.append(input)
            yield (
                "updates",
                {
                    "format_response": {
                        "intent": IntentType.ORDER_SUPPORT.value,
                        "final_response": "Turn B final agent answer.",
                        "ticket_code": "TCK-0001",
                        "sources": [],
                    }
                },
            )

    service = ChatService(
        graph=_RecordingStreamGraph(),
        checkpointer=_StaticCheckpointSaver(),
    )

    same_msg_events = list(
        service.stream_chat(
            ChatRequest(
                message="Turn B question",
                thread_id="t-stale-branch",
                customer_id="cust-1",
            )
        )
    )
    assert same_msg_events[-1] == ChatStreamEvent(
        event=StreamEventType.DONE,
        data=ChatStreamDonePayload(thread_id="t-stale-branch"),
    )
    assert received_inputs[-1] is None

    diff_msg_events = list(
        service.stream_chat(
            ChatRequest(
                message="Turn C different message",
                thread_id="t-stale-branch",
                customer_id="cust-1",
            )
        )
    )
    assert diff_msg_events[-1] == ChatStreamEvent(
        event=StreamEventType.DONE,
        data=ChatStreamDonePayload(thread_id="t-stale-branch"),
    )
    assert isinstance(received_inputs[-1], dict)
    assert received_inputs[-1]["messages"][0].content == "Turn C different message"


# ---------------------------------------------------------------------------
# 5. Pre-Stream HTTP Errors (422, 403, 503), Mid-Stream Error & Lock Release
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"message": "   ", "thread_id": "t-1", "customer_id": "cust-1"},
        {"message": "hello", "thread_id": "bad/thread", "customer_id": "cust-1"},
        {"message": "hello", "thread_id": "t-1", "customer_id": ""},
        {"message": "hello\x00world", "thread_id": "t-1", "customer_id": "cust-1"},
    ],
)
def test_chat_stream_pre_stream_422_returns_json_not_sse(bad_payload: dict[str, Any]) -> None:
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=_InvokeOnlyStubGraph(
            {
                "intent": IntentType.OUT_OF_SCOPE.value,
                "final_response": "Unused",
                "ticket_code": None,
                "sources": [],
            }
        )
    )

    with TestClient(app) as client:
        resp = client.post("/api/v1/chat/stream", json=bad_payload)

    assert resp.status_code == 422
    assert resp.headers["content-type"].startswith("application/json")
    assert "detail" in resp.json()


def test_chat_stream_pre_stream_403_cross_customer_hijack_preserves_owner_thread() -> None:
    saver = InMemorySaver()
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.OUT_OF_SCOPE),
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )
    app.dependency_overrides[get_conversation_history_service] = lambda: ConversationHistoryService(
        checkpointer=saver
    )

    with TestClient(app) as client:
        owner_resp = client.post(
            "/api/v1/chat/stream",
            json={"message": "Hello", "thread_id": "t-owned", "customer_id": "cust-owner"},
        )
        assert owner_resp.status_code == 200

        hijack_resp = client.post(
            "/api/v1/chat/stream",
            json={"message": "Steal thread", "thread_id": "t-owned", "customer_id": "cust-other"},
        )
        assert hijack_resp.status_code == 403
        assert hijack_resp.headers["content-type"].startswith("application/json")
        assert hijack_resp.json() == {"detail": "Thread belongs to a different customer."}

        hist_resp = client.get("/api/v1/threads/t-owned/history")
        assert hist_resp.status_code == 200
        assert hist_resp.json() == [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": OUT_OF_SCOPE_FALLBACK_RESPONSE},
        ]


def test_chat_stream_pre_stream_503_storage_and_graph_factory_failures_are_sanitized(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_storage = "postgres://admin:supersecret@db.internal:5432/shop"
    secret_graph = "sk-secret-key-999 https://internal.llm.local/v1"

    def _broken_checkpointer() -> Any:
        raise RuntimeError(secret_storage)

    app_storage = create_app()
    app_storage.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=_InvokeOnlyStubGraph(
            {
                "intent": IntentType.OUT_OF_SCOPE.value,
                "final_response": "Unused",
                "ticket_code": None,
                "sources": [],
            }
        ),
        checkpointer_factory=_broken_checkpointer,
    )

    with caplog.at_level(logging.WARNING, logger="app.services.chat"):
        with TestClient(app_storage) as client:
            resp = client.post(
                "/api/v1/chat/stream",
                json={"message": "Hello", "thread_id": "t-503-db", "customer_id": "cust-1"},
            )

    assert resp.status_code == 503
    assert resp.headers["content-type"].startswith("application/json")
    assert resp.json() == {"detail": "Chat assistant service is temporarily unavailable."}
    assert secret_storage not in resp.text
    assert secret_storage not in caplog.text

    # Graph factory failure must also return HTTP 503 JSON and release the thread lock.
    saver = InMemorySaver()
    should_fail = True

    def _flaky_graph_factory() -> Any:
        if should_fail:
            raise RuntimeError(secret_graph)
        return _InvokeOnlyStubGraph(
            {
                "intent": IntentType.OUT_OF_SCOPE.value,
                "final_response": "Recovered!",
                "ticket_code": None,
                "sources": [],
            }
        )

    service = ChatService(
        graph_factory=_flaky_graph_factory,
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )
    app_graph = create_app()
    app_graph.dependency_overrides[get_chat_service] = lambda: service

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="app.services.chat"):
        with TestClient(app_graph) as client:
            resp_fail = client.post(
                "/api/v1/chat/stream",
                json={"message": "Hello", "thread_id": "t-503-graph", "customer_id": "cust-1"},
            )
            assert resp_fail.status_code == 503
            assert resp_fail.headers["content-type"].startswith("application/json")
            assert resp_fail.json() == {
                "detail": "Chat assistant service is temporarily unavailable."
            }
            assert "sk-secret-key-999" not in resp_fail.text
            assert "internal.llm.local" not in resp_fail.text
            assert "sk-secret-key-999" not in caplog.text
            assert "internal.llm.local" not in caplog.text

            # Verify lock was released by immediately running a succeeding turn.
            should_fail = False
            resp_ok = client.post(
                "/api/v1/chat/stream",
                json={
                    "message": "Hello again",
                    "thread_id": "t-503-graph",
                    "customer_id": "cust-1",
                },
            )
            assert resp_ok.status_code == 200
            assert _parse_sse_frames(resp_ok.text)[0] == ("token", {"content": "Recovered!"})


def test_chat_stream_mid_stream_failure_emits_single_sanitized_error_and_no_meta_or_done(
    caplog: pytest.LogCaptureFixture,
) -> None:
    saver = InMemorySaver()
    secret_error = "boom sk-secret-999 https://internal.local"

    def _partial_then_boom(_msgs: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        yield AIMessageChunk(content="Partial ")
        raise RuntimeError(secret_error)

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.CATALOG_QUERY),
        agent_model=_StreamingFakeChatModel(
            model_label="mid-fail",
            stream_handler=_partial_then_boom,
        ),
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )

    with caplog.at_level(logging.WARNING, logger="app.services.chat"):
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/chat/stream",
                json={
                    "message": "Show laptops",
                    "thread_id": "t-mid-error",
                    "customer_id": "cust-1",
                },
            )

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    frames = _parse_sse_frames(resp.text)
    assert frames == [
        ("token", {"content": "Partial "}),
        ("error", {"detail": "Chat assistant service is temporarily unavailable."}),
    ]
    assert "sk-secret-999" not in resp.text
    assert "internal.local" not in resp.text
    assert "sk-secret-999" not in caplog.text
    assert "internal.local" not in caplog.text


@pytest.mark.parametrize(
    "stream_events",
    [
        # Stream completes without format_response update.
        [("messages", (AIMessageChunk(content="Hello"), {"langgraph_node": "support_agent"}))],
        # Stream emits invalid format_response payload (missing intent).
        [("updates", {"format_response": {"final_response": "Answer without intent"}})],
    ],
)
def test_chat_stream_missing_or_invalid_final_state_emits_sanitized_error(
    stream_events: list[tuple[str, Any]],
) -> None:
    service = ChatService(graph=_CustomStreamGraph(stream_events))
    events = list(
        service.stream_chat(
            ChatRequest(message="Hi", thread_id="t-bad-state", customer_id="cust-1")
        )
    )

    assert events[-1] == ChatStreamEvent(
        event=StreamEventType.ERROR,
        data=ChatStreamErrorPayload(detail="Chat assistant service is temporarily unavailable."),
    )
    assert all(e.event not in {StreamEventType.META, StreamEventType.DONE} for e in events)


def test_chat_stream_early_disconnect_and_unstarted_close_release_turn_lock() -> None:
    saver = InMemorySaver()
    allow_second_chunk = Event()
    turn_counter = 0

    def _gated_or_fast(_msgs: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        nonlocal turn_counter
        turn_counter += 1
        if turn_counter == 1:
            yield AIMessageChunk(content="First ")
            allow_second_chunk.wait(timeout=5.0)
            yield AIMessageChunk(content="second")
            return
        yield AIMessageChunk(content="Second turn ok")

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.CATALOG_QUERY),
        agent_model=_StreamingFakeChatModel(
            model_label="disconnect", stream_handler=_gated_or_fast
        ),
    )
    service = ChatService(
        graph=graph,
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )

    # 1. Close before first iteration must release the turn lock.
    unstarted = service.stream_chat(
        ChatRequest(message="Unstarted", thread_id="t-disconnect", customer_id="cust-1")
    )
    close_fn = getattr(unstarted, "close", None)
    assert callable(close_fn)
    close_fn()

    # 2. Read only the first token, then close early (simulating client disconnect).
    active = service.stream_chat(
        ChatRequest(message="Turn 1", thread_id="t-disconnect", customer_id="cust-1")
    )
    first_event = next(active)
    assert first_event == ChatStreamEvent(
        event=StreamEventType.TOKEN,
        data=ChatStreamTokenPayload(content="First "),
    )
    active_close = getattr(active, "close", None)
    assert callable(active_close)
    active_close()
    allow_second_chunk.set()

    # 3. Immediately run a second turn on the same thread_id without waiting or timing out.
    follow_up = list(
        service.stream_chat(
            ChatRequest(message="Turn 2", thread_id="t-disconnect", customer_id="cust-1")
        )
    )
    assert follow_up == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Second turn ok"),
        ),
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-disconnect",
                intent=IntentType.CATALOG_QUERY,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-disconnect"),
        ),
    ]


def test_chat_stream_http_client_early_close_releases_turn_lock() -> None:
    saver = InMemorySaver()
    third_chunk_requested = Event()
    first_stream_closed = Event()
    call_count = 0

    class _BackpressureHttpCloseGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal call_count
            _ = (input, config, kwargs)
            call_count += 1
            current_call = call_count

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 1 "), {"langgraph_node": "support_agent"}),
                    )
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 2 "), {"langgraph_node": "support_agent"}),
                    )
                    if current_call == 1:
                        third_chunk_requested.set()
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 3"), {"langgraph_node": "support_agent"}),
                    )
                    yield (
                        "updates",
                        {
                            "format_response": {
                                "intent": IntentType.CATALOG_QUERY.value,
                                "final_response": "Chunk 1 Chunk 2 Chunk 3",
                                "ticket_code": None,
                                "sources": [],
                            }
                        },
                    )
                finally:
                    if current_call == 1:
                        first_stream_closed.set()

            return _gen()

    service = ChatService(
        graph=_BackpressureHttpCloseGraph(),
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={"message": "First", "thread_id": "t-http-close", "customer_id": "cust-1"},
        ) as stream_resp:
            assert stream_resp.status_code == 200
            line_iter = stream_resp.iter_lines()
            first_line = next(line_iter)
            assert first_line == "event: token"
            # Under Starlette's unbuffered streaming TestClient transport, Chunk 2 blocks on
            # body_tx.send so the server-side iterator is genuinely still active at context exit.
            assert not third_chunk_requested.is_set()
            assert not first_stream_closed.is_set()

        assert first_stream_closed.is_set()
        assert not third_chunk_requested.is_set()

        # Immediately issue a second request on the same thread_id.
        second_resp = client.post(
            "/api/v1/chat/stream",
            json={"message": "Second", "thread_id": "t-http-close", "customer_id": "cust-1"},
        )
        assert second_resp.status_code == 200
        frames = _parse_sse_frames(second_resp.text)
        assert frames[-1] == ("done", {"thread_id": "t-http-close"})


def test_chat_stream_asgi_2_3_http_disconnect_closes_stream_and_releases_turn_lock() -> None:
    saver = InMemorySaver()
    stream_closed = Event()
    second_chunk_requested = Event()
    call_count = 0

    class _DisconnectAwareGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal call_count
            _ = (input, config, kwargs)
            call_count += 1
            current_call = call_count

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 1 "), {"langgraph_node": "support_agent"}),
                    )
                    if current_call == 1:
                        second_chunk_requested.set()
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 2"), {"langgraph_node": "support_agent"}),
                    )
                    yield (
                        "updates",
                        {
                            "format_response": {
                                "intent": IntentType.CATALOG_QUERY.value,
                                "final_response": "Chunk 1 Chunk 2",
                                "ticket_code": None,
                                "sources": [],
                            }
                        },
                    )
                finally:
                    if current_call == 1:
                        stream_closed.set()

            return _gen()

    service = ChatService(
        graph=_DisconnectAwareGraph(),
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service

    body_bytes = json.dumps(
        {"message": "First", "thread_id": "t-asgi-23-disconnect", "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run_disconnect() -> list[bytes]:
        request_sent = False
        disconnect_trigger = asyncio.Event()
        sent_chunks: list[bytes] = []

        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnect_trigger.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.body":
                chunk = bytes(message.get("body", b""))
                if chunk:
                    sent_chunks.append(chunk)
                    disconnect_trigger.set()
                    # Allow listen_for_disconnect task to process http.disconnect and cancel stream.
                    await asyncio.sleep(0)

        await app(scope, receive, send)
        return sent_chunks

    sent_chunks = asyncio.run(_run_disconnect())
    assert len(sent_chunks) == 1
    assert _parse_sse_frames(sent_chunks[0].decode("utf-8")) == [("token", {"content": "Chunk 1 "})]
    assert stream_closed.is_set()
    assert not second_chunk_requested.is_set()
    assert (
        id(saver),
        "t-asgi-23-disconnect",
    ) not in chat_service_module._thread_claim_coordinator._slots

    # Immediately verify a follow-up request on the same thread_id succeeds without waiting/503.
    with TestClient(app) as client:
        follow_up = client.post(
            "/api/v1/chat/stream",
            json={
                "message": "Second",
                "thread_id": "t-asgi-23-disconnect",
                "customer_id": "cust-1",
            },
        )
        assert follow_up.status_code == 200
        frames = _parse_sse_frames(follow_up.text)
        assert frames[-1] == ("done", {"thread_id": "t-asgi-23-disconnect"})


def test_chat_stream_asgi_2_4_send_oserror_closes_stream_and_releases_turn_lock() -> None:
    saver = InMemorySaver()
    stream_closed = Event()
    call_count = 0

    class _DisconnectAwareGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal call_count
            _ = (input, config, kwargs)
            call_count += 1
            current_call = call_count

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 1 "), {"langgraph_node": "support_agent"}),
                    )
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 2"), {"langgraph_node": "support_agent"}),
                    )
                    yield (
                        "updates",
                        {
                            "format_response": {
                                "intent": IntentType.CATALOG_QUERY.value,
                                "final_response": "Chunk 1 Chunk 2",
                                "ticket_code": None,
                                "sources": [],
                            }
                        },
                    )
                finally:
                    if current_call == 1:
                        stream_closed.set()

            return _gen()

    service = ChatService(
        graph=_DisconnectAwareGraph(),
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service

    body_bytes = json.dumps(
        {"message": "First", "thread_id": "t-asgi-24-disconnect", "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run_oserror_disconnect() -> None:
        request_sent = False
        body_send_count = 0

        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return {"type": "http.disconnect"}  # pragma: no cover

        async def send(message: dict[str, Any]) -> None:
            nonlocal body_send_count
            if message["type"] == "http.response.body":
                body_send_count += 1
                if body_send_count >= 2:
                    raise OSError("Connection reset by peer")

        await app(scope, receive, send)

    with pytest.raises(ClientDisconnect):
        asyncio.run(_run_oserror_disconnect())

    assert stream_closed.is_set()
    assert (
        id(saver),
        "t-asgi-24-disconnect",
    ) not in chat_service_module._thread_claim_coordinator._slots

    # Follow-up request on the same thread_id must succeed immediately.
    with TestClient(app) as client:
        follow_up = client.post(
            "/api/v1/chat/stream",
            json={
                "message": "Second",
                "thread_id": "t-asgi-24-disconnect",
                "customer_id": "cust-1",
            },
        )
        assert follow_up.status_code == 200
        frames = _parse_sse_frames(follow_up.text)
        assert frames[-1] == ("done", {"thread_id": "t-asgi-24-disconnect"})


def test_chat_stream_asgi_disconnect_runs_cleanup_off_event_loop_shielded_and_holds_lock() -> None:
    saver = InMemorySaver()
    cleanup_started = Event()
    allow_cleanup_finish = Event()
    cleanup_completed = Event()
    cleanup_thread_ids: list[int] = []
    call_count = 0

    class _BlockingCloseGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal call_count
            _ = (input, config, kwargs)
            call_count += 1
            current_call = call_count

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 1 "), {"langgraph_node": "support_agent"}),
                    )
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 2"), {"langgraph_node": "support_agent"}),
                    )
                    yield (
                        "updates",
                        {
                            "format_response": {
                                "intent": IntentType.CATALOG_QUERY.value,
                                "final_response": "Chunk 1 Chunk 2",
                                "ticket_code": None,
                                "sources": [],
                            }
                        },
                    )
                finally:
                    if current_call == 1:
                        cleanup_thread_ids.append(threading.get_ident())
                        cleanup_started.set()
                        assert allow_cleanup_finish.wait(timeout=5.0), (
                            "Cleanup release gate was never opened."
                        )
                        cleanup_completed.set()

            return _gen()

    service = ChatService(
        graph=_BlockingCloseGraph(),
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service

    thread_id = "t-offloop-cleanup"
    body_bytes = json.dumps(
        {"message": "First", "thread_id": thread_id, "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run() -> tuple[int, bool, bool]:
        event_loop_thread_id = threading.get_ident()
        request_sent = False
        first_chunk_sent = anyio.Event()
        request_cancel_scope = anyio.CancelScope()

        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await anyio.sleep_forever()
            return {"type": "http.disconnect"}  # pragma: no cover

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.body" and message.get("body"):
                first_chunk_sent.set()
                await anyio.sleep(0)

        async def _run_request() -> None:
            with request_cancel_scope:
                await app(scope, receive, send)

        loop_progressed_during_cleanup = False
        lock_held_during_cleanup = False
        async with anyio.create_task_group() as tg:
            tg.start_soon(_run_request)
            try:
                with anyio.fail_after(5.0):
                    await first_chunk_sent.wait()
                # Cancel the request's outer AnyIO cancel scope mid-stream: cleanup must still
                # execute to completion because _ClosableStreamingResponse shields _on_close.
                request_cancel_scope.cancel()

                started = await anyio.to_thread.run_sync(cleanup_started.wait, 5.0)
                assert started, "Stream cleanup did not start under outer CancelScope cancellation."

                # Event loop must stay responsive while synchronous cleanup runs in a worker thread.
                await anyio.sleep(0)
                loop_progressed_during_cleanup = True

                # Turn lock must remain held until cleanup finishes so follow-ups cannot overlap.
                slot = chat_service_module._thread_claim_coordinator._slots.get(
                    (id(saver), thread_id)
                )
                lock_held_during_cleanup = slot is not None and slot.busy
                assert not cleanup_completed.is_set()
            finally:
                allow_cleanup_finish.set()
                request_cancel_scope.cancel()

        return event_loop_thread_id, loop_progressed_during_cleanup, lock_held_during_cleanup

    event_loop_tid, loop_progressed, lock_held = anyio.run(_run)
    assert loop_progressed is True
    assert lock_held is True
    assert cleanup_completed.is_set()
    assert len(cleanup_thread_ids) == 1
    assert cleanup_thread_ids[0] != event_loop_tid
    assert (id(saver), thread_id) not in chat_service_module._thread_claim_coordinator._slots

    # Once shielded worker cleanup completes, the turn lock is released for follow-up requests.
    with TestClient(app) as client:
        follow_up = client.post(
            "/api/v1/chat/stream",
            json={"message": "Second", "thread_id": thread_id, "customer_id": "cust-1"},
        )
        assert follow_up.status_code == 200
        assert _parse_sse_frames(follow_up.text)[-1] == ("done", {"thread_id": thread_id})


def test_chat_stream_concurrent_cross_customer_403_and_same_customer_timeout_503() -> None:
    saver = InMemorySaver()
    first_chunk_emitted = Event()
    allow_finish = Event()
    call_number = 0

    def _gated_stream(_msgs: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        nonlocal call_number
        call_number += 1
        if call_number == 1:
            yield AIMessageChunk(content="Turn 1 ")
            first_chunk_emitted.set()
            assert allow_finish.wait(timeout=5.0), "Turn 1 gate was never released."
            yield AIMessageChunk(content="done.")
            return
        yield AIMessageChunk(content="Turn 2 ok.")

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.CATALOG_QUERY),
        agent_model=_StreamingFakeChatModel(model_label="concurrent", stream_handler=_gated_stream),
    )
    service = ChatService(
        graph=graph,
        checkpointer=saver,
        turn_lock_timeout_seconds=0.15,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service

    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        turn1_future = pool.submit(
            client.post,
            "/api/v1/chat/stream",
            json={
                "message": "Hold turn",
                "thread_id": "t-concurrent-stream",
                "customer_id": "cust-owner",
            },
        )
        try:
            assert first_chunk_emitted.wait(timeout=3.0), "Turn 1 did not start streaming."

            # Different customer must fast-fail with HTTP 403 JSON without waiting for Turn 1.
            hijack_resp = client.post(
                "/api/v1/chat/stream",
                json={
                    "message": "Hijack mid-stream",
                    "thread_id": "t-concurrent-stream",
                    "customer_id": "cust-other",
                },
            )
            assert hijack_resp.status_code == 403
            assert hijack_resp.headers["content-type"].startswith("application/json")
            assert hijack_resp.json() == {"detail": "Thread belongs to a different customer."}

            # Same customer waiting past turn_lock_timeout_seconds gets HTTP 503 JSON.
            timeout_resp = client.post(
                "/api/v1/chat/stream",
                json={
                    "message": "Concurrent same customer",
                    "thread_id": "t-concurrent-stream",
                    "customer_id": "cust-owner",
                },
            )
            assert timeout_resp.status_code == 503
            assert timeout_resp.headers["content-type"].startswith("application/json")
            assert timeout_resp.json() == {
                "detail": "Chat assistant service is temporarily unavailable."
            }
        finally:
            allow_finish.set()

        turn1_resp = turn1_future.result(timeout=5.0)
        assert turn1_resp.status_code == 200
        assert _parse_sse_frames(turn1_resp.text)[-1] == (
            "done",
            {"thread_id": "t-concurrent-stream"},
        )

        # Once Turn 1 finishes, the same customer can immediately run Turn 2.
        turn2_resp = client.post(
            "/api/v1/chat/stream",
            json={
                "message": "After turn 1",
                "thread_id": "t-concurrent-stream",
                "customer_id": "cust-owner",
            },
        )
        assert turn2_resp.status_code == 200
        frames = _parse_sse_frames(turn2_resp.text)
        assert frames[0] == ("token", {"content": "Turn 2 ok."})
        assert frames[-1] == ("done", {"thread_id": "t-concurrent-stream"})


def test_chat_stream_waiters_saturating_default_threadpool_do_not_stall_active_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    allow_second_chunk = Event()
    call_count = 0

    class _GatedPoolSaturationGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal call_count
            _ = (input, config, kwargs)
            call_count += 1
            current_call = call_count

            def _gen() -> Iterator[tuple[str, Any]]:
                if current_call == 1:
                    yield (
                        "messages",
                        (AIMessageChunk(content="Turn 1 "), {"langgraph_node": "support_agent"}),
                    )
                    assert allow_second_chunk.wait(timeout=5.0), "Turn 1 gate was never released."
                    yield (
                        "messages",
                        (AIMessageChunk(content="finished."), {"langgraph_node": "support_agent"}),
                    )
                    yield (
                        "updates",
                        {
                            "format_response": {
                                "intent": IntentType.CATALOG_QUERY.value,
                                "final_response": "Turn 1 finished.",
                                "ticket_code": None,
                                "sources": [],
                            }
                        },
                    )
                    return

                yield (
                    "messages",
                    (
                        AIMessageChunk(content=f"Waiter {current_call} ok."),
                        {"langgraph_node": "support_agent"},
                    ),
                )
                yield (
                    "updates",
                    {
                        "format_response": {
                            "intent": IntentType.CATALOG_QUERY.value,
                            "final_response": f"Waiter {current_call} ok.",
                            "ticket_code": None,
                            "sources": [],
                        }
                    },
                )

            return _gen()

    service = ChatService(
        graph=_GatedPoolSaturationGraph(),
        checkpointer=saver,
        turn_lock_timeout_seconds=5.0,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service

    thread_id = "t-pool-saturation"

    async def _run() -> dict[str, tuple[int, list[tuple[str, dict[str, Any]]]]]:
        default_limiter = anyio.to_thread.current_default_thread_limiter()
        original_tokens = default_limiter.total_tokens
        default_limiter.total_tokens = 2
        first_chunk_sent = anyio.Event()
        results: dict[str, tuple[int, list[tuple[str, dict[str, Any]]]]] = {}

        async def _call_stream(label: str, message: str, signal_first: bool = False) -> None:
            body_bytes = json.dumps(
                {"message": message, "thread_id": thread_id, "customer_id": "cust-1"}
            ).encode("utf-8")
            request_sent = False
            status_code = 0
            chunks: list[bytes] = []

            scope: dict[str, Any] = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/api/v1/chat/stream",
                "raw_path": b"/api/v1/chat/stream",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body_bytes)).encode("ascii")),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("testserver", 80),
            }

            async def receive() -> dict[str, Any]:
                nonlocal request_sent
                if not request_sent:
                    request_sent = True
                    return {"type": "http.request", "body": body_bytes, "more_body": False}
                await anyio.sleep_forever()
                return {"type": "http.disconnect"}  # pragma: no cover

            async def send(message_obj: dict[str, Any]) -> None:
                nonlocal status_code
                if message_obj["type"] == "http.response.start":
                    status_code = int(message_obj["status"])
                elif message_obj["type"] == "http.response.body":
                    chunk = bytes(message_obj.get("body", b""))
                    if chunk:
                        chunks.append(chunk)
                        if signal_first and not first_chunk_sent.is_set():
                            first_chunk_sent.set()

            await app(scope, receive, send)
            results[label] = (status_code, _parse_sse_frames(b"".join(chunks).decode("utf-8")))

        try:
            with anyio.fail_after(5.0):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(_call_stream, "turn1", "First", True)
                    await first_chunk_sent.wait()
                    slot = chat_service_module._thread_claim_coordinator._slots[
                        (id(saver), thread_id)
                    ]
                    assert slot.busy is True
                    original_wait = slot.condition.wait
                    waiters_in_slot = 0
                    both_waiters_waiting = anyio.Event()

                    def _signaling_wait(timeout: float | None = None) -> bool:
                        nonlocal waiters_in_slot
                        waiters_in_slot += 1
                        if waiters_in_slot == 2:
                            anyio.from_thread.run_sync(both_waiters_waiting.set)
                        return original_wait(timeout=timeout)

                    with monkeypatch.context() as mp:
                        mp.setattr(slot.condition, "wait", _signaling_wait)
                        # Saturate AnyIO's default threadpool with same-thread turn-slot waiters.
                        tg.start_soon(_call_stream, "waiter1", "Waiter 1")
                        tg.start_soon(_call_stream, "waiter2", "Waiter 2")
                        await both_waiters_waiting.wait()
                        assert default_limiter.borrowed_tokens == default_limiter.total_tokens
                        assert slot.waiters == 3
                    # Turn 1 must finish advancing and cleaning up on its dedicated limiter even
                    # while every default threadpool worker is blocked in acquire_turn.
                    allow_second_chunk.set()
        finally:
            allow_second_chunk.set()
            default_limiter.total_tokens = original_tokens

        return results

    results = anyio.run(_run)
    assert results["turn1"][0] == 200
    assert results["turn1"][1] == [
        ("token", {"content": "Turn 1 "}),
        ("token", {"content": "finished."}),
        (
            "meta",
            {
                "thread_id": thread_id,
                "intent": "catalog_query",
                "ticket_code": None,
                "sources": [],
            },
        ),
        ("done", {"thread_id": thread_id}),
    ]
    for label in ("waiter1", "waiter2"):
        status_code, frames = results[label]
        assert status_code == 200
        assert frames[-1] == ("done", {"thread_id": thread_id})


def test_chat_stream_disconnect_cleanup_completes_while_default_threadpool_is_saturated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    turn1_closed = Event()
    call_count = 0

    class _DisconnectUnderSaturationGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal call_count
            _ = (input, config, kwargs)
            call_count += 1
            current_call = call_count

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    yield (
                        "messages",
                        (
                            AIMessageChunk(content=f"Turn {current_call} ok."),
                            {"langgraph_node": "support_agent"},
                        ),
                    )
                    yield (
                        "updates",
                        {
                            "format_response": {
                                "intent": IntentType.CATALOG_QUERY.value,
                                "final_response": f"Turn {current_call} ok.",
                                "ticket_code": None,
                                "sources": [],
                            }
                        },
                    )
                finally:
                    if current_call == 1:
                        turn1_closed.set()

            return _gen()

    service = ChatService(
        graph=_DisconnectUnderSaturationGraph(),
        checkpointer=saver,
        turn_lock_timeout_seconds=5.0,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service

    thread_id = "t-disconnect-pool-saturation"

    async def _run() -> dict[str, tuple[int, list[tuple[str, dict[str, Any]]]]]:
        default_limiter = anyio.to_thread.current_default_thread_limiter()
        original_tokens = default_limiter.total_tokens
        default_limiter.total_tokens = 2
        first_chunk_sent = anyio.Event()
        turn1_cancel_scope = anyio.CancelScope()
        waiter_results: dict[str, tuple[int, list[tuple[str, dict[str, Any]]]]] = {}

        async def _run_turn1() -> None:
            body_bytes = json.dumps(
                {"message": "First", "thread_id": thread_id, "customer_id": "cust-1"}
            ).encode("utf-8")
            request_sent = False

            scope: dict[str, Any] = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/api/v1/chat/stream",
                "raw_path": b"/api/v1/chat/stream",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body_bytes)).encode("ascii")),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("testserver", 80),
            }

            async def receive() -> dict[str, Any]:
                nonlocal request_sent
                if not request_sent:
                    request_sent = True
                    return {"type": "http.request", "body": body_bytes, "more_body": False}
                await anyio.sleep_forever()
                return {"type": "http.disconnect"}  # pragma: no cover

            async def send(message_obj: dict[str, Any]) -> None:
                if message_obj["type"] == "http.response.body" and message_obj.get("body"):
                    first_chunk_sent.set()
                    # Hold the send open until the outer cancel scope simulates client disconnect.
                    await anyio.sleep_forever()

            with turn1_cancel_scope:
                await app(scope, receive, send)

        async def _run_waiter(label: str, message: str) -> None:
            body_bytes = json.dumps(
                {"message": message, "thread_id": thread_id, "customer_id": "cust-1"}
            ).encode("utf-8")
            request_sent = False
            status_code = 0
            chunks: list[bytes] = []

            scope: dict[str, Any] = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/api/v1/chat/stream",
                "raw_path": b"/api/v1/chat/stream",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body_bytes)).encode("ascii")),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("testserver", 80),
            }

            async def receive() -> dict[str, Any]:
                nonlocal request_sent
                if not request_sent:
                    request_sent = True
                    return {"type": "http.request", "body": body_bytes, "more_body": False}
                await anyio.sleep_forever()
                return {"type": "http.disconnect"}  # pragma: no cover

            async def send(message_obj: dict[str, Any]) -> None:
                nonlocal status_code
                if message_obj["type"] == "http.response.start":
                    status_code = int(message_obj["status"])
                elif message_obj["type"] == "http.response.body":
                    chunk = bytes(message_obj.get("body", b""))
                    if chunk:
                        chunks.append(chunk)

            await app(scope, receive, send)
            waiter_results[label] = (
                status_code,
                _parse_sse_frames(b"".join(chunks).decode("utf-8")),
            )

        try:
            with anyio.fail_after(5.0):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(_run_turn1)
                    await first_chunk_sent.wait()
                    slot = chat_service_module._thread_claim_coordinator._slots[
                        (id(saver), thread_id)
                    ]
                    assert slot.busy is True
                    original_wait = slot.condition.wait
                    waiters_in_slot = 0
                    both_waiters_waiting = anyio.Event()

                    def _signaling_wait(timeout: float | None = None) -> bool:
                        nonlocal waiters_in_slot
                        waiters_in_slot += 1
                        if waiters_in_slot == 2:
                            anyio.from_thread.run_sync(both_waiters_waiting.set)
                        return original_wait(timeout=timeout)

                    with monkeypatch.context() as mp:
                        mp.setattr(slot.condition, "wait", _signaling_wait)
                        tg.start_soon(_run_waiter, "waiter1", "Waiter 1")
                        tg.start_soon(_run_waiter, "waiter2", "Waiter 2")
                        await both_waiters_waiting.wait()
                        assert default_limiter.borrowed_tokens == default_limiter.total_tokens
                        assert slot.waiters == 3
                    # Cancel Turn 1 while the default threadpool is completely saturated; shielded
                    # cleanup must still run on its dedicated limiter and unblock both waiters.
                    turn1_cancel_scope.cancel()
        finally:
            turn1_cancel_scope.cancel()
            default_limiter.total_tokens = original_tokens

        return waiter_results

    waiter_results = anyio.run(_run)
    assert turn1_closed.is_set()
    for label in ("waiter1", "waiter2"):
        status_code, frames = waiter_results[label]
        assert status_code == 200
        assert frames[-1] == ("done", {"thread_id": thread_id})


def test_chat_stream_asgi_2_3_disconnect_while_blocked_in_second_next_closes_safely() -> None:
    saver = InMemorySaver()
    second_next_entered = Event()
    allow_second_next_return = Event()
    third_chunk_requested = Event()
    first_stream_closed = Event()
    call_count = 0

    class _BlockedSecondNextGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal call_count
            _ = (input, config, kwargs)
            call_count += 1
            current_call = call_count

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 1 "), {"langgraph_node": "support_agent"}),
                    )
                    if current_call == 1:
                        second_next_entered.set()
                        assert allow_second_next_return.wait(timeout=5.0), (
                            "Second next() release gate was never opened."
                        )
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 2 "), {"langgraph_node": "support_agent"}),
                    )
                    if current_call == 1:
                        third_chunk_requested.set()
                    yield (
                        "updates",
                        {
                            "format_response": {
                                "intent": IntentType.CATALOG_QUERY.value,
                                "final_response": "Chunk 1 Chunk 2 ",
                                "ticket_code": None,
                                "sources": [],
                            }
                        },
                    )
                finally:
                    if current_call == 1:
                        first_stream_closed.set()

            return _gen()

    service = ChatService(
        graph=_BlockedSecondNextGraph(),
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service

    thread_id = "t-asgi-blocked-second-next"
    body_bytes = json.dumps(
        {"message": "First", "thread_id": thread_id, "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run() -> tuple[list[bytes], bool]:
        request_sent = False
        disconnect_trigger = anyio.Event()
        disconnect_delivered = anyio.Event()
        sent_chunks: list[bytes] = []

        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnect_trigger.wait()
            disconnect_delivered.set()
            return {"type": "http.disconnect"}

        async def send(message_obj: dict[str, Any]) -> None:
            await anyio.lowlevel.checkpoint()
            if message_obj["type"] == "http.response.body":
                chunk = bytes(message_obj.get("body", b""))
                if chunk:
                    sent_chunks.append(chunk)

        lock_held_while_blocked = False
        try:
            with anyio.fail_after(5.0):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(app, scope, receive, send)
                    entered = await anyio.to_thread.run_sync(second_next_entered.wait, 5.0)
                    assert entered, "Graph never entered second next()."

                    # Trigger ASGI 2.3 disconnect while the worker is blocked inside second next().
                    disconnect_trigger.set()
                    await disconnect_delivered.wait()
                    await anyio.sleep(0)

                    # Lock must stay held while the active synchronous next() is still running to
                    # prevent concurrent checkpoint races or generator-already-executing errors.
                    slot = chat_service_module._thread_claim_coordinator._slots.get(
                        (id(saver), thread_id)
                    )
                    lock_held_while_blocked = slot is not None and slot.busy
                    assert not first_stream_closed.is_set()

                    allow_second_next_return.set()
        finally:
            allow_second_next_return.set()
            disconnect_trigger.set()

        return sent_chunks, lock_held_while_blocked

    sent_chunks, lock_held_while_blocked = anyio.run(_run)
    assert lock_held_while_blocked is True
    assert len(sent_chunks) == 1
    assert _parse_sse_frames(sent_chunks[0].decode("utf-8")) == [("token", {"content": "Chunk 1 "})]
    assert first_stream_closed.is_set()
    assert not third_chunk_requested.is_set()
    assert (id(saver), thread_id) not in chat_service_module._thread_claim_coordinator._slots

    # Immediately verify a follow-up request on the same thread_id succeeds without waiting or 503.
    with TestClient(app) as client:
        follow_up = client.post(
            "/api/v1/chat/stream",
            json={"message": "Second", "thread_id": thread_id, "customer_id": "cust-1"},
        )
        assert follow_up.status_code == 200
        assert _parse_sse_frames(follow_up.text)[-1] == ("done", {"thread_id": thread_id})


def test_chat_stream_pre_flight_second_checkpointer_failures_release_turn_lock() -> None:
    @dataclass(frozen=True)
    class _OwnerCheckpointTuple:
        checkpoint: Mapping[str, Any]

    class _SecondLookupStorageErrorCheckpointer:
        def __init__(self) -> None:
            self.calls = 0

        def get_tuple(self, config: RunnableConfig) -> Any:
            _ = config
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("transient db error sk-secret-second")
            return None

    storage_cp = _SecondLookupStorageErrorCheckpointer()
    stub_graph = _InvokeOnlyStubGraph(
        {
            "intent": IntentType.OUT_OF_SCOPE.value,
            "final_response": "Recovered after storage error.",
            "ticket_code": None,
            "sources": [],
        }
    )
    app_storage = create_app()
    app_storage.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=stub_graph,
        checkpointer=storage_cp,
        turn_lock_timeout_seconds=0.2,
    )

    with TestClient(app_storage) as client:
        fail_resp = client.post(
            "/api/v1/chat/stream",
            json={"message": "Hi", "thread_id": "t-second-err", "customer_id": "cust-1"},
        )
        assert fail_resp.status_code == 503
        assert fail_resp.headers["content-type"].startswith("application/json")
        assert "sk-secret-second" not in fail_resp.text
        assert (
            id(storage_cp),
            "t-second-err",
        ) not in chat_service_module._thread_claim_coordinator._slots

        ok_resp = client.post(
            "/api/v1/chat/stream",
            json={"message": "Retry", "thread_id": "t-second-err", "customer_id": "cust-1"},
        )
        assert ok_resp.status_code == 200
        assert _parse_sse_frames(ok_resp.text)[-1] == ("done", {"thread_id": "t-second-err"})

    class _SecondLookupOwnerRaceCheckpointer:
        def __init__(self) -> None:
            self.calls = 0

        def get_tuple(self, config: RunnableConfig) -> Any:
            _ = config
            self.calls += 1
            if self.calls == 1:
                return None
            return _OwnerCheckpointTuple(checkpoint={"channel_values": {"customer_id": "cust-b"}})

    race_cp = _SecondLookupOwnerRaceCheckpointer()
    app_race = create_app()
    app_race.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=stub_graph,
        checkpointer=race_cp,
        turn_lock_timeout_seconds=0.2,
    )

    with TestClient(app_race) as client:
        hijack_resp = client.post(
            "/api/v1/chat/stream",
            json={"message": "Race", "thread_id": "t-owner-race", "customer_id": "cust-a"},
        )
        assert hijack_resp.status_code == 403
        assert hijack_resp.json() == {"detail": "Thread belongs to a different customer."}
        assert (
            id(race_cp),
            "t-owner-race",
        ) not in chat_service_module._thread_claim_coordinator._slots

        owner_resp = client.post(
            "/api/v1/chat/stream",
            json={"message": "Owner turn", "thread_id": "t-owner-race", "customer_id": "cust-b"},
        )
        assert owner_resp.status_code == 200
        assert _parse_sse_frames(owner_resp.text)[-1] == ("done", {"thread_id": "t-owner-race"})


def test_chat_stream_route_value_error_and_response_init_failure_release_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    service = ChatService(
        graph=_InvokeOnlyStubGraph(
            {
                "intent": IntentType.OUT_OF_SCOPE.value,
                "final_response": "Ok",
                "ticket_code": None,
                "sources": [],
            }
        ),
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )

    # Bypass Pydantic via model_construct to verify the route handler's ValueError -> 422 mapping.
    invalid_request = ChatRequest.model_construct(
        message="   ",
        thread_id="t-route-422",
        customer_id="cust-1",
    )
    with pytest.raises(HTTPException) as exc_info:
        chat_api.chat_stream(invalid_request, service=service)
    assert exc_info.value.status_code == 422

    # Failure while instantiating _ClosableStreamingResponse must close events and release lock.
    def _boom_response(*args: Any, **kwargs: Any) -> Any:
        _ = (args, kwargs)
        raise RuntimeError("response init failed")

    monkeypatch.setattr(chat_api, "_ClosableStreamingResponse", _boom_response)
    with pytest.raises(RuntimeError, match="response init failed"):
        chat_api.chat_stream(
            ChatRequest(message="Hi", thread_id="t-resp-init-fail", customer_id="cust-1"),
            service=service,
        )
    assert (
        id(saver),
        "t-resp-init-fail",
    ) not in chat_service_module._thread_claim_coordinator._slots

    # Verify turn lock was released by immediately running a normal stream_chat turn.
    follow_up = list(
        service.stream_chat(
            ChatRequest(message="Hi again", thread_id="t-resp-init-fail", customer_id="cust-1")
        )
    )
    assert follow_up[-1] == ChatStreamEvent(
        event=StreamEventType.DONE,
        data=ChatStreamDonePayload(thread_id="t-resp-init-fail"),
    )


def test_chat_stream_managed_iterator_close_is_idempotent_and_stops_iteration() -> None:
    saver = InMemorySaver()
    service = ChatService(
        graph=_InvokeOnlyStubGraph(
            {
                "intent": IntentType.OUT_OF_SCOPE.value,
                "final_response": "Answer",
                "ticket_code": None,
                "sources": [],
            }
        ),
        checkpointer=saver,
    )
    events = service.stream_chat(
        ChatRequest(message="Hi", thread_id="t-idempotent-close", customer_id="cust-1")
    )
    close_fn = getattr(events, "close", None)
    assert callable(close_fn)
    close_fn()
    close_fn()
    assert (
        id(saver),
        "t-idempotent-close",
    ) not in chat_service_module._thread_claim_coordinator._slots
    with pytest.raises(StopIteration):
        next(events)


@pytest.mark.parametrize("bad_limit", [0, -1, True, False])
def test_stream_admission_gate_rejects_invalid_limits(bad_limit: Any) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        chat_api._StreamAdmissionGate(max_concurrent_streams=bad_limit)


def test_stream_admission_gate_tracks_and_clamps_active_streams() -> None:
    gate = chat_api._StreamAdmissionGate(max_concurrent_streams=1)
    assert gate.max_concurrent_streams == 1
    assert gate.active_streams == 0
    assert gate.try_acquire() is True
    assert gate.active_streams == 1
    assert gate.try_acquire() is False
    assert gate.active_streams == 1
    gate.release()
    assert gate.active_streams == 0
    gate.release()
    assert gate.active_streams == 0


@pytest.mark.parametrize(
    ("read_timeout", "disconnect_grace", "expected_match"),
    [
        (0, 1.0, "read_timeout_seconds"),
        (-1.0, 1.0, "read_timeout_seconds"),
        (float("nan"), 1.0, "read_timeout_seconds"),
        (float("inf"), 1.0, "read_timeout_seconds"),
        (float("-inf"), 1.0, "read_timeout_seconds"),
        (True, 1.0, "read_timeout_seconds"),
        (1.0, -0.01, "disconnect_grace_seconds"),
        (1.0, float("nan"), "disconnect_grace_seconds"),
        (1.0, float("inf"), "disconnect_grace_seconds"),
        (1.0, float("-inf"), "disconnect_grace_seconds"),
        (1.0, True, "disconnect_grace_seconds"),
    ],
)
def test_closable_streaming_response_validates_timeout_and_grace_bounds(
    read_timeout: Any,
    disconnect_grace: Any,
    expected_match: str,
) -> None:
    with pytest.raises(ValueError, match=expected_match):
        chat_api._ClosableStreamingResponse(
            iter(()),
            on_close=lambda: None,
            read_timeout_seconds=read_timeout,
            disconnect_grace_seconds=disconnect_grace,
        )

    # Zero disconnect grace period is valid.
    valid_response = chat_api._ClosableStreamingResponse(
        iter(()),
        on_close=lambda: None,
        read_timeout_seconds=0.5,
        disconnect_grace_seconds=0.0,
    )
    assert valid_response._disconnect_grace_seconds == 0.0


def test_chat_stream_admission_cap_enforces_503_and_releases_slots_across_outcomes(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="app.api.v1.chat")
    gate = chat_api._StreamAdmissionGate(max_concurrent_streams=2)
    monkeypatch.setattr(chat_api, "_stream_admission_gate", gate)

    saver = InMemorySaver()
    release_gates: dict[str, Event] = {
        "t-cap-1": Event(),
        "t-cap-2": Event(),
    }
    started_threads: list[str] = []

    class _AdmissionCapGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            _ = (input, kwargs)
            configurable = (config or {}).get("configurable", {})
            tid = str(configurable["thread_id"])
            started_threads.append(tid)

            def _gen() -> Iterator[tuple[str, Any]]:
                yield (
                    "messages",
                    (AIMessageChunk(content=f"{tid} start "), {"langgraph_node": "support_agent"}),
                )
                thread_gate = release_gates.get(tid)
                if thread_gate is not None:
                    assert thread_gate.wait(timeout=5.0), f"Release gate never opened for {tid}"
                yield (
                    "messages",
                    (AIMessageChunk(content="end."), {"langgraph_node": "support_agent"}),
                )
                yield (
                    "updates",
                    {
                        "format_response": {
                            "intent": IntentType.CATALOG_QUERY.value,
                            "final_response": f"{tid} start end.",
                            "ticket_code": None,
                            "sources": [],
                        }
                    },
                )

            return _gen()

    service = ChatService(graph=_AdmissionCapGraph(), checkpointer=saver)
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service

    async def _run() -> dict[str, tuple[int, dict[str, str], bytes]]:
        first_chunks: dict[str, anyio.Event] = {
            "t-cap-1": anyio.Event(),
            "t-cap-2": anyio.Event(),
        }
        stream_done: dict[str, anyio.Event] = {
            "t-cap-1": anyio.Event(),
            "t-cap-2": anyio.Event(),
        }
        responses: dict[str, tuple[int, dict[str, str], bytes]] = {}

        async def _call_stream(tid: str) -> None:
            body_bytes = json.dumps(
                {"message": f"Hello {tid}", "thread_id": tid, "customer_id": "cust-1"}
            ).encode("utf-8")
            request_sent = False
            status_code = 0
            headers: dict[str, str] = {}
            chunks: list[bytes] = []

            scope: dict[str, Any] = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/api/v1/chat/stream",
                "raw_path": b"/api/v1/chat/stream",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body_bytes)).encode("ascii")),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("testserver", 80),
            }

            async def receive() -> dict[str, Any]:
                nonlocal request_sent
                if not request_sent:
                    request_sent = True
                    return {"type": "http.request", "body": body_bytes, "more_body": False}
                await anyio.sleep_forever()
                return {"type": "http.disconnect"}  # pragma: no cover

            async def send(message_obj: dict[str, Any]) -> None:
                nonlocal status_code
                if message_obj["type"] == "http.response.start":
                    status_code = int(message_obj["status"])
                    headers.update(
                        {
                            k.decode("latin-1").lower(): v.decode("latin-1")
                            for k, v in message_obj.get("headers", [])
                        }
                    )
                elif message_obj["type"] == "http.response.body":
                    chunk = bytes(message_obj.get("body", b""))
                    if chunk:
                        chunks.append(chunk)
                        if tid in first_chunks and not first_chunks[tid].is_set():
                            first_chunks[tid].set()

            await app(scope, receive, send)
            responses[tid] = (status_code, headers, b"".join(chunks))
            if tid in stream_done:
                stream_done[tid].set()

        try:
            with anyio.fail_after(5.0):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(_call_stream, "t-cap-1")
                    tg.start_soon(_call_stream, "t-cap-2")
                    await first_chunks["t-cap-1"].wait()
                    await first_chunks["t-cap-2"].wait()

                    assert gate.active_streams == 2
                    assert chat_api._get_stream_worker_limiter().total_tokens == 2

                    # 3rd concurrent stream on a distinct thread must fail pre-stream with 503 JSON.
                    await _call_stream("t-cap-3")
                    assert gate.active_streams == 2

                    # Release stream 1 -> slot frees -> 4th stream succeeds.
                    release_gates["t-cap-1"].set()
                    await stream_done["t-cap-1"].wait()
                    assert gate.active_streams == 1

                    await _call_stream("t-cap-4")
                    assert gate.active_streams == 1

                    release_gates["t-cap-2"].set()
                    await stream_done["t-cap-2"].wait()
        finally:
            for ev in release_gates.values():
                ev.set()

        return responses

    responses = anyio.run(_run)
    assert gate.active_streams == 0

    status_3, headers_3, body_3 = responses["t-cap-3"]
    assert status_3 == 503
    assert headers_3["content-type"].startswith("application/json")
    assert json.loads(body_3.decode("utf-8")) == {
        "detail": "Chat assistant service is temporarily unavailable."
    }
    assert "t-cap-3" not in started_threads
    assert "concurrent stream limit reached" in caplog.text

    for ok_tid in ("t-cap-1", "t-cap-2", "t-cap-4"):
        status_ok, _, body_ok = responses[ok_tid]
        assert status_ok == 200
        assert _parse_sse_frames(body_ok.decode("utf-8"))[-1] == ("done", {"thread_id": ok_tid})

    # Verify pre-stream error paths (422, 403, 503, and response-init failure) release slots.
    invalid_req = ChatRequest.model_construct(
        message="   ", thread_id="t-cap-422", customer_id="cust-1"
    )
    with pytest.raises(HTTPException) as exc_422:
        chat_api.chat_stream(invalid_req, service=service)
    assert exc_422.value.status_code == 422
    assert gate.active_streams == 0

    with TestClient(app) as client:
        # Establish ownership for t-cap-403 under cust-owner, then attempt hijack.
        owner_resp = client.post(
            "/api/v1/chat/stream",
            json={"message": "Owner", "thread_id": "t-cap-403", "customer_id": "cust-owner"},
        )
        assert owner_resp.status_code == 200
        assert gate.active_streams == 0

        # Manually seed owner in checkpointer via coordinator to trigger 403 pre-stream.
        chat_service_module._thread_claim_coordinator.set_verified_owner(
            (id(saver), "t-cap-403"), "cust-owner"
        )
        hijack_resp = client.post(
            "/api/v1/chat/stream",
            json={"message": "Hijack", "thread_id": "t-cap-403", "customer_id": "cust-intruder"},
        )
        assert hijack_resp.status_code == 403
        assert gate.active_streams == 0

    failing_service = ChatService(
        graph_factory=lambda: (_ for _ in ()).throw(RuntimeError("factory boom")),
    )
    with pytest.raises(HTTPException) as exc_503:
        chat_api.chat_stream(
            ChatRequest(message="Hi", thread_id="t-cap-503", customer_id="cust-1"),
            service=failing_service,
        )
    assert exc_503.value.status_code == 503
    assert gate.active_streams == 0

    with monkeypatch.context() as mp:
        mp.setattr(
            chat_api,
            "_ClosableStreamingResponse",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("init boom")),
        )
        with pytest.raises(RuntimeError, match="init boom"):
            chat_api.chat_stream(
                ChatRequest(message="Hi", thread_id="t-cap-init", customer_id="cust-1"),
                service=service,
            )
    assert gate.active_streams == 0


def test_chat_stream_chunk_read_timeout_emits_sanitized_error_and_defers_lock_release(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="app.api.v1.chat")
    saver = InMemorySaver()
    second_next_entered = Event()
    allow_second_next_return = Event()
    third_chunk_requested = Event()
    first_stream_closed = Event()
    cleanup_finished = Event()
    call_count = 0

    class _StalledSecondChunkGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal call_count
            _ = (input, config, kwargs)
            call_count += 1
            current_call = call_count

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    if current_call == 1:
                        yield (
                            "messages",
                            (
                                AIMessageChunk(content="Partial "),
                                {"langgraph_node": "support_agent"},
                            ),
                        )
                        second_next_entered.set()
                        assert allow_second_next_return.wait(timeout=5.0), (
                            "Stalled worker release gate never opened."
                        )
                        yield (
                            "messages",
                            (
                                AIMessageChunk(content="Late chunk should never be sent"),
                                {"langgraph_node": "support_agent"},
                            ),
                        )
                        third_chunk_requested.set()
                    else:
                        yield (
                            "messages",
                            (
                                AIMessageChunk(content="Recovered turn."),
                                {"langgraph_node": "support_agent"},
                            ),
                        )
                    yield (
                        "updates",
                        {
                            "format_response": {
                                "intent": IntentType.CATALOG_QUERY.value,
                                "final_response": "Recovered turn.",
                                "ticket_code": None,
                                "sources": [],
                            }
                        },
                    )
                finally:
                    if current_call == 1:
                        first_stream_closed.set()

            return _gen()

    original_response_cls = chat_api._ClosableStreamingResponse

    def _fast_timeout_response(*args: Any, **kwargs: Any) -> Any:
        original_on_close = kwargs["on_close"]

        def _tracked_on_close() -> None:
            try:
                original_on_close()
            finally:
                cleanup_finished.set()

        kwargs["on_close"] = _tracked_on_close
        kwargs.setdefault("read_timeout_seconds", 0.15)
        kwargs.setdefault("disconnect_grace_seconds", 0.05)
        return original_response_cls(*args, **kwargs)

    monkeypatch.setattr(chat_api, "_ClosableStreamingResponse", _fast_timeout_response)

    service = ChatService(
        graph=_StalledSecondChunkGraph(),
        checkpointer=saver,
        turn_lock_timeout_seconds=0.05,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service

    thread_id = "t-chunk-read-timeout"
    body_bytes = json.dumps(
        {"message": "First", "thread_id": thread_id, "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run_first() -> tuple[int, bytes]:
        request_sent = False
        status_code = 0
        chunks: list[bytes] = []
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await anyio.sleep_forever()
            return {"type": "http.disconnect"}  # pragma: no cover

        async def send(message_obj: dict[str, Any]) -> None:
            nonlocal status_code
            if message_obj["type"] == "http.response.start":
                status_code = int(message_obj["status"])
            elif message_obj["type"] == "http.response.body":
                chunk = bytes(message_obj.get("body", b""))
                if chunk:
                    chunks.append(chunk)

        with anyio.fail_after(3.0):
            await app(scope, receive, send)
        return status_code, b"".join(chunks)

    try:
        status_code, raw_body = anyio.run(_run_first)
        assert status_code == 200
        frames = _parse_sse_frames(raw_body.decode("utf-8"))
        assert frames == [
            ("token", {"content": "Partial "}),
            ("error", {"detail": "Chat assistant service is temporarily unavailable."}),
        ]
        assert "Chat stream chunk read timed out" in caplog.text

        # While the stalled worker thread is still blocked in next(), neither the turn lock nor the
        # admission slot may be released so concurrent writes on the same thread are impossible.
        assert second_next_entered.is_set()
        assert not first_stream_closed.is_set()
        slot = chat_service_module._thread_claim_coordinator._slots.get((id(saver), thread_id))
        assert slot is not None and slot.busy is True
        assert chat_api._stream_admission_gate.active_streams == 1

        # Concurrent follow-up on the same thread must fail with 503 while worker is still running.
        with TestClient(app) as client:
            blocked_follow_up = client.post(
                "/api/v1/chat/stream",
                json={"message": "Too early", "thread_id": thread_id, "customer_id": "cust-1"},
            )
            assert blocked_follow_up.status_code == 503
            assert blocked_follow_up.headers["content-type"].startswith("application/json")
            # Failed pre-stream attempt must not leak an extra admission slot.
            assert chat_api._stream_admission_gate.active_streams == 1
    finally:
        allow_second_next_return.set()

    # Once the stalled worker unblocks, its finally block closes the iterator and frees locks.
    assert cleanup_finished.wait(timeout=5.0), "Deferred cleanup did not complete after unblock."
    assert first_stream_closed.is_set()
    assert not third_chunk_requested.is_set()
    assert (id(saver), thread_id) not in chat_service_module._thread_claim_coordinator._slots
    assert chat_api._stream_admission_gate.active_streams == 0

    with TestClient(app) as client:
        ok_follow_up = client.post(
            "/api/v1/chat/stream",
            json={"message": "Recovered", "thread_id": thread_id, "customer_id": "cust-1"},
        )
        assert ok_follow_up.status_code == 200
        assert _parse_sse_frames(ok_follow_up.text) == [
            ("token", {"content": "Recovered turn."}),
            (
                "meta",
                {
                    "thread_id": thread_id,
                    "intent": "catalog_query",
                    "ticket_code": None,
                    "sources": [],
                },
            ),
            ("done", {"thread_id": thread_id}),
        ]
    assert chat_api._stream_admission_gate.active_streams == 0


def test_chat_stream_first_chunk_read_timeout_emits_only_sanitized_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    first_next_entered = Event()
    allow_first_next_return = Event()
    stream_closed = Event()
    cleanup_finished = Event()

    class _StalledFirstChunkGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            _ = (input, config, kwargs)

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    first_next_entered.set()
                    assert allow_first_next_return.wait(timeout=5.0)
                    yield (
                        "messages",
                        (AIMessageChunk(content="Too late"), {"langgraph_node": "support_agent"}),
                    )
                finally:
                    stream_closed.set()

            return _gen()

    original_response_cls = chat_api._ClosableStreamingResponse

    def _fast_timeout_response(*args: Any, **kwargs: Any) -> Any:
        original_on_close = kwargs["on_close"]

        def _tracked_on_close() -> None:
            try:
                original_on_close()
            finally:
                cleanup_finished.set()

        kwargs["on_close"] = _tracked_on_close
        kwargs.setdefault("read_timeout_seconds", 0.15)
        kwargs.setdefault("disconnect_grace_seconds", 0.05)
        return original_response_cls(*args, **kwargs)

    monkeypatch.setattr(chat_api, "_ClosableStreamingResponse", _fast_timeout_response)

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=_StalledFirstChunkGraph(),
        checkpointer=saver,
    )
    thread_id = "t-first-chunk-timeout"
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/chat/stream",
                json={"message": "Hello", "thread_id": thread_id, "customer_id": "cust-1"},
            )
            assert resp.status_code == 200
            assert _parse_sse_frames(resp.text) == [
                ("error", {"detail": "Chat assistant service is temporarily unavailable."})
            ]
            assert first_next_entered.is_set()
            assert not stream_closed.is_set()
            assert chat_api._stream_admission_gate.active_streams == 1
    finally:
        allow_first_next_return.set()

    assert cleanup_finished.wait(timeout=5.0)
    assert stream_closed.is_set()
    assert (id(saver), thread_id) not in chat_service_module._thread_claim_coordinator._slots
    assert chat_api._stream_admission_gate.active_streams == 0


def test_chat_stream_disconnect_grace_period_bounds_response_and_defers_cleanup_until_worker_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    second_next_entered = Event()
    allow_second_next_return = Event()
    third_chunk_requested = Event()
    first_stream_closed = Event()
    cleanup_finished = Event()
    call_count = 0

    class _BlockedOnDisconnectGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal call_count
            _ = (input, config, kwargs)
            call_count += 1
            current_call = call_count

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 1 "), {"langgraph_node": "support_agent"}),
                    )
                    if current_call == 1:
                        second_next_entered.set()
                        assert allow_second_next_return.wait(timeout=5.0)
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 2"), {"langgraph_node": "support_agent"}),
                    )
                    if current_call == 1:
                        third_chunk_requested.set()
                    yield (
                        "updates",
                        {
                            "format_response": {
                                "intent": IntentType.CATALOG_QUERY.value,
                                "final_response": "Chunk 1 Chunk 2",
                                "ticket_code": None,
                                "sources": [],
                            }
                        },
                    )
                finally:
                    if current_call == 1:
                        first_stream_closed.set()

            return _gen()

    original_response_cls = chat_api._ClosableStreamingResponse

    def _short_grace_response(*args: Any, **kwargs: Any) -> Any:
        original_on_close = kwargs["on_close"]

        def _tracked_on_close() -> None:
            try:
                original_on_close()
            finally:
                cleanup_finished.set()

        kwargs["on_close"] = _tracked_on_close
        kwargs.setdefault("read_timeout_seconds", 5.0)
        kwargs.setdefault("disconnect_grace_seconds", 0.08)
        return original_response_cls(*args, **kwargs)

    monkeypatch.setattr(chat_api, "_ClosableStreamingResponse", _short_grace_response)

    service = ChatService(
        graph=_BlockedOnDisconnectGraph(),
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service

    thread_id = "t-disconnect-grace-expired"
    body_bytes = json.dumps(
        {"message": "First", "thread_id": thread_id, "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run() -> tuple[list[bytes], float]:
        request_sent = False
        disconnect_trigger = anyio.Event()
        disconnect_delivered = anyio.Event()
        sent_chunks: list[bytes] = []
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnect_trigger.wait()
            disconnect_delivered.set()
            return {"type": "http.disconnect"}

        async def send(message_obj: dict[str, Any]) -> None:
            await anyio.lowlevel.checkpoint()
            if message_obj["type"] == "http.response.body":
                chunk = bytes(message_obj.get("body", b""))
                if chunk:
                    sent_chunks.append(chunk)

        disconnect_started = 0.0
        with anyio.fail_after(3.0):
            async with anyio.create_task_group() as tg:
                tg.start_soon(app, scope, receive, send)
                entered = await anyio.to_thread.run_sync(second_next_entered.wait, 5.0)
                assert entered, "Graph never entered second next()."
                disconnect_started = time.monotonic()
                disconnect_trigger.set()
                await disconnect_delivered.wait()
        elapsed = time.monotonic() - disconnect_started
        return sent_chunks, elapsed

    try:
        sent_chunks, elapsed = anyio.run(_run)
        # Response must exit promptly after the 0.08s grace period without waiting for the 5s read.
        assert elapsed < 1.5
        assert len(sent_chunks) == 1
        assert _parse_sse_frames(sent_chunks[0].decode("utf-8")) == [
            ("token", {"content": "Chunk 1 "})
        ]

        # Worker is still blocked -> turn lock and admission slot must remain held.
        assert not first_stream_closed.is_set()
        slot = chat_service_module._thread_claim_coordinator._slots.get((id(saver), thread_id))
        assert slot is not None and slot.busy is True
        assert chat_api._stream_admission_gate.active_streams == 1
    finally:
        allow_second_next_return.set()

    assert cleanup_finished.wait(timeout=5.0)
    assert first_stream_closed.is_set()
    assert not third_chunk_requested.is_set()
    assert (id(saver), thread_id) not in chat_service_module._thread_claim_coordinator._slots
    assert chat_api._stream_admission_gate.active_streams == 0

    with TestClient(app) as client:
        follow_up = client.post(
            "/api/v1/chat/stream",
            json={"message": "Second", "thread_id": thread_id, "customer_id": "cust-1"},
        )
        assert follow_up.status_code == 200
        assert _parse_sse_frames(follow_up.text)[-1] == ("done", {"thread_id": thread_id})
    assert chat_api._stream_admission_gate.active_streams == 0


def test_chat_stream_disconnect_wakes_immediately_when_worker_exits_within_grace_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    second_next_entered = Event()
    allow_second_next_return = Event()
    third_chunk_requested = Event()
    first_stream_closed = Event()

    class _GraceWakeGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            _ = (input, config, kwargs)

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 1 "), {"langgraph_node": "support_agent"}),
                    )
                    second_next_entered.set()
                    assert allow_second_next_return.wait(timeout=5.0)
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 2"), {"langgraph_node": "support_agent"}),
                    )
                    third_chunk_requested.set()
                finally:
                    first_stream_closed.set()

            return _gen()

    grace_wait_entered = Event()
    original_response_cls = chat_api._ClosableStreamingResponse

    def _long_grace_response(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("read_timeout_seconds", 5.0)
        kwargs.setdefault("disconnect_grace_seconds", 3.0)
        response = original_response_cls(*args, **kwargs)
        original_begin_close = response._controller.begin_close

        def _tracking_begin_close() -> bool:
            claimed = original_begin_close()
            assert claimed is False
            grace_wait_entered.set()
            return claimed

        monkeypatch.setattr(response._controller, "begin_close", _tracking_begin_close)
        return response

    monkeypatch.setattr(chat_api, "_ClosableStreamingResponse", _long_grace_response)

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=_GraceWakeGraph(),
        checkpointer=saver,
    )

    thread_id = "t-disconnect-grace-wake"
    body_bytes = json.dumps(
        {"message": "First", "thread_id": thread_id, "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run() -> float:
        request_sent = False
        disconnect_trigger = anyio.Event()
        disconnect_delivered = anyio.Event()
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnect_trigger.wait()
            disconnect_delivered.set()
            return {"type": "http.disconnect"}

        async def send(message_obj: dict[str, Any]) -> None:
            _ = message_obj
            await anyio.lowlevel.checkpoint()

        unblock_started = 0.0
        try:
            with anyio.fail_after(4.0):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(app, scope, receive, send)
                    entered = await anyio.to_thread.run_sync(second_next_entered.wait, 5.0)
                    assert entered
                    disconnect_trigger.set()
                    await disconnect_delivered.wait()
                    entered_grace = await anyio.to_thread.run_sync(grace_wait_entered.wait, 5.0)
                    assert entered_grace, "Disconnect cleanup never entered grace wait."
                    unblock_started = time.monotonic()
                    allow_second_next_return.set()
        finally:
            allow_second_next_return.set()
            disconnect_trigger.set()

        return time.monotonic() - unblock_started

    elapsed_after_unblock = anyio.run(_run)
    # Worker signaling closed_event must wake the grace wait immediately (not wait the 3.0s grace).
    assert elapsed_after_unblock < 1.5
    assert first_stream_closed.is_set()
    assert not third_chunk_requested.is_set()
    assert (id(saver), thread_id) not in chat_service_module._thread_claim_coordinator._slots
    assert chat_api._stream_admission_gate.active_streams == 0


def test_stream_worker_controller_deferred_cleanup_exception_still_signals_closed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="app.api.v1.chat")
    worker_entered = Event()
    allow_worker_exit = Event()

    def _blocking_iter() -> Iterator[str]:
        worker_entered.set()
        assert allow_worker_exit.wait(timeout=5.0)
        yield "event: token\ndata: {}\n\n"

    def _failing_on_close() -> None:
        raise RuntimeError("cleanup boom sk-secret-cleanup")

    controller = chat_api._StreamWorkerController(_blocking_iter(), on_close=_failing_on_close)

    async def _run() -> None:
        closed_event = anyio.Event()
        controller.attach_closed_event(closed_event)
        cancel_scope = anyio.CancelScope()

        async def _advance_task() -> None:
            with cancel_scope:
                await anyio.to_thread.run_sync(
                    controller.advance,
                    abandon_on_cancel=True,
                    limiter=chat_api._get_stream_worker_limiter(),
                )

        try:
            with anyio.fail_after(3.0):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(_advance_task)
                    assert await anyio.to_thread.run_sync(worker_entered.wait, 5.0)
                    cancel_scope.cancel()
                assert cancel_scope.cancelled_caught is True
                assert controller.begin_close() is False
                allow_worker_exit.set()
                await closed_event.wait()
        finally:
            allow_worker_exit.set()

    anyio.run(_run)
    assert "Deferred stream cleanup failed (RuntimeError)" in caplog.text
    assert "sk-secret-cleanup" not in caplog.text


def test_chat_stream_early_close_when_underlying_stream_close_raises_releases_lock(
    caplog: pytest.LogCaptureFixture,
) -> None:
    saver = InMemorySaver()
    close_attempts = 0
    call_count = 0

    class _CloseRaisingIterator:
        def __init__(self, *, fail_on_close: bool) -> None:
            self._fail_on_close = fail_on_close
            self._items = iter(
                [
                    (
                        "messages",
                        (AIMessageChunk(content="First "), {"langgraph_node": "support_agent"}),
                    ),
                    (
                        "messages",
                        (AIMessageChunk(content="second."), {"langgraph_node": "support_agent"}),
                    ),
                    (
                        "updates",
                        {
                            "format_response": {
                                "intent": IntentType.CATALOG_QUERY.value,
                                "final_response": "First second.",
                                "ticket_code": None,
                                "sources": [],
                            }
                        },
                    ),
                ]
            )

        def __iter__(self) -> Iterator[tuple[str, Any]]:
            return self

        def __next__(self) -> tuple[str, Any]:
            return next(self._items)

        def close(self) -> None:
            nonlocal close_attempts
            close_attempts += 1
            if self._fail_on_close:
                raise RuntimeError("close boom sk-secret-close https://internal.close.local")

    class _CloseRaisingGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal call_count
            _ = (input, config, kwargs)
            call_count += 1
            return _CloseRaisingIterator(fail_on_close=(call_count in {1, 3}))

    service = ChatService(
        graph=_CloseRaisingGraph(),
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )

    # 1. Direct service early close (GeneratorExit) must swallow close_stream() errors cleanly
    #    without raising "RuntimeError: generator ignored GeneratorExit", and release the lock.
    with caplog.at_level(logging.WARNING, logger="app.services.chat"):
        stream = service.stream_chat(
            ChatRequest(message="Turn 1", thread_id="t-close-raises", customer_id="cust-1")
        )
        first_event = next(stream)
        assert first_event == ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="First "),
        )
        close_fn = getattr(stream, "close", None)
        assert callable(close_fn)
        close_fn()

    assert close_attempts == 1
    assert "Chat graph stream cleanup failed (RuntimeError)" in caplog.text
    assert "sk-secret-close" not in caplog.text
    assert "internal.close.local" not in caplog.text
    assert (id(saver), "t-close-raises") not in chat_service_module._thread_claim_coordinator._slots

    # Follow-up turn on the same thread succeeds immediately.
    follow_up = list(
        service.stream_chat(
            ChatRequest(message="Turn 2", thread_id="t-close-raises", customer_id="cust-1")
        )
    )
    assert follow_up[-1] == ChatStreamEvent(
        event=StreamEventType.DONE,
        data=ChatStreamDonePayload(thread_id="t-close-raises"),
    )

    # 2. ASGI 2.3 disconnect over HTTP must also exit cleanly and free turn lock + admission slot.
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service
    body_bytes = json.dumps(
        {"message": "Turn 3", "thread_id": "t-close-raises", "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run_asgi_disconnect() -> list[bytes]:
        request_sent = False
        disconnect_trigger = anyio.Event()
        sent_chunks: list[bytes] = []
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnect_trigger.wait()
            return {"type": "http.disconnect"}

        async def send(message_obj: dict[str, Any]) -> None:
            if message_obj["type"] == "http.response.body":
                chunk = bytes(message_obj.get("body", b""))
                if chunk:
                    sent_chunks.append(chunk)
                    disconnect_trigger.set()
                    await anyio.sleep(0)

        await app(scope, receive, send)
        return sent_chunks

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="app.services.chat"):
        sent_chunks = anyio.run(_run_asgi_disconnect)

    assert len(sent_chunks) >= 1
    assert _parse_sse_frames(sent_chunks[0].decode("utf-8")) == [("token", {"content": "First "})]
    assert "Chat graph stream cleanup failed (RuntimeError)" in caplog.text
    assert "sk-secret-close" not in caplog.text
    assert "internal.close.local" not in caplog.text
    assert (id(saver), "t-close-raises") not in chat_service_module._thread_claim_coordinator._slots
    assert chat_api._stream_admission_gate.active_streams == 0

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat/stream",
            json={"message": "Turn 4", "thread_id": "t-close-raises", "customer_id": "cust-1"},
        )
        assert resp.status_code == 200
        assert _parse_sse_frames(resp.text)[-1] == ("done", {"thread_id": "t-close-raises"})


def test_chat_stream_close_error_on_normal_eof_and_mid_stream_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    saver = InMemorySaver()

    class _EofCloseFailIterator:
        def __init__(self, *, fail_mid_stream: bool) -> None:
            self._fail_mid_stream = fail_mid_stream
            self._step = 0

        def __iter__(self) -> Iterator[tuple[str, Any]]:
            return self

        def __next__(self) -> tuple[str, Any]:
            self._step += 1
            if self._step == 1:
                return (
                    "messages",
                    (AIMessageChunk(content="Partial "), {"langgraph_node": "support_agent"}),
                )
            if self._fail_mid_stream:
                raise ValueError("iter boom sk-secret-iter")
            if self._step == 2:
                return (
                    "updates",
                    {
                        "format_response": {
                            "intent": IntentType.CATALOG_QUERY.value,
                            "final_response": "Partial",
                            "ticket_code": None,
                            "sources": [],
                        }
                    },
                )
            raise StopIteration

        def close(self) -> None:
            raise RuntimeError("eof close boom sk-secret-eof")

    class _ConfigurableCloseFailGraph:
        def __init__(self, *, fail_mid_stream: bool) -> None:
            self._fail_mid_stream = fail_mid_stream

        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            _ = (input, config, kwargs)
            return _EofCloseFailIterator(fail_mid_stream=self._fail_mid_stream)

    # 1. Normal EOF where stream_iter.close() raises still emits meta + done and frees the lock.
    eof_service = ChatService(
        graph=_ConfigurableCloseFailGraph(fail_mid_stream=False),
        checkpointer=saver,
    )
    with caplog.at_level(logging.WARNING, logger="app.services.chat"):
        eof_events = list(
            eof_service.stream_chat(
                ChatRequest(message="Hi", thread_id="t-eof-close-fail", customer_id="cust-1")
            )
        )

    assert eof_events[-2:] == [
        ChatStreamEvent(
            event=StreamEventType.META,
            data=ChatStreamMetaPayload(
                thread_id="t-eof-close-fail",
                intent=IntentType.CATALOG_QUERY,
                ticket_code=None,
                sources=[],
            ),
        ),
        ChatStreamEvent(
            event=StreamEventType.DONE,
            data=ChatStreamDonePayload(thread_id="t-eof-close-fail"),
        ),
    ]
    assert "Chat graph stream cleanup failed (RuntimeError)" in caplog.text
    assert "sk-secret-eof" not in caplog.text
    assert (
        id(saver),
        "t-eof-close-fail",
    ) not in chat_service_module._thread_claim_coordinator._slots

    # 2. Mid-stream iteration error + close error emits one sanitized error and logs both cleanly.
    caplog.clear()
    mid_service = ChatService(
        graph=_ConfigurableCloseFailGraph(fail_mid_stream=True),
        checkpointer=saver,
    )
    with caplog.at_level(logging.WARNING, logger="app.services.chat"):
        mid_events = list(
            mid_service.stream_chat(
                ChatRequest(message="Hi", thread_id="t-mid-close-fail", customer_id="cust-1")
            )
        )

    assert mid_events == [
        ChatStreamEvent(
            event=StreamEventType.TOKEN,
            data=ChatStreamTokenPayload(content="Partial "),
        ),
        ChatStreamEvent(
            event=StreamEventType.ERROR,
            data=ChatStreamErrorPayload(
                detail="Chat assistant service is temporarily unavailable."
            ),
        ),
    ]
    assert "Chat graph stream cleanup failed (RuntimeError)" in caplog.text
    assert "Chat stream execution failed (ValueError)" in caplog.text
    assert "sk-secret-iter" not in caplog.text
    assert "sk-secret-eof" not in caplog.text
    assert (
        id(saver),
        "t-mid-close-fail",
    ) not in chat_service_module._thread_claim_coordinator._slots


def test_chat_stream_idle_disconnect_blocking_cleanup_respects_grace_and_defers_lock_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    cleanup_started = Event()
    allow_cleanup_finish = Event()
    cleanup_completed = Event()
    cleanup_thread_info: list[tuple[int, bool]] = []
    begin_close_results: list[bool] = []
    call_count = 0

    class _IdleBlockingCloseGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal call_count
            _ = (input, config, kwargs)
            call_count += 1
            current_call = call_count

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 1 "), {"langgraph_node": "support_agent"}),
                    )
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 2"), {"langgraph_node": "support_agent"}),
                    )
                    yield (
                        "updates",
                        {
                            "format_response": {
                                "intent": IntentType.CATALOG_QUERY.value,
                                "final_response": "Chunk 1 Chunk 2",
                                "ticket_code": None,
                                "sources": [],
                            }
                        },
                    )
                finally:
                    if current_call == 1:
                        current_thread = threading.current_thread()
                        cleanup_thread_info.append((threading.get_ident(), current_thread.daemon))
                        cleanup_started.set()
                        assert allow_cleanup_finish.wait(timeout=5.0), (
                            "Idle cleanup gate was never opened."
                        )

            return _gen()

    original_response_cls = chat_api._ClosableStreamingResponse

    def _short_grace_response(*args: Any, **kwargs: Any) -> Any:
        original_on_close = kwargs["on_close"]

        def _tracked_on_close() -> None:
            try:
                original_on_close()
            finally:
                cleanup_completed.set()

        kwargs["on_close"] = _tracked_on_close
        kwargs.setdefault("read_timeout_seconds", 5.0)
        kwargs.setdefault("disconnect_grace_seconds", 0.08)
        response = original_response_cls(*args, **kwargs)
        original_begin_close = response._controller.begin_close

        def _recording_begin_close() -> bool:
            claimed = original_begin_close()
            begin_close_results.append(claimed)
            return claimed

        monkeypatch.setattr(response._controller, "begin_close", _recording_begin_close)
        return response

    monkeypatch.setattr(chat_api, "_ClosableStreamingResponse", _short_grace_response)

    service = ChatService(
        graph=_IdleBlockingCloseGraph(),
        checkpointer=saver,
        turn_lock_timeout_seconds=0.05,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service

    thread_id = "t-idle-blocking-cleanup"
    body_bytes = json.dumps(
        {"message": "First", "thread_id": thread_id, "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run() -> tuple[int, float]:
        event_loop_tid = threading.get_ident()
        request_sent = False
        first_chunk_sent = anyio.Event()
        request_cancel_scope = anyio.CancelScope()
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await anyio.sleep_forever()
            return {"type": "http.disconnect"}  # pragma: no cover

        async def send(message_obj: dict[str, Any]) -> None:
            if message_obj["type"] == "http.response.body" and message_obj.get("body"):
                first_chunk_sent.set()
                # Suspend while controller is idle between chunks so begin_close() returns True.
                await anyio.sleep_forever()

        async def _run_request() -> None:
            with request_cancel_scope:
                await app(scope, receive, send)

        cancel_started = 0.0
        with anyio.fail_after(3.0):
            async with anyio.create_task_group() as tg:
                tg.start_soon(_run_request)
                await first_chunk_sent.wait()
                cancel_started = time.monotonic()
                request_cancel_scope.cancel()
        elapsed = time.monotonic() - cancel_started
        return event_loop_tid, elapsed

    try:
        event_loop_tid, elapsed = anyio.run(_run)
        # Idle-path cleanup must respect disconnect_grace_seconds instead of hanging indefinitely.
        assert elapsed < 1.5
        assert begin_close_results == [True]
        assert cleanup_started.wait(timeout=2.0)
        assert len(cleanup_thread_info) == 1
        assert cleanup_thread_info[0][0] != event_loop_tid
        assert cleanup_thread_info[0][1] is True

        # While cleanup is still blocked, turn lock and admission slot must remain held.
        assert not cleanup_completed.is_set()
        slot = chat_service_module._thread_claim_coordinator._slots.get((id(saver), thread_id))
        assert slot is not None and slot.busy is True
        assert chat_api._stream_admission_gate.active_streams == 1
    finally:
        allow_cleanup_finish.set()

    assert cleanup_completed.wait(timeout=5.0)
    assert (id(saver), thread_id) not in chat_service_module._thread_claim_coordinator._slots
    assert chat_api._stream_admission_gate.active_streams == 0

    with TestClient(app) as client:
        follow_up = client.post(
            "/api/v1/chat/stream",
            json={"message": "Second", "thread_id": thread_id, "customer_id": "cust-1"},
        )
        assert follow_up.status_code == 200
        assert _parse_sse_frames(follow_up.text)[-1] == ("done", {"thread_id": thread_id})


def test_chat_stream_idle_disconnect_with_zero_grace_still_runs_background_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    cleanup_started = Event()
    allow_cleanup_finish = Event()
    cleanup_completed = Event()
    begin_close_results: list[bool] = []

    class _ZeroGraceGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            _ = (input, config, kwargs)

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 1 "), {"langgraph_node": "support_agent"}),
                    )
                    yield (
                        "updates",
                        {
                            "format_response": {
                                "intent": IntentType.CATALOG_QUERY.value,
                                "final_response": "Chunk 1 ",
                                "ticket_code": None,
                                "sources": [],
                            }
                        },
                    )
                finally:
                    cleanup_started.set()
                    assert allow_cleanup_finish.wait(timeout=5.0)

            return _gen()

    original_response_cls = chat_api._ClosableStreamingResponse

    def _zero_grace_response(*args: Any, **kwargs: Any) -> Any:
        original_on_close = kwargs["on_close"]

        def _tracked_on_close() -> None:
            try:
                original_on_close()
            finally:
                cleanup_completed.set()

        kwargs["on_close"] = _tracked_on_close
        kwargs["disconnect_grace_seconds"] = 0.0
        response = original_response_cls(*args, **kwargs)
        original_begin_close = response._controller.begin_close

        def _recording_begin_close() -> bool:
            claimed = original_begin_close()
            begin_close_results.append(claimed)
            return claimed

        monkeypatch.setattr(response._controller, "begin_close", _recording_begin_close)
        return response

    monkeypatch.setattr(chat_api, "_ClosableStreamingResponse", _zero_grace_response)

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=_ZeroGraceGraph(),
        checkpointer=saver,
    )

    thread_id = "t-idle-zero-grace"
    body_bytes = json.dumps(
        {"message": "First", "thread_id": thread_id, "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run() -> float:
        request_sent = False
        first_chunk_sent = anyio.Event()
        request_cancel_scope = anyio.CancelScope()
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await anyio.sleep_forever()
            return {"type": "http.disconnect"}  # pragma: no cover

        async def send(message_obj: dict[str, Any]) -> None:
            if message_obj["type"] == "http.response.body" and message_obj.get("body"):
                first_chunk_sent.set()
                await anyio.sleep_forever()

        async def _run_request() -> None:
            with request_cancel_scope:
                await app(scope, receive, send)

        cancel_started = 0.0
        with anyio.fail_after(3.0):
            async with anyio.create_task_group() as tg:
                tg.start_soon(_run_request)
                await first_chunk_sent.wait()
                cancel_started = time.monotonic()
                request_cancel_scope.cancel()
        return time.monotonic() - cancel_started

    try:
        elapsed = anyio.run(_run)
        assert elapsed < 1.0
        assert begin_close_results == [True]
        # Even with disconnect_grace_seconds == 0.0, cleanup thread must still start and run.
        assert cleanup_started.wait(timeout=5.0)
        assert chat_api._stream_admission_gate.active_streams == 1
    finally:
        allow_cleanup_finish.set()

    assert cleanup_completed.wait(timeout=5.0)
    assert (id(saver), thread_id) not in chat_service_module._thread_claim_coordinator._slots
    assert chat_api._stream_admission_gate.active_streams == 0


def test_chat_stream_idle_disconnect_cleanup_exception_is_caught_sanitized_and_wakes_grace(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="app.api.v1.chat")
    on_close_called = Event()

    def _failing_on_close() -> None:
        on_close_called.set()
        raise RuntimeError("idle cleanup boom sk-secret-idle https://internal.idle.local")

    response = chat_api._ClosableStreamingResponse(
        iter(['event: token\ndata: {"content":"Chunk 1 "}\n\n', "event: done\ndata: {}\n\n"]),
        on_close=_failing_on_close,
        media_type="text/event-stream",
        read_timeout_seconds=5.0,
        disconnect_grace_seconds=3.0,
    )

    async def _run() -> float:
        first_chunk_sent = anyio.Event()
        cancel_scope = anyio.CancelScope()
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            await anyio.sleep_forever()
            return {"type": "http.disconnect"}  # pragma: no cover

        async def send(message_obj: dict[str, Any]) -> None:
            if message_obj["type"] == "http.response.body" and message_obj.get("body"):
                first_chunk_sent.set()
                await anyio.sleep_forever()

        async def _call_response() -> None:
            with cancel_scope:
                await response(scope, receive, send)

        cancel_started = 0.0
        with anyio.fail_after(4.0):
            async with anyio.create_task_group() as tg:
                tg.start_soon(_call_response)
                await first_chunk_sent.wait()
                cancel_started = time.monotonic()
                cancel_scope.cancel()
        return time.monotonic() - cancel_started

    elapsed = anyio.run(_run)
    # Exception must be swallowed, sanitized, and still signal closed_event before the 3.0s grace.
    assert on_close_called.is_set()
    assert elapsed < 1.5
    assert "Deferred stream cleanup failed (RuntimeError)" in caplog.text
    assert "sk-secret-idle" not in caplog.text
    assert "internal.idle.local" not in caplog.text


@pytest.mark.parametrize("fallback_close_raises", [False, True])
def test_chat_stream_idle_disconnect_thread_start_failure_falls_back_off_loop(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fallback_close_raises: bool,
) -> None:
    caplog.set_level(logging.WARNING, logger="app.api.v1.chat")
    on_close_called = Event()
    cleanup_tids: list[int] = []

    class _FailingThread:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def start(self) -> None:
            raise RuntimeError("can't start new thread sk-secret-thread")

    monkeypatch.setattr(chat_api, "Thread", _FailingThread)

    def _on_close() -> None:
        cleanup_tids.append(threading.get_ident())
        on_close_called.set()
        if fallback_close_raises:
            raise ValueError("fallback close boom sk-secret-fallback")

    response = chat_api._ClosableStreamingResponse(
        iter(['event: token\ndata: {"content":"Chunk 1 "}\n\n', "event: done\ndata: {}\n\n"]),
        on_close=_on_close,
        media_type="text/event-stream",
        read_timeout_seconds=5.0,
        disconnect_grace_seconds=3.0,
    )

    async def _run() -> tuple[int, float]:
        event_loop_tid = threading.get_ident()
        first_chunk_sent = anyio.Event()
        cancel_scope = anyio.CancelScope()
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            await anyio.sleep_forever()
            return {"type": "http.disconnect"}  # pragma: no cover

        async def send(message_obj: dict[str, Any]) -> None:
            if message_obj["type"] == "http.response.body" and message_obj.get("body"):
                first_chunk_sent.set()
                await anyio.sleep_forever()

        async def _call_response() -> None:
            with cancel_scope:
                await response(scope, receive, send)

        cancel_started = 0.0
        with anyio.fail_after(4.0):
            async with anyio.create_task_group() as tg:
                tg.start_soon(_call_response)
                await first_chunk_sent.wait()
                cancel_started = time.monotonic()
                cancel_scope.cancel()
        return event_loop_tid, time.monotonic() - cancel_started

    event_loop_tid, elapsed = anyio.run(_run)
    assert on_close_called.is_set()
    assert len(cleanup_tids) == 1
    assert cleanup_tids[0] != event_loop_tid
    assert elapsed < 1.5
    assert "Failed to start stream cleanup thread (RuntimeError)" in caplog.text
    assert "sk-secret-thread" not in caplog.text
    if fallback_close_raises:
        assert "Deferred stream cleanup failed (ValueError)" in caplog.text
        assert "sk-secret-fallback" not in caplog.text


def test_chat_stream_idle_disconnect_fallback_blocking_respects_grace_and_loop(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="app.api.v1.chat")
    saver = InMemorySaver()
    cleanup_started = Event()
    allow_cleanup_finish = Event()
    cleanup_completed = Event()
    cleanup_tids: list[int] = []
    call_count = 0

    class _FailingThread:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def start(self) -> None:
            raise RuntimeError("can't start new thread sk-secret-grace")

    monkeypatch.setattr(chat_api, "Thread", _FailingThread)

    class _BlockingCloseGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal call_count
            _ = (input, config, kwargs)
            call_count += 1
            current_call = call_count

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    yield (
                        "messages",
                        (AIMessageChunk(content="Chunk 1 "), {"langgraph_node": "support_agent"}),
                    )
                    yield (
                        "updates",
                        {
                            "format_response": {
                                "intent": IntentType.CATALOG_QUERY.value,
                                "final_response": "Chunk 1 ",
                                "ticket_code": None,
                                "sources": [],
                            }
                        },
                    )
                finally:
                    if current_call == 1:
                        cleanup_tids.append(threading.get_ident())
                        cleanup_started.set()
                        assert allow_cleanup_finish.wait(timeout=5.0)

            return _gen()

    original_response_cls = chat_api._ClosableStreamingResponse

    def _short_grace_response(*args: Any, **kwargs: Any) -> Any:
        original_on_close = kwargs["on_close"]

        def _tracked_on_close() -> None:
            try:
                original_on_close()
            finally:
                cleanup_completed.set()

        kwargs["on_close"] = _tracked_on_close
        kwargs["read_timeout_seconds"] = 5.0
        kwargs["disconnect_grace_seconds"] = 0.08
        return original_response_cls(*args, **kwargs)

    monkeypatch.setattr(chat_api, "_ClosableStreamingResponse", _short_grace_response)

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=_BlockingCloseGraph(),
        checkpointer=saver,
    )

    thread_id = "t-fallback-blocking-grace"
    body_bytes = json.dumps(
        {"message": "First", "thread_id": thread_id, "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run() -> tuple[int, float, int]:
        event_loop_tid = threading.get_ident()
        request_sent = False
        first_chunk_sent = anyio.Event()
        request_cancel_scope = anyio.CancelScope()
        loop_ticks_while_blocked = 0
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await anyio.sleep_forever()
            return {"type": "http.disconnect"}  # pragma: no cover

        async def send(message_obj: dict[str, Any]) -> None:
            if message_obj["type"] == "http.response.body" and message_obj.get("body"):
                first_chunk_sent.set()
                await anyio.sleep_forever()

        async def _run_request() -> None:
            with request_cancel_scope:
                await app(scope, receive, send)

        async def _heartbeat() -> None:
            nonlocal loop_ticks_while_blocked
            while not cleanup_started.is_set():
                await anyio.sleep(0.005)
            # Event loop must keep running concurrently while fallback worker blocks on cleanup.
            for _ in range(3):
                await anyio.sleep(0.005)
                loop_ticks_while_blocked += 1

        cancel_started = 0.0
        with anyio.fail_after(3.0):
            async with anyio.create_task_group() as tg:
                tg.start_soon(_run_request)
                tg.start_soon(_heartbeat)
                await first_chunk_sent.wait()
                cancel_started = time.monotonic()
                request_cancel_scope.cancel()
        return event_loop_tid, time.monotonic() - cancel_started, loop_ticks_while_blocked

    try:
        event_loop_tid, elapsed, loop_ticks = anyio.run(_run)
        assert elapsed < 1.5
        assert loop_ticks == 3
        assert cleanup_started.wait(timeout=2.0)
        assert len(cleanup_tids) == 1
        assert cleanup_tids[0] != event_loop_tid
        assert not cleanup_completed.is_set()
        slot = chat_service_module._thread_claim_coordinator._slots.get((id(saver), thread_id))
        assert slot is not None and slot.busy is True
        assert chat_api._stream_admission_gate.active_streams == 1
        assert "Failed to start stream cleanup thread (RuntimeError)" in caplog.text
        assert "sk-secret-grace" not in caplog.text
    finally:
        allow_cleanup_finish.set()

    assert cleanup_completed.wait(timeout=5.0)
    assert (id(saver), thread_id) not in chat_service_module._thread_claim_coordinator._slots
    assert chat_api._stream_admission_gate.active_streams == 0


def test_chat_stream_idle_disconnect_thread_start_failure_with_zero_grace_runs_off_loop(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="app.api.v1.chat")
    cleanup_started = Event()
    allow_cleanup_finish = Event()
    cleanup_completed = Event()
    cleanup_tids: list[int] = []

    class _FailingThread:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def start(self) -> None:
            raise RuntimeError("can't start new thread sk-secret-zero")

    monkeypatch.setattr(chat_api, "Thread", _FailingThread)

    def _blocking_on_close() -> None:
        cleanup_tids.append(threading.get_ident())
        cleanup_started.set()
        try:
            assert allow_cleanup_finish.wait(timeout=5.0)
        finally:
            cleanup_completed.set()

    response = chat_api._ClosableStreamingResponse(
        iter(['event: token\ndata: {"content":"Chunk 1 "}\n\n', "event: done\ndata: {}\n\n"]),
        on_close=_blocking_on_close,
        media_type="text/event-stream",
        read_timeout_seconds=5.0,
        disconnect_grace_seconds=0.0,
    )

    async def _run() -> tuple[int, float]:
        event_loop_tid = threading.get_ident()
        first_chunk_sent = anyio.Event()
        cancel_scope = anyio.CancelScope()
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            await anyio.sleep_forever()
            return {"type": "http.disconnect"}  # pragma: no cover

        async def send(message_obj: dict[str, Any]) -> None:
            if message_obj["type"] == "http.response.body" and message_obj.get("body"):
                first_chunk_sent.set()
                await anyio.sleep_forever()

        async def _call_response() -> None:
            with cancel_scope:
                await response(scope, receive, send)

        cancel_started = 0.0
        with anyio.fail_after(3.0):
            async with anyio.create_task_group() as tg:
                tg.start_soon(_call_response)
                await first_chunk_sent.wait()
                cancel_started = time.monotonic()
                cancel_scope.cancel()
        return event_loop_tid, time.monotonic() - cancel_started

    try:
        event_loop_tid, elapsed = anyio.run(_run)
        assert elapsed < 1.0
        assert cleanup_started.wait(timeout=5.0)
        assert len(cleanup_tids) == 1
        assert cleanup_tids[0] != event_loop_tid
        assert not cleanup_completed.is_set()
        assert "Failed to start stream cleanup thread (RuntimeError)" in caplog.text
        assert "sk-secret-zero" not in caplog.text
    finally:
        allow_cleanup_finish.set()

    assert cleanup_completed.wait(timeout=5.0)


@pytest.mark.parametrize("disconnect_grace_seconds", [0.5, 0.0])
def test_chat_stream_idle_disconnect_fallback_dispatch_failure_is_caught_and_sanitized(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    disconnect_grace_seconds: float,
) -> None:
    caplog.set_level(logging.WARNING, logger="app.api.v1.chat")

    class _FailingThread:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def start(self) -> None:
            raise RuntimeError("can't start new thread sk-secret-t")

    monkeypatch.setattr(chat_api, "Thread", _FailingThread)

    original_run_sync = anyio.to_thread.run_sync
    fail_cleanup_dispatch = False

    async def _flaky_run_sync(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if fail_cleanup_dispatch:
            raise RuntimeError("worker pool unavailable sk-secret-dispatch")
        return await original_run_sync(func, *args, **kwargs)

    monkeypatch.setattr(anyio.to_thread, "run_sync", _flaky_run_sync)

    response = chat_api._ClosableStreamingResponse(
        iter(['event: token\ndata: {"content":"Chunk 1 "}\n\n', "event: done\ndata: {}\n\n"]),
        on_close=lambda: None,
        media_type="text/event-stream",
        read_timeout_seconds=5.0,
        disconnect_grace_seconds=disconnect_grace_seconds,
    )

    async def _run() -> None:
        nonlocal fail_cleanup_dispatch
        first_chunk_sent = anyio.Event()
        cancel_scope = anyio.CancelScope()
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            await anyio.sleep_forever()
            return {"type": "http.disconnect"}  # pragma: no cover

        async def send(message_obj: dict[str, Any]) -> None:
            if message_obj["type"] == "http.response.body" and message_obj.get("body"):
                first_chunk_sent.set()
                await anyio.sleep_forever()

        async def _call_response() -> None:
            with cancel_scope:
                await response(scope, receive, send)

        with anyio.fail_after(3.0):
            async with anyio.create_task_group() as tg:
                tg.start_soon(_call_response)
                await first_chunk_sent.wait()
                fail_cleanup_dispatch = True
                cancel_scope.cancel()

    anyio.run(_run)
    assert "Failed to start stream cleanup thread (RuntimeError)" in caplog.text
    assert "Fallback stream cleanup dispatch failed (" in caplog.text
    assert "sk-secret-t" not in caplog.text
    assert "sk-secret-dispatch" not in caplog.text


def test_chat_stream_normal_completion_closes_in_worker_without_spawning_cleanup_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    spawned_threads: list[dict[str, Any]] = []
    begin_close_results: list[bool] = []
    cancel_calls = 0

    class _TrackingThread:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            spawned_threads.append({"args": args, "kwargs": kwargs})
            raise AssertionError("Normal stream completion must not spawn a cleanup thread.")

    monkeypatch.setattr(chat_api, "Thread", _TrackingThread)

    original_response_cls = chat_api._ClosableStreamingResponse

    def _tracked_response(*args: Any, **kwargs: Any) -> Any:
        original_on_cancel = kwargs.get("on_cancel")

        def _counting_on_cancel() -> None:
            nonlocal cancel_calls
            cancel_calls += 1
            if callable(original_on_cancel):
                original_on_cancel()

        kwargs["on_cancel"] = _counting_on_cancel
        response = original_response_cls(*args, **kwargs)
        original_begin_close = response._controller.begin_close

        def _recording_begin_close() -> bool:
            claimed = original_begin_close()
            begin_close_results.append(claimed)
            return claimed

        monkeypatch.setattr(response._controller, "begin_close", _recording_begin_close)
        return response

    monkeypatch.setattr(chat_api, "_ClosableStreamingResponse", _tracked_response)

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.CATALOG_QUERY),
        agent_model=_StreamingFakeChatModel(
            model_label="normal-eof",
            stream_handler=lambda _msgs: _chunks_from_strings(["All ", "done."]),
        ),
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat/stream",
            json={"message": "Hi", "thread_id": "t-normal-eof", "customer_id": "cust-1"},
        )
        assert resp.status_code == 200
        assert _parse_sse_frames(resp.text)[-1] == ("done", {"thread_id": "t-normal-eof"})

    assert spawned_threads == []
    assert begin_close_results == [False]
    assert cancel_calls == 0
    assert (id(saver), "t-normal-eof") not in chat_service_module._thread_claim_coordinator._slots
    assert chat_api._stream_admission_gate.active_streams == 0


def test_stream_worker_controller_closes_directly_on_iterator_exception_without_cancel() -> None:
    close_calls = 0
    cancel_calls = 0

    def _failing_iter() -> Iterator[str]:
        raise RuntimeError("iterator exploded")
        yield ""  # pragma: no cover

    def _on_close() -> None:
        nonlocal close_calls
        close_calls += 1

    def _on_cancel() -> None:
        nonlocal cancel_calls
        cancel_calls += 1

    controller = chat_api._StreamWorkerController(
        _failing_iter(),
        on_close=_on_close,
        on_cancel=_on_cancel,
    )

    async def _run() -> None:
        closed_event = anyio.Event()
        controller.attach_closed_event(closed_event)
        with pytest.raises(RuntimeError, match="iterator exploded"):
            await anyio.to_thread.run_sync(
                controller.advance,
                abandon_on_cancel=True,
                limiter=chat_api._get_stream_worker_limiter(),
            )
        with anyio.fail_after(2.0):
            await closed_event.wait()
        assert controller.begin_close() is False

    anyio.run(_run)
    assert close_calls == 1
    assert cancel_calls == 0


def test_stream_worker_controller_on_cancel_exception_is_sanitized_and_skipped_when_already_closed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="app.api.v1.chat")
    cancel_attempts = 0

    def _failing_on_cancel() -> None:
        nonlocal cancel_attempts
        cancel_attempts += 1
        raise RuntimeError("cancel boom sk-secret-cancel")

    controller = chat_api._StreamWorkerController(
        iter(["event: token\ndata: {}\n\n"]),
        on_close=lambda: None,
        on_cancel=_failing_on_cancel,
    )

    controller.request_close()
    assert cancel_attempts == 1
    assert "Stream cancellation callback failed (RuntimeError)" in caplog.text
    assert "sk-secret-cancel" not in caplog.text

    # begin_close() claims idle cleanup and invokes on_cancel once while not yet closed.
    assert controller.begin_close() is True
    assert cancel_attempts == 2

    # Once closed, neither request_close() nor begin_close() triggers on_cancel again.
    controller.request_close()
    assert controller.begin_close() is False
    assert cancel_attempts == 2


def test_chat_stream_disconnect_during_classify_intent_cancels_before_downstream_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    classifier_entered = Event()
    allow_classifier_finish = Event()
    begin_close_called = Event()
    cleanup_completed = Event()
    classifier_calls = 0
    agent_calls = 0
    ticket_service = _FakeTicketService(ticket_code="TCK-9001")

    def _classify(_msgs: Any) -> IntentClassification:
        nonlocal classifier_calls
        classifier_calls += 1
        if classifier_calls == 1:
            classifier_entered.set()
            assert allow_classifier_finish.wait(timeout=5.0)
        return IntentClassification(intent=IntentType.ORDER_SUPPORT)

    def _agent_stream(_msgs: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        nonlocal agent_calls
        agent_calls += 1
        yield from _chunks_from_strings(["Follow-up ", "reply."])

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(order=_make_order()),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=RunnableLambda(_classify),
        agent_model=_StreamingFakeChatModel(
            model_label="cancel-classify",
            stream_handler=_agent_stream,
        ),
    )

    original_response_cls = chat_api._ClosableStreamingResponse

    def _tracked_response(*args: Any, **kwargs: Any) -> Any:
        original_on_close = kwargs["on_close"]

        def _tracked_on_close() -> None:
            try:
                original_on_close()
            finally:
                cleanup_completed.set()

        kwargs["on_close"] = _tracked_on_close
        kwargs["read_timeout_seconds"] = 5.0
        kwargs["disconnect_grace_seconds"] = 2.0
        response = original_response_cls(*args, **kwargs)
        original_begin_close = response._controller.begin_close

        def _tracking_begin_close() -> bool:
            claimed = original_begin_close()
            begin_close_called.set()
            return claimed

        monkeypatch.setattr(response._controller, "begin_close", _tracking_begin_close)
        return response

    monkeypatch.setattr(chat_api, "_ClosableStreamingResponse", _tracked_response)

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )

    thread_id = "t-cancel-classify-disconnect"
    body_bytes = json.dumps(
        {"message": "Please open a return ticket.", "thread_id": thread_id, "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run() -> list[bytes]:
        request_sent = False
        disconnect_trigger = anyio.Event()
        sent_chunks: list[bytes] = []
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnect_trigger.wait()
            return {"type": "http.disconnect"}

        async def send(message_obj: dict[str, Any]) -> None:
            if message_obj["type"] == "http.response.body":
                chunk = bytes(message_obj.get("body", b""))
                if chunk:
                    sent_chunks.append(chunk)

        try:
            with anyio.fail_after(4.0):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(app, scope, receive, send)
                    assert await anyio.to_thread.run_sync(classifier_entered.wait, 5.0)
                    disconnect_trigger.set()
                    assert await anyio.to_thread.run_sync(begin_close_called.wait, 5.0)
                    allow_classifier_finish.set()
        finally:
            allow_classifier_finish.set()
            disconnect_trigger.set()
        return sent_chunks

    sent_chunks = anyio.run(_run)
    assert sent_chunks == []
    assert cleanup_completed.wait(timeout=5.0)
    assert classifier_calls == 1
    assert agent_calls == 0
    assert ticket_service.calls == []
    assert (id(saver), thread_id) not in chat_service_module._thread_claim_coordinator._slots
    assert chat_api._stream_admission_gate.active_streams == 0

    with TestClient(app) as client:
        follow_up = client.post(
            "/api/v1/chat/stream",
            json={"message": "Second try", "thread_id": thread_id, "customer_id": "cust-1"},
        )
        assert follow_up.status_code == 200
        assert _parse_sse_frames(follow_up.text)[-1] == ("done", {"thread_id": thread_id})
    assert agent_calls == 1


def test_chat_stream_timeout_during_classify_intent_cancels_before_downstream_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    classifier_entered = Event()
    allow_classifier_finish = Event()
    cleanup_completed = Event()
    classifier_calls = 0
    agent_calls = 0
    ticket_service = _FakeTicketService(ticket_code="TCK-9002")

    def _classify(_msgs: Any) -> IntentClassification:
        nonlocal classifier_calls
        classifier_calls += 1
        if classifier_calls == 1:
            classifier_entered.set()
            assert allow_classifier_finish.wait(timeout=5.0)
        return IntentClassification(intent=IntentType.ORDER_SUPPORT)

    def _agent_stream(_msgs: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        nonlocal agent_calls
        agent_calls += 1
        yield from _chunks_from_strings(["Recovered ", "reply."])

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(order=_make_order()),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=RunnableLambda(_classify),
        agent_model=_StreamingFakeChatModel(
            model_label="timeout-classify",
            stream_handler=_agent_stream,
        ),
    )

    original_response_cls = chat_api._ClosableStreamingResponse
    response_call = 0

    def _timeout_response(*args: Any, **kwargs: Any) -> Any:
        nonlocal response_call
        response_call += 1
        if response_call == 1:
            original_on_close = kwargs["on_close"]

            def _tracked_on_close() -> None:
                try:
                    original_on_close()
                finally:
                    cleanup_completed.set()

            kwargs["on_close"] = _tracked_on_close
            kwargs["read_timeout_seconds"] = 0.08
            kwargs["disconnect_grace_seconds"] = 0.05
        return original_response_cls(*args, **kwargs)

    monkeypatch.setattr(chat_api, "_ClosableStreamingResponse", _timeout_response)

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )

    thread_id = "t-cancel-classify-timeout"
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/chat/stream",
                json={
                    "message": "Check my order",
                    "thread_id": thread_id,
                    "customer_id": "cust-1",
                },
            )
            assert resp.status_code == 200
            assert _parse_sse_frames(resp.text) == [
                ("error", {"detail": "Chat assistant service is temporarily unavailable."})
            ]
            assert classifier_entered.is_set()
    finally:
        allow_classifier_finish.set()

    assert cleanup_completed.wait(timeout=5.0)
    assert classifier_calls == 1
    assert agent_calls == 0
    assert ticket_service.calls == []
    assert (id(saver), thread_id) not in chat_service_module._thread_claim_coordinator._slots
    assert chat_api._stream_admission_gate.active_streams == 0

    with TestClient(app) as client:
        follow_up = client.post(
            "/api/v1/chat/stream",
            json={"message": "Try again", "thread_id": thread_id, "customer_id": "cust-1"},
        )
        assert follow_up.status_code == 200
        assert _parse_sse_frames(follow_up.text)[-1] == ("done", {"thread_id": thread_id})
    assert agent_calls == 1


@pytest.mark.parametrize("abandon_mode", ["disconnect", "timeout"])
def test_chat_stream_abandon_during_tools_cancels_before_second_agent_round(
    monkeypatch: pytest.MonkeyPatch,
    abandon_mode: str,
) -> None:
    saver = InMemorySaver()
    tool_entered = Event()
    allow_tool_finish = Event()
    begin_close_called = Event()
    cleanup_completed = Event()
    agent_calls = 0
    order_calls = 0
    ticket_service = _FakeTicketService(ticket_code="TCK-9003")

    class _BlockingOrderService(_FakeOrderService):
        def get_order_status(
            self,
            *,
            order_number: str,
            customer_id: str,
            reference_time: datetime | None = None,
        ) -> OrderResponse | None:
            nonlocal order_calls
            order_calls += 1
            if order_calls == 1:
                tool_entered.set()
                assert allow_tool_finish.wait(timeout=5.0)
            return super().get_order_status(
                order_number=order_number,
                customer_id=customer_id,
                reference_time=reference_time,
            )

    def _agent_stream(messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        nonlocal agent_calls
        agent_calls += 1
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        tool_msgs = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if not tool_msgs:
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "get_order_status",
                        "args": json.dumps({"order_number": "SR-2026-1001"}),
                        "id": f"call_order_{agent_calls}",
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
            return
        yield from _chunks_from_strings(["Order ", "delivered."])

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_BlockingOrderService(order=_make_order()),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.ORDER_SUPPORT),
        agent_model=_StreamingFakeChatModel(
            model_label=f"cancel-tools-{abandon_mode}",
            stream_handler=_agent_stream,
        ),
    )

    original_response_cls = chat_api._ClosableStreamingResponse
    response_call = 0

    def _configured_response(*args: Any, **kwargs: Any) -> Any:
        nonlocal response_call
        response_call += 1
        if response_call == 1:
            original_on_close = kwargs["on_close"]

            def _tracked_on_close() -> None:
                try:
                    original_on_close()
                finally:
                    cleanup_completed.set()

            kwargs["on_close"] = _tracked_on_close
            kwargs["read_timeout_seconds"] = 0.08 if abandon_mode == "timeout" else 5.0
            kwargs["disconnect_grace_seconds"] = 0.05 if abandon_mode == "timeout" else 2.0
        response = original_response_cls(*args, **kwargs)
        if response_call == 1:
            original_begin_close = response._controller.begin_close

            def _tracking_begin_close() -> bool:
                claimed = original_begin_close()
                begin_close_called.set()
                return claimed

            monkeypatch.setattr(response._controller, "begin_close", _tracking_begin_close)
        return response

    monkeypatch.setattr(chat_api, "_ClosableStreamingResponse", _configured_response)

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )

    thread_id = f"t-cancel-tools-{abandon_mode}"
    if abandon_mode == "timeout":
        try:
            with TestClient(app) as client:
                resp = client.post(
                    "/api/v1/chat/stream",
                    json={
                        "message": "Track SR-2026-1001",
                        "thread_id": thread_id,
                        "customer_id": "cust-101",
                    },
                )
                assert resp.status_code == 200
                assert _parse_sse_frames(resp.text) == [
                    ("error", {"detail": "Chat assistant service is temporarily unavailable."})
                ]
                assert tool_entered.is_set()
        finally:
            allow_tool_finish.set()
    else:
        body_bytes = json.dumps(
            {
                "message": "Track SR-2026-1001",
                "thread_id": thread_id,
                "customer_id": "cust-101",
            }
        ).encode("utf-8")

        async def _run_disconnect() -> list[bytes]:
            request_sent = False
            disconnect_trigger = anyio.Event()
            sent_chunks: list[bytes] = []
            scope: dict[str, Any] = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/api/v1/chat/stream",
                "raw_path": b"/api/v1/chat/stream",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body_bytes)).encode("ascii")),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("testserver", 80),
            }

            async def receive() -> dict[str, Any]:
                nonlocal request_sent
                if not request_sent:
                    request_sent = True
                    return {"type": "http.request", "body": body_bytes, "more_body": False}
                await disconnect_trigger.wait()
                return {"type": "http.disconnect"}

            async def send(message_obj: dict[str, Any]) -> None:
                if message_obj["type"] == "http.response.body":
                    chunk = bytes(message_obj.get("body", b""))
                    if chunk:
                        sent_chunks.append(chunk)

            try:
                with anyio.fail_after(4.0):
                    async with anyio.create_task_group() as tg:
                        tg.start_soon(app, scope, receive, send)
                        assert await anyio.to_thread.run_sync(tool_entered.wait, 5.0)
                        disconnect_trigger.set()
                        assert await anyio.to_thread.run_sync(begin_close_called.wait, 5.0)
                        allow_tool_finish.set()
            finally:
                allow_tool_finish.set()
                disconnect_trigger.set()
            return sent_chunks

        assert anyio.run(_run_disconnect) == []

    assert cleanup_completed.wait(timeout=5.0)
    assert order_calls == 1
    assert agent_calls == 1
    assert ticket_service.calls == []
    assert (id(saver), thread_id) not in chat_service_module._thread_claim_coordinator._slots
    assert chat_api._stream_admission_gate.active_streams == 0

    with TestClient(app) as client:
        follow_up = client.post(
            "/api/v1/chat/stream",
            json={
                "message": "Check status again",
                "thread_id": thread_id,
                "customer_id": "cust-101",
            },
        )
        assert follow_up.status_code == 200
        assert _parse_sse_frames(follow_up.text)[-1] == ("done", {"thread_id": thread_id})


def test_chat_stream_disconnect_during_summarize_conversation_cancels_before_classifier_and_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    summarizer_entered = Event()
    allow_summarizer_finish = Event()
    begin_close_called = Event()
    cleanup_completed = Event()
    block_summarizer = False
    classifier_calls_on_blocked_turn = 0
    agent_calls_on_blocked_turn = 0

    def _summarizer_stream(_msgs: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        if block_summarizer:
            summarizer_entered.set()
            assert allow_summarizer_finish.wait(timeout=5.0)
        yield from _chunks_from_strings(["Summary text."])

    def _classify(_msgs: Any) -> IntentClassification:
        nonlocal classifier_calls_on_blocked_turn
        if block_summarizer:
            classifier_calls_on_blocked_turn += 1
        return IntentClassification(intent=IntentType.CATALOG_QUERY)

    def _agent_stream(_msgs: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        nonlocal agent_calls_on_blocked_turn
        if block_summarizer:
            agent_calls_on_blocked_turn += 1
        yield from _chunks_from_strings(["Visible ", "answer."])

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=RunnableLambda(_classify),
        agent_model=_StreamingFakeChatModel(
            model_label="cancel-summary-agent",
            stream_handler=_agent_stream,
        ),
        summarizer_model=_StreamingFakeChatModel(
            model_label="cancel-summary-model",
            stream_handler=_summarizer_stream,
        ),
        summarization_config=SummarizationConfig(trigger_messages=4, keep_messages=2),
    )

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
        turn_lock_timeout_seconds=0.2,
    )

    thread_id = "t-cancel-summarize"
    with TestClient(app) as client:
        for idx in (1, 2):
            resp = client.post(
                "/api/v1/chat/stream",
                json={
                    "message": f"Warmup {idx}",
                    "thread_id": thread_id,
                    "customer_id": "cust-1",
                },
            )
            assert resp.status_code == 200

    original_response_cls = chat_api._ClosableStreamingResponse

    def _tracked_response(*args: Any, **kwargs: Any) -> Any:
        original_on_close = kwargs["on_close"]

        def _tracked_on_close() -> None:
            try:
                original_on_close()
            finally:
                cleanup_completed.set()

        kwargs["on_close"] = _tracked_on_close
        kwargs["read_timeout_seconds"] = 5.0
        kwargs["disconnect_grace_seconds"] = 2.0
        response = original_response_cls(*args, **kwargs)
        original_begin_close = response._controller.begin_close

        def _tracking_begin_close() -> bool:
            claimed = original_begin_close()
            begin_close_called.set()
            return claimed

        monkeypatch.setattr(response._controller, "begin_close", _tracking_begin_close)
        return response

    monkeypatch.setattr(chat_api, "_ClosableStreamingResponse", _tracked_response)
    block_summarizer = True

    body_bytes = json.dumps(
        {"message": "Turn 3 triggers summary", "thread_id": thread_id, "customer_id": "cust-1"}
    ).encode("utf-8")

    async def _run() -> list[bytes]:
        request_sent = False
        disconnect_trigger = anyio.Event()
        sent_chunks: list[bytes] = []
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/chat/stream",
            "raw_path": b"/api/v1/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnect_trigger.wait()
            return {"type": "http.disconnect"}

        async def send(message_obj: dict[str, Any]) -> None:
            if message_obj["type"] == "http.response.body":
                chunk = bytes(message_obj.get("body", b""))
                if chunk:
                    sent_chunks.append(chunk)

        try:
            with anyio.fail_after(4.0):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(app, scope, receive, send)
                    assert await anyio.to_thread.run_sync(summarizer_entered.wait, 5.0)
                    disconnect_trigger.set()
                    assert await anyio.to_thread.run_sync(begin_close_called.wait, 5.0)
                    allow_summarizer_finish.set()
        finally:
            allow_summarizer_finish.set()
            disconnect_trigger.set()
        return sent_chunks

    assert anyio.run(_run) == []
    assert cleanup_completed.wait(timeout=5.0)
    assert classifier_calls_on_blocked_turn == 0
    assert agent_calls_on_blocked_turn == 0
    assert (id(saver), thread_id) not in chat_service_module._thread_claim_coordinator._slots
    assert chat_api._stream_admission_gate.active_streams == 0


def test_stream_chat_cancel_event_stops_before_stream_and_invoke_and_releases_lock() -> None:
    saver = InMemorySaver()

    # 1. Pre-cancelled stream_chat with streaming graph never invokes stream().
    stream_called = False

    class _NeverStreamGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            nonlocal stream_called
            _ = (input, config, kwargs)
            stream_called = True
            return iter(())

    pre_cancel = Event()
    pre_cancel.set()
    service = ChatService(graph=_NeverStreamGraph(), checkpointer=saver)
    events = list(
        service.stream_chat(
            ChatRequest(message="Hi", thread_id="t-pre-cancel-stream", customer_id="cust-1"),
            cancel_event=pre_cancel,
        )
    )
    assert events == []
    assert stream_called is False
    assert (
        id(saver),
        "t-pre-cancel-stream",
    ) not in chat_service_module._thread_claim_coordinator._slots

    # 2. Pre-cancelled stream_chat with invoke-only graph never invokes invoke().
    invoke_stub = _InvokeOnlyStubGraph(
        {
            "intent": IntentType.CATALOG_QUERY.value,
            "final_response": "Should not emit.",
            "ticket_code": None,
            "sources": [],
        }
    )
    invoke_service = ChatService(graph=invoke_stub, checkpointer=saver)
    assert (
        list(
            invoke_service.stream_chat(
                ChatRequest(message="Hi", thread_id="t-pre-cancel-invoke", customer_id="cust-1"),
                cancel_event=pre_cancel,
            )
        )
        == []
    )
    assert invoke_stub.invocations == []
    assert (
        id(saver),
        "t-pre-cancel-invoke",
    ) not in chat_service_module._thread_claim_coordinator._slots

    # 3. Cancellation set during invoke() stops before yielding token/meta/done.
    mid_invoke_cancel = Event()

    class _CancellingInvokeGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            mid_invoke_cancel.set()
            return {
                "intent": IntentType.CATALOG_QUERY.value,
                "final_response": "Suppressed after cancel.",
                "ticket_code": None,
                "sources": [],
            }

    mid_invoke_service = ChatService(graph=_CancellingInvokeGraph(), checkpointer=saver)
    assert (
        list(
            mid_invoke_service.stream_chat(
                ChatRequest(message="Hi", thread_id="t-mid-cancel-invoke", customer_id="cust-1"),
                cancel_event=mid_invoke_cancel,
            )
        )
        == []
    )
    assert (
        id(saver),
        "t-mid-cancel-invoke",
    ) not in chat_service_module._thread_claim_coordinator._slots

    # 4. Cancellation set inside stream() factory closes stream_iter without pulling next().
    factory_cancel = Event()
    next_called = False
    closed_called = False

    class _TrackedIterator:
        def __iter__(self) -> Iterator[tuple[str, Any]]:
            return self

        def __next__(self) -> tuple[str, Any]:
            nonlocal next_called
            next_called = True
            raise StopIteration

        def close(self) -> None:
            nonlocal closed_called
            closed_called = True

    class _FactoryCancelGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            _ = (input, config, kwargs)
            factory_cancel.set()
            return _TrackedIterator()

    factory_service = ChatService(graph=_FactoryCancelGraph(), checkpointer=saver)
    assert (
        list(
            factory_service.stream_chat(
                ChatRequest(message="Hi", thread_id="t-factory-cancel", customer_id="cust-1"),
                cancel_event=factory_cancel,
            )
        )
        == []
    )
    assert next_called is False
    assert closed_called is True
    assert (
        id(saver),
        "t-factory-cancel",
    ) not in chat_service_module._thread_claim_coordinator._slots

    # 5. Cancellation set right before an exception suppresses error SSE event and frees lock.
    err_cancel = Event()
    err_closed = False

    class _CancelledErrorIterator:
        def __iter__(self) -> Iterator[tuple[str, Any]]:
            return self

        def __next__(self) -> tuple[str, Any]:
            err_cancel.set()
            raise RuntimeError("cancelled failure")

        def close(self) -> None:
            nonlocal err_closed
            err_closed = True

    class _CancelledErrorGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            _ = (input, config, kwargs)
            return _CancelledErrorIterator()

    err_service = ChatService(graph=_CancelledErrorGraph(), checkpointer=saver)
    assert (
        list(
            err_service.stream_chat(
                ChatRequest(message="Hi", thread_id="t-err-cancel", customer_id="cust-1"),
                cancel_event=err_cancel,
            )
        )
        == []
    )
    assert err_closed is True
    assert (id(saver), "t-err-cancel") not in chat_service_module._thread_claim_coordinator._slots

    # 6. Cancellation set after emitting token stops before meta/done on next pull.
    post_token_cancel = Event()
    post_token_service = ChatService(
        graph=_CustomStreamGraph(
            [
                (
                    "messages",
                    (AIMessageChunk(content="First "), {"langgraph_node": "support_agent"}),
                ),
                (
                    "updates",
                    {
                        "format_response": {
                            "intent": IntentType.CATALOG_QUERY.value,
                            "final_response": "First",
                            "ticket_code": None,
                            "sources": [],
                        }
                    },
                ),
            ]
        ),
        checkpointer=saver,
    )
    stream = post_token_service.stream_chat(
        ChatRequest(message="Hi", thread_id="t-post-token-cancel", customer_id="cust-1"),
        cancel_event=post_token_cancel,
    )
    assert next(stream) == ChatStreamEvent(
        event=StreamEventType.TOKEN,
        data=ChatStreamTokenPayload(content="First "),
    )
    post_token_cancel.set()
    assert list(stream) == []
    assert (
        id(saver),
        "t-post-token-cancel",
    ) not in chat_service_module._thread_claim_coordinator._slots


def test_managed_stream_iterator_cancel_stops_active_non_streamable_pull_and_closes_upstream() -> (
    None
):
    saver = InMemorySaver()
    pull_entered = Event()
    allow_pull_return = Event()
    downstream_pulled = Event()
    upstream_closed = Event()

    class _BlockedNonStreamableGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (input, config, kwargs)
            raise AssertionError("invoke() should not be called.")

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            _ = (input, config, kwargs)

            def _gen() -> Iterator[tuple[str, Any]]:
                try:
                    pull_entered.set()
                    assert allow_pull_return.wait(timeout=5.0)
                    yield ("updates", {"classify_intent": {"intent": "order_support"}})
                    downstream_pulled.set()
                    yield (
                        "messages",
                        (
                            AIMessageChunk(content="Never emitted"),
                            {"langgraph_node": "support_agent"},
                        ),
                    )
                finally:
                    upstream_closed.set()

            return _gen()

    service = ChatService(graph=_BlockedNonStreamableGraph(), checkpointer=saver)
    stream = service.stream_chat(
        ChatRequest(message="Hi", thread_id="t-managed-cancel", customer_id="cust-1")
    )
    cancel_fn = getattr(stream, "cancel", None)
    assert callable(cancel_fn)

    collected: list[ChatStreamEvent] = []

    def _consume() -> None:
        collected.extend(stream)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_consume)
        try:
            assert pull_entered.wait(timeout=5.0)
            cancel_fn()
        finally:
            allow_pull_return.set()
        future.result(timeout=5.0)

    assert collected == []
    assert not downstream_pulled.is_set()
    assert upstream_closed.is_set()
    assert (
        id(saver),
        "t-managed-cancel",
    ) not in chat_service_module._thread_claim_coordinator._slots


# ---------------------------------------------------------------------------
# 6. Multi-Turn Persistence & Opt-In Live PostgreSQL Streaming Round-Trip
# ---------------------------------------------------------------------------


def test_chat_stream_multi_turn_persists_history_identically_to_chat() -> None:
    saver = InMemorySaver()
    replies = iter([["First ", "answer."], ["Second ", "answer."]])
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_make_classifier(IntentType.CATALOG_QUERY),
        agent_model=_StreamingFakeChatModel(
            model_label="multi-turn",
            stream_handler=lambda _msgs: _chunks_from_strings(next(replies)),
        ),
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(
        graph=graph,
        checkpointer=saver,
    )
    app.dependency_overrides[get_conversation_history_service] = lambda: ConversationHistoryService(
        checkpointer=saver
    )

    with TestClient(app) as client:
        r1 = client.post(
            "/api/v1/chat/stream",
            json={"message": "Turn 1 question", "thread_id": "t-persist", "customer_id": "cust-1"},
        )
        assert r1.status_code == 200
        assert _parse_sse_frames(r1.text)[-1] == ("done", {"thread_id": "t-persist"})

        r2 = client.post(
            "/api/v1/chat/stream",
            json={"message": "Turn 2 question", "thread_id": "t-persist", "customer_id": "cust-1"},
        )
        assert r2.status_code == 200
        assert _parse_sse_frames(r2.text)[-1] == ("done", {"thread_id": "t-persist"})

        hist_resp = client.get("/api/v1/threads/t-persist/history")
        assert hist_resp.status_code == 200
        assert hist_resp.json() == [
            {"role": "user", "content": "Turn 1 question"},
            {"role": "assistant", "content": "First answer."},
            {"role": "user", "content": "Turn 2 question"},
            {"role": "assistant", "content": "Second answer."},
        ]


def _postgres_target_key(database_url: str) -> tuple[str, str, str] | None:
    """Resolve a PostgreSQL URL into a normalized (hosts, ports, dbname) target key."""
    try:
        conninfo = normalize_postgres_conninfo(database_url)
    except CheckpointerConfigurationError:
        return None
    parsed = conninfo_to_dict(conninfo)
    raw_host = str(parsed.get("hostaddr") or parsed.get("host") or "localhost")
    normalized_hosts = ",".join(
        "localhost"
        if part.strip().lower() in {"localhost", "127.0.0.1", "::1"}
        else part.strip().lower()
        for part in raw_host.split(",")
    )
    raw_port = str(parsed.get("port") or "5432")
    normalized_ports = ",".join(part.strip() or "5432" for part in raw_port.split(","))
    dbname = str(parsed.get("dbname") or parsed.get("user") or "").strip()
    return (normalized_hosts, normalized_ports, dbname)


def _validate_live_test_database_url(
    *,
    raw_test_url: str,
    app_database_urls: Sequence[str],
) -> str:
    """Validate TEST_DATABASE_URL and skip if it points to the same target as the app DB."""
    normalized_test_url = raw_test_url.strip()
    if not normalized_test_url:
        pytest.skip(
            "TEST_DATABASE_URL is not configured; refusing to write to application DATABASE_URL."
        )

    try:
        test_conninfo = normalize_postgres_conninfo(normalized_test_url)
    except CheckpointerConfigurationError as exc:
        pytest.skip(f"TEST_DATABASE_URL is not a PostgreSQL psycopg URI ({exc}); skipping test.")

    test_target = _postgres_target_key(normalized_test_url)
    for app_url in app_database_urls:
        stripped_app = app_url.strip()
        if not stripped_app:
            continue
        app_target = _postgres_target_key(stripped_app)
        if stripped_app == normalized_test_url or (
            test_target is not None and app_target == test_target
        ):
            pytest.skip(
                "TEST_DATABASE_URL resolves to the same database target as application "
                "DATABASE_URL; refusing to run live write test."
            )
        try:
            if normalize_postgres_conninfo(stripped_app) == test_conninfo:
                pytest.skip(
                    "TEST_DATABASE_URL resolves to the same database target as application "
                    "DATABASE_URL; refusing to run live write test."
                )
        except CheckpointerConfigurationError:
            continue

    return normalized_test_url


@pytest.mark.parametrize(
    ("app_url", "test_url"),
    [
        (
            "postgresql+psycopg://shop:shop@localhost:5432/shop_resolver",
            "postgresql+psycopg://shop:shop@localhost:5432/shop_resolver",
        ),
        (
            "postgresql+psycopg://shop:shop@localhost:5432/shop_resolver",
            "postgresql://shop:shop@localhost:5432/shop_resolver",
        ),
        (
            "postgresql+psycopg://shop:shop@localhost:5432/shop_resolver",
            "postgres://shop:shop@localhost/shop_resolver",
        ),
        (
            "postgresql+psycopg://shop:shop@localhost:5432/shop_resolver",
            "postgresql://other:pass@127.0.0.1:5432/shop_resolver?sslmode=disable",
        ),
    ],
)
def test_live_postgres_guard_rejects_application_database_target(
    app_url: str,
    test_url: str,
) -> None:
    with pytest.raises(pytest.skip.Exception, match="same database target"):
        _validate_live_test_database_url(
            raw_test_url=test_url,
            app_database_urls=[app_url],
        )


_LIVE_TEST_DB_MARKER = "shop_resolver_live_test_db"


def _verify_dedicated_test_database_marker(session: Any) -> None:
    """Require a positive test-only database comment marker before any live write or cleanup."""
    raw_comment = session.execute(
        text(
            "SELECT pg_catalog.shobj_description(d.oid, 'pg_database') "
            "FROM pg_catalog.pg_database AS d "
            "WHERE d.datname = current_database()"
        )
    ).scalar_one_or_none()
    tokens = raw_comment.split() if isinstance(raw_comment, str) else []
    if _LIVE_TEST_DB_MARKER not in tokens:
        pytest.skip(
            "Connected PostgreSQL database is missing the dedicated test marker comment "
            f"'{_LIVE_TEST_DB_MARKER}' (run COMMENT ON DATABASE <test_db> IS "
            f"'{_LIVE_TEST_DB_MARKER}'); refusing to run live write test."
        )


def test_live_postgres_guard_accepts_distinct_test_database_target() -> None:
    validated = _validate_live_test_database_url(
        raw_test_url="postgresql+psycopg://shop:shop@localhost:5432/shop_resolver_test",
        app_database_urls=["postgresql+psycopg://shop:shop@localhost:5432/shop_resolver"],
    )
    assert validated == "postgresql+psycopg://shop:shop@localhost:5432/shop_resolver_test"


@pytest.mark.parametrize(
    "db_comment",
    [None, "", "   ", "production application database", "shop_resolver_live_test_db_other"],
)
def test_live_postgres_guard_requires_dedicated_database_marker(db_comment: str | None) -> None:
    class _FakeScalarResult:
        def scalar_one_or_none(self) -> str | None:
            return db_comment

    class _FakeMarkerSession:
        def execute(self, statement: Any) -> _FakeScalarResult:
            _ = statement
            return _FakeScalarResult()

    with pytest.raises(pytest.skip.Exception, match=_LIVE_TEST_DB_MARKER):
        _verify_dedicated_test_database_marker(_FakeMarkerSession())


@pytest.mark.parametrize(
    "db_comment",
    [_LIVE_TEST_DB_MARKER, f"Dedicated CI DB {_LIVE_TEST_DB_MARKER} ephemeral"],
)
def test_live_postgres_guard_accepts_database_with_marker(db_comment: str) -> None:
    class _FakeScalarResult:
        def scalar_one_or_none(self) -> str:
            return db_comment

    class _FakeMarkerSession:
        def execute(self, statement: Any) -> _FakeScalarResult:
            _ = statement
            return _FakeScalarResult()

    _verify_dedicated_test_database_marker(_FakeMarkerSession())


@pytest.fixture
def live_test_postgres_db(monkeypatch: pytest.MonkeyPatch) -> Generator[str, None, None]:
    """Require explicit opt-in and a dedicated TEST_DATABASE_URL for live PostgreSQL E2E writes."""
    if os.environ.get("RUN_LIVE_POSTGRES_TESTS", "").strip().lower() not in {"1", "true", "yes"}:
        pytest.skip(
            "Set RUN_LIVE_POSTGRES_TESTS=1 and TEST_DATABASE_URL to run live PostgreSQL E2E tests."
        )

    # Capture application DB target before overriding settings.database_url.
    original_app_urls = [settings.database_url, os.environ.get("DATABASE_URL", "")]
    raw_url = _validate_live_test_database_url(
        raw_test_url=os.environ.get("TEST_DATABASE_URL", ""),
        app_database_urls=original_app_urls,
    )

    monkeypatch.setattr(settings, "database_url", raw_url)
    close_checkpointer()
    dispose_engine()

    try:
        with SessionLocal() as session:
            session.execute(text("SELECT 1"))
            _verify_dedicated_test_database_marker(session)
            tickets_table = session.execute(
                text("SELECT to_regclass('public.support_tickets')")
            ).scalar_one_or_none()
            if tickets_table is None:
                pytest.skip("support_tickets table does not exist; skipping live E2E test.")
    except (SQLAlchemyError, OSError) as exc:
        pytest.skip(
            f"Test PostgreSQL is unreachable ({type(exc).__name__}); skipping live stream E2E test."
        )

    try:
        yield raw_url
    finally:
        close_checkpointer()
        dispose_engine()


def test_chat_stream_postgres_round_trip(live_test_postgres_db: str) -> None:
    _ = live_test_postgres_db
    suffix = uuid4().hex[:10]
    customer_id = f"e2e-stream-cust-{suffix}"
    thread_id = f"e2e-stream-thread-{suffix}"

    def _return_stream(messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        tool_msgs = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if not tool_msgs:
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "create_support_ticket",
                        "args": json.dumps(
                            {
                                "category": "return",
                                "order_number": "SR-2026-1001",
                                "summary": "Customer requested a return via live SSE E2E test.",
                            }
                        ),
                        "id": f"e2e_stream_call_{suffix}",
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
            return
        tool_payload = json.loads(str(tool_msgs[-1].content))
        code = tool_payload["ticket_code"]
        yield from _chunks_from_strings(["Your return ticket ", f"{code} ", "has been created."])

    try:
        app = create_app()
        app.dependency_overrides[get_chat_service] = lambda: ChatService(
            graph_factory=lambda: build_chat_graph(
                rag_service=_FakeRAGService(),
                product_service=get_product_service(),
                order_service=get_order_service(),
                ticket_service=get_ticket_service(),
                checkpointer=get_checkpointer(),
                intent_classifier=_make_classifier(IntentType.ORDER_SUPPORT),
                agent_model=_StreamingFakeChatModel(
                    model_label="e2e-stream",
                    stream_handler=_return_stream,
                ),
            ),
            checkpointer_factory=get_checkpointer,
        )

        with TestClient(app) as client:
            stream_resp = client.post(
                "/api/v1/chat/stream",
                json={
                    "message": "Please open a return ticket for order SR-2026-1001.",
                    "thread_id": thread_id,
                    "customer_id": customer_id,
                },
            )
            assert stream_resp.status_code == 200
            assert stream_resp.headers["content-type"] == "text/event-stream; charset=utf-8"

            frames = _parse_sse_frames(stream_resp.text)
            token_text = "".join(data["content"] for ev, data in frames if ev == "token")
            meta_frames = [data for ev, data in frames if ev == "meta"]
            assert len(meta_frames) == 1
            meta = meta_frames[0]
            assert meta["thread_id"] == thread_id
            assert meta["intent"] == "order_support"
            created_ticket_code = meta["ticket_code"]
            assert isinstance(created_ticket_code, str)
            assert re.fullmatch(r"TCK-\d{4,}", created_ticket_code) is not None
            assert token_text == f"Your return ticket {created_ticket_code} has been created."
            assert frames[-1] == ("done", {"thread_id": thread_id})

            tickets_resp = client.get("/api/v1/tickets", params={"customer_id": customer_id})
            assert tickets_resp.status_code == 200
            assert any(
                t["ticket_code"] == created_ticket_code and t["thread_id"] == thread_id
                for t in tickets_resp.json()
            )

            hist_resp = client.get(f"/api/v1/threads/{thread_id}/history")
            assert hist_resp.status_code == 200
            assert hist_resp.json() == [
                {
                    "role": "user",
                    "content": "Please open a return ticket for order SR-2026-1001.",
                },
                {
                    "role": "assistant",
                    "content": f"Your return ticket {created_ticket_code} has been created.",
                },
            ]
    finally:
        close_checkpointer()
        with SessionLocal() as session, session.begin():
            session.execute(
                text(
                    "DELETE FROM support_tickets "
                    "WHERE thread_id = :thread_id AND customer_id = :customer_id"
                ),
                {"thread_id": thread_id, "customer_id": customer_id},
            )
            for table_name in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                exists = session.execute(
                    text("SELECT to_regclass(:tbl)"),
                    {"tbl": f"public.{table_name}"},
                ).scalar_one_or_none()
                if exists is not None:
                    session.execute(
                        text(f"DELETE FROM {table_name} WHERE thread_id = :thread_id"),
                        {"thread_id": thread_id},
                    )


# ---------------------------------------------------------------------------
# 7. Strict Layer Boundary Assertions (AST)
# ---------------------------------------------------------------------------


def _collect_resolved_imports(file_path: Path, package_parts: tuple[str, ...]) -> set[str]:
    """Collect absolute and resolved relative imports, including submodule aliases."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                if node.level > len(package_parts):
                    base_parts: tuple[str, ...] = ()
                else:
                    base_parts = package_parts[: len(package_parts) - node.level + 1]
                if node.module:
                    base = ".".join((*base_parts, node.module))
                else:
                    base = ".".join(base_parts)
            else:
                base = node.module or ""

            if base:
                imported.add(base)
            for alias in node.names:
                if alias.name == "*":
                    continue
                if base:
                    imported.add(f"{base}.{alias.name}")
                else:
                    imported.add(alias.name)
    return imported


def _find_forbidden_imports(imported: set[str], forbidden_prefixes: tuple[str, ...]) -> list[str]:
    return sorted(
        module
        for module in imported
        if any(module == prefix or module.startswith(f"{prefix}.") for prefix in forbidden_prefixes)
    )


def test_sr13_modules_preserve_strict_layer_boundaries() -> None:
    schema_imports = _collect_resolved_imports(
        REPO_ROOT / "app" / "schemas" / "chat.py",
        package_parts=("app", "schemas"),
    )
    allowed_schema_roots = set(sys.stdlib_module_names) | {"pydantic"}
    disallowed_schema_imports = sorted(
        mod for mod in schema_imports if mod.split(".", maxsplit=1)[0] not in allowed_schema_roots
    )
    assert disallowed_schema_imports == []

    service_imports = _collect_resolved_imports(
        REPO_ROOT / "app" / "services" / "chat.py",
        package_parts=("app", "services"),
    )
    assert (
        _find_forbidden_imports(
            service_imports,
            (
                "fastapi",
                "starlette",
                "psycopg",
                "psycopg_pool",
                "sqlalchemy",
                "app.db",
                "app.repositories",
                "app.ai",
            ),
        )
        == []
    )

    api_imports = _collect_resolved_imports(
        REPO_ROOT / "app" / "api" / "v1" / "chat.py",
        package_parts=("app", "api", "v1"),
    )
    assert (
        _find_forbidden_imports(
            api_imports,
            (
                "psycopg",
                "psycopg_pool",
                "sqlalchemy",
                "langgraph",
                "app.db",
                "app.repositories",
                "app.ai",
            ),
        )
        == []
    )
