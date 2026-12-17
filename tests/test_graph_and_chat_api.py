import ast
import inspect
import json
import logging
import os
import re
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from threading import Barrier, Condition, Event, Lock
from typing import Any
from uuid import uuid4

import fastapi.routing as fastapi_routing
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, ValidationError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

import app.ai as ai_package
from app.ai import checkpointer as checkpointer_module
from app.ai import graph as graph_module
from app.ai import prompts as prompts_module
from app.ai.checkpointer import (
    CheckpointerConfigurationError,
    close_checkpointer,
    get_checkpointer,
    normalize_postgres_conninfo,
)
from app.ai.graph import (
    DEFAULT_GRAPH_RECURSION_LIMIT,
    MAX_AGENT_CONTEXT_CHARS,
    MAX_AGENT_CONTEXT_MESSAGES,
    MAX_AGENT_TOOL_ITERATIONS,
    AgentState,
    build_chat_graph,
    extract_turn_tool_artifacts,
    route_by_intent,
)
from app.ai.llm import LLMConfigurationError
from app.ai.prompts import (
    AGENT_SYNTHESIS_FALLBACK_RESPONSE,
    INTENT_ROUTER_SYSTEM_PROMPT,
    OUT_OF_SCOPE_FALLBACK_RESPONSE,
    RAG_HUMAN_PROMPT,
    RAG_NO_CONTEXT_REFUSAL,
    RAG_PROMPT_TEMPLATE,
    RAG_SYSTEM_PROMPT,
    SUPPORT_AGENT_SYSTEM_PROMPT,
    TICKET_CREATION_FAILURE_RESPONSE,
    build_intent_router_messages,
    build_rag_messages,
    build_support_agent_system_prompt,
)
from app.api.dependencies import (
    get_chat_service,
    get_conversation_history_service,
    get_order_service,
    get_product_service,
    get_rag_service,
    get_ticket_service,
)
from app.api.v1 import chat as chat_api
from app.core.config import Settings, settings
from app.db.session import SessionLocal, dispose_engine
from app.main import create_app
from app.repositories.knowledge import RetrievedChunk
from app.schemas.chat import (
    MAX_CHAT_MESSAGE_LENGTH,
    MAX_IDENTIFIER_LENGTH,
    ChatRequest,
    ChatResponse,
    ConversationMessage,
    IntentClassification,
    IntentType,
    MessageRole,
)
from app.schemas.order import OrderItemResponse, OrderResponse, ReturnEligibility
from app.schemas.product import ProductResponse
from app.schemas.ticket import TicketCategory, TicketResponse
from app.services import chat as chat_service_module
from app.services.chat import (
    DEFAULT_CHAT_RECURSION_LIMIT,
    ChatExecutionError,
    ChatService,
    ConversationHistoryService,
    ConversationStorageError,
    ThreadOwnershipError,
    validate_chat_thread_id,
    validate_customer_id,
    validate_thread_id,
)
from app.services.rag import RAGService

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _reset_runtime_state(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    # Earlier Alembic tests call fileConfig() with disable_existing_loggers=True.
    monkeypatch.setattr(checkpointer_module.logger, "disabled", False)
    monkeypatch.setattr(chat_service_module.logger, "disabled", False)
    chat_service_module._thread_claim_coordinator._claimed_owners.clear()
    close_checkpointer()
    dispose_engine()
    yield
    chat_service_module._thread_claim_coordinator._claimed_owners.clear()
    close_checkpointer()
    dispose_engine()


# ---------------------------------------------------------------------------
# Offline Fakes & Helpers
# ---------------------------------------------------------------------------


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
        error: Exception | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self._rag_response = rag_response
        self._error = error
        self.retrieve_calls: list[dict[str, Any]] = []
        self.answer_calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> Sequence[_FakeChunk]:
        self.retrieve_calls.append(
            {"query": query, "top_k": top_k, "similarity_threshold": similarity_threshold}
        )
        if self._error is not None:
            raise self._error
        return list(self._chunks)

    def answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        config: RunnableConfig | None = None,
    ) -> _FakeRAGResponse:
        self.answer_calls.append(
            {
                "query": query,
                "top_k": top_k,
                "similarity_threshold": similarity_threshold,
                "config": config,
            }
        )
        if self._error is not None:
            raise self._error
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
        self.calls: list[dict[str, Any]] = []

    def search_products(
        self,
        query: str | None = None,
        *,
        category: str | None = None,
        max_price: Decimal | float | int | None = None,
        in_stock_only: bool = False,
        limit: int = 10,
    ) -> list[ProductResponse]:
        self.calls.append(
            {
                "query": query,
                "category": category,
                "max_price": max_price,
                "in_stock_only": in_stock_only,
                "limit": limit,
            }
        )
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
        self.status_calls: list[dict[str, Any]] = []
        self.list_calls: list[dict[str, Any]] = []

    def get_order_status(
        self,
        *,
        order_number: str,
        customer_id: str,
        reference_time: datetime | None = None,
    ) -> OrderResponse | None:
        self.status_calls.append(
            {
                "order_number": order_number,
                "customer_id": customer_id,
                "reference_time": reference_time,
            }
        )
        return self._order

    def get_customer_orders(
        self,
        customer_id: str,
        *,
        limit: int = 5,
        reference_time: datetime | None = None,
    ) -> list[OrderResponse]:
        self.list_calls.append(
            {"customer_id": customer_id, "limit": limit, "reference_time": reference_time}
        )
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


class _ScriptedClassifier:
    """Callable helper wrapped in RunnableLambda that records router inputs."""

    def __init__(self, handler: Callable[[Any], Any]) -> None:
        self._handler = handler
        self.calls: list[Any] = []

    def as_runnable(self) -> Runnable[LanguageModelInput, Any]:
        def _invoke(messages: Any) -> Any:
            self.calls.append(messages)
            return self._handler(messages)

        return RunnableLambda(_invoke)


class _ScriptedAgent:
    """Callable helper wrapped in RunnableLambda that records agent inputs."""

    def __init__(self, handler: Callable[[list[BaseMessage]], BaseMessage]) -> None:
        self._handler = handler
        self.calls: list[list[BaseMessage]] = []

    def as_runnable(self) -> Runnable[LanguageModelInput, BaseMessage]:
        def _invoke(messages: Any) -> BaseMessage:
            msg_list = list(messages)
            self.calls.append(msg_list)
            return self._handler(msg_list)

        return RunnableLambda(_invoke)


class _FakeChatModel(BaseChatModel):
    """Offline BaseChatModel supporting structured output, tool binding, and failure injection."""

    model_label: str = "fake"
    structured_handler: Callable[[Any], Any] | None = None
    tool_handler: Callable[[Any], BaseMessage] | None = None
    generate_handler: Callable[[list[BaseMessage]], BaseMessage] | None = None

    @property
    def _llm_type(self) -> str:
        return f"fake-{self.model_label}"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        _ = (stop, run_manager, kwargs)
        if self.generate_handler is None:
            raise RuntimeError(f"{self.model_label} generate failed")
        ai_msg = self.generate_handler(messages)
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])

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
        handler = self.tool_handler

        def _call(messages: Any) -> AIMessage:
            if handler is None:
                raise RuntimeError(f"{self.model_label} bind_tools failed")
            result = handler(messages)
            assert isinstance(result, AIMessage)
            return result

        return RunnableLambda(_call)


@dataclass(frozen=True)
class _FakeCheckpointTuple:
    checkpoint: Any


class _StubCheckpointer:
    def __init__(
        self,
        *,
        tuple_result: Any = None,
        error: Exception | None = None,
    ) -> None:
        self._tuple_result = tuple_result
        self._error = error
        self.configs: list[RunnableConfig] = []

    def get_tuple(self, config: RunnableConfig) -> Any:
        self.configs.append(config)
        if self._error is not None:
            raise self._error
        return self._tuple_result


class _StubGraph:
    def __init__(
        self,
        *,
        result: Any = None,
        error: Exception | None = None,
    ) -> None:
        self._result = result
        self._error = error
        self.invocations: list[tuple[Any, RunnableConfig | None]] = []

    def invoke(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any:
        _ = kwargs
        self.invocations.append((input, config))
        if self._error is not None:
            raise self._error
        return self._result


# ---------------------------------------------------------------------------
# 1. Public Exports, Schemas & Prompts
# ---------------------------------------------------------------------------


def test_app_ai_package_reexports_graph_public_symbols() -> None:
    expected = {
        "AgentState",
        "DEFAULT_GRAPH_RECURSION_LIMIT",
        "MAX_AGENT_TOOL_ITERATIONS",
        "build_chat_graph",
        "route_by_intent",
    }
    assert expected.issubset(set(ai_package.__all__))
    for name in expected:
        assert getattr(ai_package, name) is getattr(graph_module, name)


def test_chat_request_trims_fields_and_allows_multiline_message() -> None:
    req = ChatRequest(
        message="  Line 1\n\tLine 2  ",
        thread_id="  thread-42  ",
        customer_id="  cust-101  ",
    )

    assert req.message == "Line 1\n\tLine 2"
    assert req.thread_id == "thread-42"
    assert req.customer_id == "cust-101"

    with pytest.raises(ValidationError):
        req.message = "mutated"  # type: ignore[misc]


@pytest.mark.parametrize(
    "payload",
    [
        {"message": "", "thread_id": "t-1", "customer_id": "c-1"},
        {"message": "   \n\t  ", "thread_id": "t-1", "customer_id": "c-1"},
        {"message": "hello\x00world", "thread_id": "t-1", "customer_id": "c-1"},
        {
            "message": "x" * (MAX_CHAT_MESSAGE_LENGTH + 1),
            "thread_id": "t-1",
            "customer_id": "c-1",
        },
        {"message": "hi", "thread_id": "", "customer_id": "c-1"},
        {"message": "hi", "thread_id": "   ", "customer_id": "c-1"},
        {"message": "hi", "thread_id": "t\x071", "customer_id": "c-1"},
        {"message": "hi", "thread_id": "t\x7f1", "customer_id": "c-1"},
        {"message": "hi", "thread_id": "returns/42", "customer_id": "c-1"},
        {"message": "hi", "thread_id": "returns\\42", "customer_id": "c-1"},
        {"message": "hi", "thread_id": "thread?x=1", "customer_id": "c-1"},
        {"message": "hi", "thread_id": "thread#frag", "customer_id": "c-1"},
        {"message": "hi", "thread_id": "thread%2F42", "customer_id": "c-1"},
        {"message": "hi", "thread_id": ".", "customer_id": "c-1"},
        {"message": "hi", "thread_id": "..", "customer_id": "c-1"},
        {
            "message": "hi",
            "thread_id": "t" * (MAX_IDENTIFIER_LENGTH + 1),
            "customer_id": "c-1",
        },
        {"message": "hi", "thread_id": "t-1", "customer_id": ""},
        {"message": "hi", "thread_id": "t-1", "customer_id": "   "},
        {"message": "hi", "thread_id": "t-1", "customer_id": "cust\n1"},
        {
            "message": "hi",
            "thread_id": "t-1",
            "customer_id": "c" * (MAX_IDENTIFIER_LENGTH + 1),
        },
    ],
)
def test_chat_request_rejects_invalid_inputs(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ChatRequest.model_validate(payload)


def test_intent_classification_and_chat_response_normalization_and_immutability() -> None:
    classified = IntentClassification.model_validate({"intent": "  ORDER_SUPPORT  "})
    assert classified.intent is IntentType.ORDER_SUPPORT
    with pytest.raises(ValidationError):
        classified.intent = IntentType.POLICY_FAQ  # type: ignore[misc]

    response = ChatResponse.model_validate(
        {
            "thread_id": "  thread-9  ",
            "intent": "  CATALOG_QUERY ",
            "answer": "  Found 2 monitors.  ",
            "ticket_code": "   ",
            "sources": [
                " returns_policy.md ",
                "",
                "   ",
                "returns_policy.md",
                "warranty_policy.md",
            ],
        }
    )
    assert response.thread_id == "thread-9"
    assert response.intent is IntentType.CATALOG_QUERY
    assert response.answer == "Found 2 monitors."
    assert response.ticket_code is None
    assert response.sources == ["returns_policy.md", "warranty_policy.md"]

    with pytest.raises(ValidationError):
        response.answer = "mutated"  # type: ignore[misc]

    response_none_sources = ChatResponse.model_validate(
        {
            "thread_id": "thread-10",
            "intent": "policy_faq",
            "answer": "Policy text",
            "ticket_code": "  TCK-0042  ",
            "sources": None,
        }
    )
    assert response_none_sources.ticket_code == "TCK-0042"
    assert response_none_sources.sources == []


@pytest.mark.parametrize(
    "bad_fields",
    [
        {"thread_id": "returns/42"},
        {"thread_id": "returns\\42"},
        {"thread_id": "thread?q=1"},
        {"thread_id": "thread#frag"},
        {"thread_id": "thread%2F42"},
        {"thread_id": "."},
        {"thread_id": ".."},
        {"answer": "   "},
        {"ticket_code": 123},
        {"sources": "returns_policy.md"},
        {"sources": [123]},
        {"intent": "unknown_intent"},
    ],
)
def test_chat_response_rejects_invalid_fields(bad_fields: dict[str, Any]) -> None:
    payload: dict[str, Any] = {
        "thread_id": "thread-1",
        "intent": "policy_faq",
        "answer": "Valid answer",
    }
    payload.update(bad_fields)
    with pytest.raises(ValidationError):
        ChatResponse.model_validate(payload)


def test_validate_thread_id_and_schemas_enforce_url_safe_ids_compatible_with_history_route() -> (
    None
):
    for bad_id in ("returns/42", "returns\\42", "thread?x=1", "thread#frag", "a%2Fb", ".", ".."):
        with pytest.raises(ValueError, match="thread_id"):
            validate_chat_thread_id(bad_id)
        with pytest.raises(ValidationError):
            ChatRequest(message="Hello", thread_id=bad_id, customer_id="cust-url-safe")

    # Legacy read-side validation stays backward-compatible for existing persisted thread IDs.
    assert validate_thread_id("  legacy%thread  ") == "legacy%thread"

    saver = InMemorySaver()
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_ScriptedClassifier(
            lambda _msgs: IntentClassification(intent=IntentType.OUT_OF_SCOPE)
        ).as_runnable(),
        agent_model=_ScriptedAgent(lambda _msgs: AIMessage(content="ok")).as_runnable(),
    )
    chat_svc = ChatService(graph=graph, checkpointer=saver)
    history_svc = ConversationHistoryService(checkpointer=saver)

    # Seed a legacy thread ID containing '%' directly in the checkpointer for read compatibility.
    saver.put(
        RunnableConfig(configurable={"thread_id": "legacy%thread", "checkpoint_ns": ""}),
        {
            "v": 4,
            "id": "legacy-cp-1",
            "ts": "",
            "channel_values": {
                "messages": [
                    HumanMessage(content="Legacy turn"),
                    AIMessage(content=OUT_OF_SCOPE_FALLBACK_RESPONSE),
                ]
            },
            "channel_versions": {"messages": "1"},
            "versions_seen": {},
        },
        {},
        {"messages": "1"},
    )

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: chat_svc
    app.dependency_overrides[get_conversation_history_service] = lambda: history_svc

    with TestClient(app) as client:
        legacy_hist = client.get("/api/v1/threads/legacy%25thread/history")
        assert legacy_hist.status_code == 200
        assert legacy_hist.json() == [
            {"role": "user", "content": "Legacy turn"},
            {"role": "assistant", "content": OUT_OF_SCOPE_FALLBACK_RESPONSE},
        ]

        # Writing a new chat turn with a URL-unsafe thread_id is rejected with HTTP 422.
        bad_post = client.post(
            "/api/v1/chat",
            json={
                "message": "Hello",
                "thread_id": "legacy%thread",
                "customer_id": "cust-1",
            },
        )
        assert bad_post.status_code == 422

        for valid_id in ("thread-42", "alice@example.com", "thread_1.2"):
            assert validate_thread_id(f"  {valid_id}  ") == valid_id
            assert validate_chat_thread_id(f"  {valid_id}  ") == valid_id
            post_resp = client.post(
                "/api/v1/chat",
                json={
                    "message": "Hello outside scope",
                    "thread_id": valid_id,
                    "customer_id": "cust-url-safe",
                },
            )
            assert post_resp.status_code == 200
            assert post_resp.json()["thread_id"] == valid_id

            hist_resp = client.get(f"/api/v1/threads/{valid_id}/history")
            assert hist_resp.status_code == 200
            assert hist_resp.json() == [
                {"role": "user", "content": "Hello outside scope"},
                {"role": "assistant", "content": OUT_OF_SCOPE_FALLBACK_RESPONSE},
            ]


def test_prompts_render_untrusted_tags_and_preserve_rag_exports() -> None:
    # Existing RAG prompt exports remain intact.
    assert RAG_NO_CONTEXT_REFUSAL
    assert RAG_SYSTEM_PROMPT
    assert RAG_HUMAN_PROMPT
    assert RAG_PROMPT_TEMPLATE is not None
    rag_msgs = build_rag_messages(question="Return window?", context="[returns_policy.md] 30 days.")
    assert len(rag_msgs) == 2
    assert "RAG_PROMPT_TEMPLATE" in prompts_module.__all__

    # Router prompt without history omits <recent_conversation>.
    no_history = build_intent_router_messages(latest_question="  Where is my order?  ")
    assert len(no_history) == 2
    assert isinstance(no_history[0], SystemMessage)
    assert no_history[0].content == INTENT_ROUTER_SYSTEM_PROMPT
    assert isinstance(no_history[1], HumanMessage)
    assert "<recent_conversation>" not in str(no_history[1].content)
    assert "<latest_customer_message>\nWhere is my order?\n</latest_customer_message>" == str(
        no_history[1].content
    )

    # Router prompt with history includes both tags.
    with_history = build_intent_router_messages(
        latest_question="Yes, open a return ticket.",
        recent_history="User: Check order SR-2026-1001\nAssistant: Delivered 6 days ago.",
    )
    human_text = str(with_history[1].content)
    assert "<recent_conversation>" in human_text
    assert "SR-2026-1001" in human_text
    assert "<latest_customer_message>\nYes, open a return ticket.\n</latest_customer_message>" in (
        human_text
    )

    # Support agent system prompt appends distinct focus hints for known intents only.
    assert build_support_agent_system_prompt() == SUPPORT_AGENT_SYSTEM_PROMPT
    assert build_support_agent_system_prompt(intent="out_of_scope") == SUPPORT_AGENT_SYSTEM_PROMPT

    order_prompt = build_support_agent_system_prompt(intent="  ORDER_SUPPORT ")
    assert order_prompt.startswith(f"{SUPPORT_AGENT_SYSTEM_PROMPT}\n\n")
    order_suffix = order_prompt.removeprefix(f"{SUPPORT_AGENT_SYSTEM_PROMPT}\n\n")
    assert "Current request focus: order support." in order_suffix
    assert "Current request focus: product catalog inquiry." not in order_suffix

    catalog_prompt = build_support_agent_system_prompt(intent="catalog_query")
    assert catalog_prompt.startswith(f"{SUPPORT_AGENT_SYSTEM_PROMPT}\n\n")
    catalog_suffix = catalog_prompt.removeprefix(f"{SUPPORT_AGENT_SYSTEM_PROMPT}\n\n")
    assert "Current request focus: product catalog inquiry." in catalog_suffix
    assert "Current request focus: order support." not in catalog_suffix
    assert order_prompt != catalog_prompt


# ---------------------------------------------------------------------------
# 2. Intent Routing Across All 4 Intents (app/ai/graph.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_intent", "expected_node"),
    [
        ("policy_faq", "rag_answer"),
        ("  POLICY_FAQ ", "rag_answer"),
        ("order_support", "support_agent"),
        ("catalog_query", "support_agent"),
        ("out_of_scope", "fallback_response"),
        ("something_unexpected", "fallback_response"),
        ("", "fallback_response"),
    ],
)
def test_route_by_intent_maps_all_intents(raw_intent: str, expected_node: str) -> None:
    state: AgentState = {"intent": raw_intent}
    assert route_by_intent(state) == expected_node


def test_build_chat_graph_rejects_invalid_limits() -> None:
    for invalid in (0, -2, True, False):
        with pytest.raises(ValueError, match="max_tool_iterations"):
            build_chat_graph(
                rag_service=_FakeRAGService(),
                product_service=_FakeProductService(),
                order_service=_FakeOrderService(),
                ticket_service=_FakeTicketService(),
                max_tool_iterations=invalid,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="max_context_messages"):
            build_chat_graph(
                rag_service=_FakeRAGService(),
                product_service=_FakeProductService(),
                order_service=_FakeOrderService(),
                ticket_service=_FakeTicketService(),
                max_context_messages=invalid,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="max_context_chars"):
            build_chat_graph(
                rag_service=_FakeRAGService(),
                product_service=_FakeProductService(),
                order_service=_FakeOrderService(),
                ticket_service=_FakeTicketService(),
                max_context_chars=invalid,  # type: ignore[arg-type]
            )


def test_graph_policy_faq_routes_to_rag_answer_with_sources_and_ungrounded_refusal() -> None:
    chunk = _FakeChunk(
        content="Unopened items can be returned within 30 days.",
        chunk_metadata={"source": "returns_policy.md", "category": "returns"},
        similarity=0.91,
    )
    rag_service = _FakeRAGService(
        rag_response=_FakeRAGResponse(
            answer="You can return unopened items within 30 days [returns_policy.md].",
            sources=["returns_policy.md"],
            retrieved_chunks=[chunk],
            is_grounded=True,
        )
    )
    agent = _ScriptedAgent(lambda _msgs: AIMessage(content="should not be called"))
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.POLICY_FAQ)
    )

    graph = build_chat_graph(
        rag_service=rag_service,
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=InMemorySaver(),
        intent_classifier=classifier.as_runnable(),
        agent_model=agent.as_runnable(),
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="What is your return policy?")]},
        config=RunnableConfig(configurable={"thread_id": "t-policy", "customer_id": "cust-1"}),
    )

    assert result["intent"] == "policy_faq"
    assert result["final_response"] == (
        "You can return unopened items within 30 days [returns_policy.md]."
    )
    assert result["sources"] == ["returns_policy.md"]
    assert result["ticket_code"] is None
    assert result["retrieved_docs"] == [
        {
            "content": "Unopened items can be returned within 30 days.",
            "metadata": {"source": "returns_policy.md", "category": "returns"},
            "similarity": 0.91,
        }
    ]
    assert len(rag_service.answer_calls) == 1
    assert rag_service.answer_calls[0]["query"] == "What is your return policy?"
    assert agent.calls == []
    assert isinstance(result["messages"][-1], AIMessage)
    assert not result["messages"][-1].tool_calls
    assert result["messages"][-1].content == result["final_response"]

    # Ungrounded 0-chunk case returns RAG_NO_CONTEXT_REFUSAL and empty sources.
    empty_rag = _FakeRAGService()
    graph_empty = build_chat_graph(
        rag_service=empty_rag,
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        intent_classifier=classifier.as_runnable(),
        agent_model=agent.as_runnable(),
    )
    empty_result = graph_empty.invoke(
        {"messages": [HumanMessage(content="Do you have a policy for mars deliveries?")]},
        config=RunnableConfig(configurable={"thread_id": "t-empty", "customer_id": "cust-1"}),
    )
    assert empty_result["intent"] == "policy_faq"
    assert empty_result["final_response"] == RAG_NO_CONTEXT_REFUSAL
    assert empty_result["sources"] == []
    assert empty_result["retrieved_docs"] == []
    assert empty_result["ticket_code"] is None


def test_graph_rag_answer_preserves_standalone_guardrail_and_real_rag_contract() -> None:
    class _FixedEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            _ = text
            return [1.0, 0.0, 0.0]

    class _StubKnowledgeRepository:
        def __init__(self, chunks: Sequence[RetrievedChunk]) -> None:
            self._chunks = list(chunks)
            self.queries: list[tuple[list[float], int, float]] = []

        def search_similar(
            self,
            query_embedding: Sequence[float],
            *,
            top_k: int = 4,
            similarity_threshold: float = 0.0,
            expected_space: Any = None,
        ) -> list[RetrievedChunk]:
            _ = expected_space
            self.queries.append((list(query_embedding), top_k, similarity_threshold))
            return list(self._chunks)

    # Part 1: Multi-turn policy_faq passes the latest question standalone to rag_service.answer
    # without concatenating prior-turn history, preserving the similarity-threshold refusal
    # guardrail when an ungrounded Turn-2 question follows a grounded Turn-1 policy discussion.
    saver = InMemorySaver()
    returns_chunk = _FakeChunk(
        content="Unopened electronics may be returned within 30 days.",
        chunk_metadata={"source": "returns_policy.md"},
        similarity=0.92,
    )

    class _GuardrailRAGService(_FakeRAGService):
        def answer(
            self,
            query: str,
            *,
            top_k: int | None = None,
            similarity_threshold: float | None = None,
            config: RunnableConfig | None = None,
        ) -> _FakeRAGResponse:
            self.answer_calls.append(
                {
                    "query": query,
                    "top_k": top_k,
                    "similarity_threshold": similarity_threshold,
                    "config": config,
                }
            )
            if "return" in query.lower():
                return _FakeRAGResponse(
                    answer="You may return unopened items within 30 days.",
                    sources=["returns_policy.md"],
                    retrieved_chunks=[returns_chunk],
                    is_grounded=True,
                )
            return _FakeRAGResponse(
                answer=RAG_NO_CONTEXT_REFUSAL,
                sources=[],
                retrieved_chunks=[],
                is_grounded=False,
            )

    fake_rag = _GuardrailRAGService()
    graph = build_chat_graph(
        rag_service=fake_rag,
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_ScriptedClassifier(
            lambda _msgs: IntentClassification(intent=IntentType.POLICY_FAQ)
        ).as_runnable(),
        agent_model=_ScriptedAgent(lambda _msgs: AIMessage(content="unused")).as_runnable(),
    )
    cfg = RunnableConfig(configurable={"thread_id": "t-rag-mt", "customer_id": "cust-1"})

    turn1 = graph.invoke(
        {"messages": [HumanMessage(content="What is your return policy?")]},
        config=cfg,
    )
    assert turn1["sources"] == ["returns_policy.md"]

    turn2 = graph.invoke(
        {"messages": [HumanMessage(content="Do you offer student discounts?")]},
        config=cfg,
    )
    assert turn2["intent"] == "policy_faq"
    assert turn2["final_response"] == RAG_NO_CONTEXT_REFUSAL
    assert turn2["sources"] == []
    assert turn2["retrieved_docs"] == []
    assert len(fake_rag.answer_calls) == 2
    assert fake_rag.answer_calls[0]["query"] == "What is your return policy?"
    assert fake_rag.answer_calls[1]["query"] == "Do you offer student discounts?"
    assert fake_rag.answer_calls[1]["config"] is not None

    # Part 2: Verify compatibility with the concrete production RAGService contract.
    captured_rag_configs: list[RunnableConfig | None] = []

    def _rag_llm(messages: Any, config: RunnableConfig | None = None) -> AIMessage:
        _ = messages
        captured_rag_configs.append(config)
        return AIMessage(
            content="The VoltCore 20K PowerBank has a 24-month warranty "
            "[manual_voltcore_powerbank_20k.pdf (page 3)]."
        )

    repo = _StubKnowledgeRepository(
        chunks=[
            RetrievedChunk(
                chunk_id=1,
                content_hash="hash-1",
                content="The VoltCore 20K PowerBank carries a 24-month warranty.",
                chunk_metadata={
                    "source": "manual_voltcore_powerbank_20k.pdf",
                    "category": "manual",
                    "page": 3,
                },
                distance=0.06,
                similarity=0.94,
            )
        ]
    )
    real_rag = RAGService(
        repository=repo,  # type: ignore[arg-type]
        embeddings_model=_FixedEmbeddings(),
        chat_model=RunnableLambda(_rag_llm),
        app_settings=Settings(
            _env_file=None,  # type: ignore[call-arg]
            embedding_model="text-embedding-3-small",
            embedding_dim=3,
            similarity_threshold=0.5,
        ),
    )
    real_rag_graph = build_chat_graph(
        rag_service=real_rag,
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        intent_classifier=_ScriptedClassifier(
            lambda _msgs: IntentClassification(intent=IntentType.POLICY_FAQ)
        ).as_runnable(),
        agent_model=_ScriptedAgent(lambda _msgs: AIMessage(content="unused")).as_runnable(),
    )
    real_res = real_rag_graph.invoke(
        {"messages": [HumanMessage(content="VoltCore 20K warranty length?")]},
        config=RunnableConfig(configurable={"thread_id": "t-real-rag", "customer_id": "cust-1"}),
    )
    assert real_res["intent"] == "policy_faq"
    assert real_res["sources"] == ["manual_voltcore_powerbank_20k.pdf (page 3)"]
    assert real_res["retrieved_docs"] == [
        {
            "content": "The VoltCore 20K PowerBank carries a 24-month warranty.",
            "metadata": {
                "source": "manual_voltcore_powerbank_20k.pdf",
                "category": "manual",
                "page": 3,
            },
            "similarity": 0.94,
        }
    ]
    assert len(captured_rag_configs) == 1
    assert captured_rag_configs[0] is not None


def test_graph_catalog_query_runs_product_and_kb_tools_and_collects_sources() -> None:
    kb_chunk = _FakeChunk(
        content="UltraView 27 includes a 24-month dead-pixel warranty.",
        chunk_metadata={"source": "warranty_policy.md", "category": "warranty"},
        similarity=0.88,
    )
    rag_service = _FakeRAGService(chunks=[kb_chunk])
    product_service = _FakeProductService(products=[_make_product()])
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.CATALOG_QUERY)
    )

    def _agent_handler(messages: list[BaseMessage]) -> AIMessage:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        if not tool_msgs:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_products",
                        "args": {"category": "monitors", "max_price": 500, "in_stock_only": True},
                        "id": "call_prod_1",
                        "type": "tool_call",
                    },
                    {
                        "name": "search_knowledge_base",
                        "args": {"query": "UltraView 27 monitor warranty"},
                        "id": "call_kb_1",
                        "type": "tool_call",
                    },
                ],
            )
        return AIMessage(
            content=(
                "The UltraView 27 4K Monitor is $449.99 (12 in stock) and includes a "
                "24-month warranty [warranty_policy.md]."
            )
        )

    agent = _ScriptedAgent(_agent_handler)
    graph = build_chat_graph(
        rag_service=rag_service,
        product_service=product_service,
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=InMemorySaver(),
        intent_classifier=classifier.as_runnable(),
        agent_model=agent.as_runnable(),
    )

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="Show in-stock monitors under $500 and warranty info.")
            ]
        },
        config=RunnableConfig(configurable={"thread_id": "t-cat", "customer_id": "cust-1"}),
    )

    assert result["intent"] == "catalog_query"
    assert "UltraView 27 4K Monitor" in result["final_response"]
    assert result["ticket_code"] is None
    assert result["sources"] == ["warranty_policy.md"]
    assert len(result["retrieved_docs"]) == 1
    assert result["retrieved_docs"][0]["metadata"]["source"] == "warranty_policy.md"
    assert len(product_service.calls) == 1
    assert product_service.calls[0]["category"] == "monitors"
    assert len(rag_service.retrieve_calls) == 1
    assert rag_service.answer_calls == []


def test_graph_order_support_creates_ticket_and_enforces_trusted_configurable_customer_id() -> None:
    order_service = _FakeOrderService(order=_make_order(customer_id="cust-101"))
    ticket_service = _FakeTicketService(ticket_code="TCK-0001")
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.ORDER_SUPPORT)
    )

    def _agent_handler(messages: list[BaseMessage]) -> AIMessage:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        if len(tool_msgs) == 0:
            # Simulate LLM attempting to pass an injected customer_id in tool args.
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_order_status",
                        "args": {
                            "order_number": "SR-2026-1001",
                            "customer_id": "attacker-override",
                        },
                        "id": "call_order_1",
                        "type": "tool_call",
                    }
                ],
            )
        if len(tool_msgs) == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {
                            "category": "return",
                            "order_number": "SR-2026-1001",
                            "summary": "Customer wants to return headphones.",
                            "customer_id": "attacker-override",
                        },
                        "id": "call_ticket_1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="I have opened return ticket TCK-0001 for order SR-2026-1001.")

    agent = _ScriptedAgent(_agent_handler)
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=order_service,
        ticket_service=ticket_service,
        checkpointer=InMemorySaver(),
        intent_classifier=classifier.as_runnable(),
        agent_model=agent.as_runnable(),
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="Please start a return for order SR-2026-1001.")]},
        config=RunnableConfig(configurable={"thread_id": "t-ord-1", "customer_id": "cust-101"}),
    )

    assert result["intent"] == "order_support"
    assert result["ticket_code"] == "TCK-0001"
    assert result["sources"] == []
    assert "TCK-0001" in result["final_response"]

    # Trusted configurable customer_id and thread_id overrode prompt-injected LLM tool args.
    assert len(order_service.status_calls) == 1
    assert order_service.status_calls[0]["customer_id"] == "cust-101"
    assert len(ticket_service.calls) == 1
    assert ticket_service.calls[0]["customer_id"] == "cust-101"
    assert ticket_service.calls[0]["thread_id"] == "t-ord-1"
    assert ticket_service.calls[0]["order_number"] == "SR-2026-1001"


def test_graph_out_of_scope_routes_to_fallback_without_calling_rag_or_agent() -> None:
    rag_service = _FakeRAGService()
    agent = _ScriptedAgent(lambda _msgs: AIMessage(content="should not run"))
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.OUT_OF_SCOPE)
    )

    graph = build_chat_graph(
        rag_service=rag_service,
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=InMemorySaver(),
        intent_classifier=classifier.as_runnable(),
        agent_model=agent.as_runnable(),
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="How do I cook pasta?")]},
        config=RunnableConfig(configurable={"thread_id": "t-oos", "customer_id": "cust-1"}),
    )

    assert result["intent"] == "out_of_scope"
    assert result["final_response"] == OUT_OF_SCOPE_FALLBACK_RESPONSE
    assert result["ticket_code"] is None
    assert result["sources"] == []
    assert result["retrieved_docs"] == []
    assert rag_service.answer_calls == []
    assert rag_service.retrieve_calls == []
    assert agent.calls == []
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content == OUT_OF_SCOPE_FALLBACK_RESPONSE


@pytest.mark.parametrize(
    ("raw_payload", "expected_intent"),
    [
        ({"intent": "policy_faq"}, "policy_faq"),
        ("OUT_OF_SCOPE", "out_of_scope"),
    ],
)
def test_graph_accepts_mapping_and_string_intent_classifier_outputs(
    raw_payload: Any,
    expected_intent: str,
) -> None:
    classifier = _ScriptedClassifier(lambda _msgs: raw_payload)
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(lambda _msgs: AIMessage(content="ok")).as_runnable(),
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="Test payload")]},
        config=RunnableConfig(configurable={"thread_id": "t-parse", "customer_id": "cust-1"}),
    )
    assert result["intent"] == expected_intent


def test_graph_accepts_custom_basemodel_and_rejects_unsupported_classifier_payload() -> None:
    class _CustomIntentModel(BaseModel):
        intent: str

    good_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        intent_classifier=_ScriptedClassifier(
            lambda _msgs: _CustomIntentModel(intent="out_of_scope")
        ).as_runnable(),
        agent_model=_ScriptedAgent(lambda _msgs: AIMessage(content="ok")).as_runnable(),
    )
    res = good_graph.invoke({"messages": [HumanMessage(content="Hello")]})
    assert res["intent"] == "out_of_scope"

    bad_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        intent_classifier=_ScriptedClassifier(lambda _msgs: 12345).as_runnable(),
        agent_model=_ScriptedAgent(lambda _msgs: AIMessage(content="ok")).as_runnable(),
    )
    with pytest.raises(ValueError, match="unsupported payload"):
        bad_graph.invoke({"messages": [HumanMessage(content="Hello")]})


# ---------------------------------------------------------------------------
# 3. Authoritative Tool Artifact Extraction & Multi-Turn State Isolation
# ---------------------------------------------------------------------------


def test_extract_turn_tool_artifacts_ignores_hallucinations_errors_and_prior_turns() -> None:
    messages: list[AnyMessage] = [
        HumanMessage(content="Turn 1"),
        ToolMessage(
            content=json.dumps({"status": "ok", "ticket_code": "TCK-OLD", "sources": ["old.md"]}),
            tool_call_id="old_1",
        ),
        AIMessage(content="Opened TCK-OLD"),
        HumanMessage(content="Turn 2"),
        ToolMessage(
            content=json.dumps({"status": "error", "ticket_code": "TCK-ERR", "sources": ["e.md"]}),
            tool_call_id="err_1",
        ),
        ToolMessage(
            content=json.dumps({"status": "empty", "sources": ["empty.md"]}),
            tool_call_id="empty_1",
        ),
        ToolMessage(content="not-json", tool_call_id="bad_json"),
        AIMessage(content="I fabricated TCK-9999 in prose!"),
    ]

    ticket_code, sources, retrieved_docs = extract_turn_tool_artifacts(messages)
    assert ticket_code is None
    assert sources == []
    assert retrieved_docs == []


def test_hallucinated_ticket_code_and_failed_ticket_tool_do_not_populate_ticket_code() -> None:
    ticket_service = _FakeTicketService(error=RuntimeError("database unavailable"))
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.ORDER_SUPPORT)
    )

    def _agent_handler(messages: list[BaseMessage]) -> AIMessage:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        if not tool_msgs:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {"category": "return", "summary": "Return request"},
                        "id": "call_fail_tck",
                        "type": "tool_call",
                    }
                ],
            )
        # Model hallucinates a ticket code even though the tool returned status="error".
        return AIMessage(content="Sure, your ticket code is TCK-9999.")

    saver = InMemorySaver()
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_agent_handler).as_runnable(),
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="Open a return ticket please.")]},
        config=RunnableConfig(configurable={"thread_id": "t-halluc", "customer_id": "cust-1"}),
    )

    assert result["ticket_code"] is None
    assert result["sources"] == []
    assert result["final_response"] == TICKET_CREATION_FAILURE_RESPONSE
    assert "TCK-9999" not in result["final_response"]
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content == TICKET_CREATION_FAILURE_RESPONSE

    history = ConversationHistoryService(checkpointer=saver).get_thread_history("t-halluc")
    assert [m.content for m in history] == [
        "Open a return ticket please.",
        TICKET_CREATION_FAILURE_RESPONSE,
    ]


def test_graph_deterministic_ticket_outcomes_and_customer_code_preservation() -> None:
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.ORDER_SUPPORT)
    )

    # Case 1: Model mentions a fabricated code without calling create_support_ticket ->
    # authoritative ticket_code remains None (per plan Test Case 3).
    uncalled_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(
            lambda _msgs: AIMessage(content="Please contact support if needed (ref TCK-8888).")
        ).as_runnable(),
    )
    uncalled_res = uncalled_graph.invoke(
        {"messages": [HumanMessage(content="Can you check my return options?")]},
        config=RunnableConfig(configurable={"thread_id": "t-gate-1", "customer_id": "cust-1"}),
    )
    assert uncalled_res["ticket_code"] is None

    # Case 2: Customer asks about an existing ticket (e.g. TCK-0042) on a new thread without
    # creating a ticket -> helpful reply is preserved intact (never clobbered with failure text).
    existing_tck_reply = (
        "For ticket TCK-0042, you can reply directly to the confirmation email with your photos."
    )
    existing_tck_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(
            lambda _msgs: AIMessage(content=existing_tck_reply)
        ).as_runnable(),
    )
    existing_res = existing_tck_graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="I have ticket TCK-0042 from yesterday — how do I attach photos?"
                )
            ]
        },
        config=RunnableConfig(configurable={"thread_id": "t-gate-existing", "customer_id": "c-1"}),
    )
    assert existing_res["ticket_code"] is None
    assert existing_res["final_response"] == existing_tck_reply
    assert existing_res["messages"][-1].content == existing_tck_reply

    # Case 3: Verified ticket reply with order details and a polite follow-up question preserves
    # both the order number and the question intact.
    polite_reply = (
        "I have opened return ticket TCK-0001 for order SR-2026-1001. "
        "Do you have any questions about this ticket?"
    )

    def _polite_agent(messages: list[BaseMessage]) -> AIMessage:
        if not any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {"category": "return", "summary": "Return SR-2026-1001"},
                        "id": "call_polite",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content=polite_reply)

    polite_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(ticket_code="TCK-0001"),
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_polite_agent).as_runnable(),
    )
    polite_res = polite_graph.invoke(
        {"messages": [HumanMessage(content="Open a return ticket for SR-2026-1001.")]},
        config=RunnableConfig(configurable={"thread_id": "t-gate-polite", "customer_id": "c-1"}),
    )
    assert polite_res["ticket_code"] == "TCK-0001"
    assert polite_res["final_response"] == polite_reply
    assert polite_res["messages"][-1].content == polite_reply

    # Case 4: Tool succeeds with TCK-0001, but model outputs a mismatched code TCK-9999 ->
    # replaced with clean confirmation of TCK-0001; if model omits the code entirely, appends
    # confirmation while preserving explanation.
    def _mismatch_agent(messages: list[BaseMessage]) -> AIMessage:
        if not any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {"category": "return", "summary": "Return request"},
                        "id": "call_mismatch",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Created ticket TCK-9999 for you.")

    mismatch_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(ticket_code="TCK-0001"),
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_mismatch_agent).as_runnable(),
    )
    mismatch_res = mismatch_graph.invoke(
        {"messages": [HumanMessage(content="Open a return ticket.")]},
        config=RunnableConfig(configurable={"thread_id": "t-gate-2", "customer_id": "cust-1"}),
    )
    assert mismatch_res["ticket_code"] == "TCK-0001"
    assert mismatch_res["final_response"] == "Your support ticket TCK-0001 has been created."
    assert mismatch_res["messages"][-1].content == "Your support ticket TCK-0001 has been created."

    def _omitted_code_agent(messages: list[BaseMessage]) -> AIMessage:
        if not any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {"category": "return", "summary": "Return request"},
                        "id": "call_omit",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Your order SR-2026-1001 qualifies for a return.")

    omitted_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(ticket_code="TCK-0001"),
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_omitted_code_agent).as_runnable(),
    )
    omitted_res = omitted_graph.invoke(
        {"messages": [HumanMessage(content="Open a return ticket.")]},
        config=RunnableConfig(configurable={"thread_id": "t-gate-omit", "customer_id": "cust-1"}),
    )
    assert omitted_res["ticket_code"] == "TCK-0001"
    assert omitted_res["final_response"] == (
        "Your order SR-2026-1001 qualifies for a return.\n\n"
        "Your support ticket TCK-0001 has been created."
    )

    # Case 5: Synthesis-cap path after failed create_support_ticket returns failure response.
    cap_calls = 0

    def _cap_agent(_messages: list[BaseMessage]) -> AIMessage:
        nonlocal cap_calls
        cap_calls += 1
        if cap_calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {"category": "return", "summary": "Return request"},
                        "id": "call_cap_fail",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Confirmed: ticket TCK-7777 is open.")

    cap_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(error=RuntimeError("db failure")),
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_cap_agent).as_runnable(),
        max_tool_iterations=1,
    )
    cap_res = cap_graph.invoke(
        {"messages": [HumanMessage(content="Open a return ticket.")]},
        config=RunnableConfig(configurable={"thread_id": "t-gate-3", "customer_id": "cust-1"}),
    )
    assert cap_res["ticket_code"] is None
    assert cap_res["final_response"] == TICKET_CREATION_FAILURE_RESPONSE
    assert cap_res["messages"][-1].content == TICKET_CREATION_FAILURE_RESPONSE

    # Case 6: Follow-up turn referencing prior-turn ticket code resets ticket_code=None.
    saver = InMemorySaver()
    prior_turn = 0

    def _prior_code_agent(messages: list[BaseMessage]) -> AIMessage:
        nonlocal prior_turn
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        current_tools = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if prior_turn == 0:
            if not current_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "create_support_ticket",
                            "args": {"category": "return", "summary": "Return request"},
                            "id": "call_prior_1",
                            "type": "tool_call",
                        }
                    ],
                )
            prior_turn = 1
            return AIMessage(content="Opened return ticket TCK-0001.")
        return AIMessage(content="Your previously opened ticket TCK-0001 is still open.")

    prior_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(ticket_code="TCK-0001"),
        checkpointer=saver,
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_prior_code_agent).as_runnable(),
    )
    cfg = RunnableConfig(configurable={"thread_id": "t-gate-4", "customer_id": "cust-1"})
    t1 = prior_graph.invoke(
        {"messages": [HumanMessage(content="Create return ticket")]}, config=cfg
    )
    t2 = prior_graph.invoke(
        {"messages": [HumanMessage(content="What was my ticket code again?")]}, config=cfg
    )
    assert t1["ticket_code"] == "TCK-0001"
    assert t2["ticket_code"] is None
    assert t2["final_response"] == "Your previously opened ticket TCK-0001 is still open."


def test_ticket_code_extraction_requires_create_support_ticket_tool() -> None:
    # Non-ticket tools emitting top-level ticket_code must NEVER populate ticket_code.
    non_ticket_messages: list[AnyMessage] = [
        HumanMessage(content="Search monitors"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_products",
                    "args": {"query": "monitor"},
                    "id": "call_prod_spoof",
                    "type": "tool_call",
                },
                {
                    "name": "search_products",
                    "args": {"query": "monitor2"},
                    "id": "call_prod_rename",
                    "type": "tool_call",
                },
            ],
        ),
        ToolMessage(
            content=json.dumps({"status": "ok", "ticket_code": "TCK-SPOOF-1", "products": []}),
            name="search_products",
            tool_call_id="call_prod_spoof",
        ),
        # Spoofed ToolMessage.name disagreeing with AIMessage.tool_calls name is also rejected.
        ToolMessage(
            content=json.dumps({"status": "ok", "ticket_code": "TCK-SPOOF-2"}),
            name="create_support_ticket",
            tool_call_id="call_prod_rename",
        ),
    ]
    ticket_code, sources, docs = extract_turn_tool_artifacts(non_ticket_messages)
    assert ticket_code is None
    assert sources == []
    assert docs == []

    # Legitimate create_support_ticket tool output IS extracted.
    legit_messages: list[AnyMessage] = [
        HumanMessage(content="Open a return ticket"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "create_support_ticket",
                    "args": {"category": "return", "summary": "Broken item"},
                    "id": "call_legit_tck",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content=json.dumps({"status": "ok", "ticket_code": "TCK-0042"}),
            name="create_support_ticket",
            tool_call_id="call_legit_tck",
        ),
    ]
    legit_code, _, _ = extract_turn_tool_artifacts(legit_messages)
    assert legit_code == "TCK-0042"

    # End-to-end graph check: product specs containing ticket_code never count as a verified ticket.
    spec_product = ProductResponse(
        id=2,
        sku="MON-SPEC-01",
        name="SpecMonitor",
        category="monitors",
        price=Decimal("299.99"),
        stock_qty=5,
        in_stock=True,
        warranty_months=12,
        specs={"ticket_code": "TCK-SPEC"},
    )
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.CATALOG_QUERY)
    )

    def _spec_agent(messages: list[BaseMessage]) -> AIMessage:
        if not any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_products",
                        "args": {"query": "SpecMonitor"},
                        "id": "call_spec_prod",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Created ticket TCK-SPEC from specs.")

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(products=[spec_product]),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_spec_agent).as_runnable(),
    )
    res = graph.invoke(
        {"messages": [HumanMessage(content="Tell me about SpecMonitor")]},
        config=RunnableConfig(configurable={"thread_id": "t-spec-spoof", "customer_id": "c-1"}),
    )
    assert res["ticket_code"] is None
    assert res["final_response"] == "Created ticket TCK-SPEC from specs."


def test_graph_confirms_verified_ticket_when_agent_returns_blank_text() -> None:
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.ORDER_SUPPORT)
    )

    # Case 1: Normal agent turn returns blank text after create_support_ticket succeeds.
    normal_saver = InMemorySaver()

    def _blank_after_ticket_agent(messages: list[BaseMessage]) -> AIMessage:
        if not any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {"category": "return", "summary": "Return request"},
                        "id": "call_blank_1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="   ")

    normal_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(ticket_code="TCK-0001"),
        checkpointer=normal_saver,
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_blank_after_ticket_agent).as_runnable(),
    )
    normal_res = normal_graph.invoke(
        {"messages": [HumanMessage(content="Open a return ticket.")]},
        config=RunnableConfig(configurable={"thread_id": "t-blank-tck-1", "customer_id": "c-1"}),
    )
    assert normal_res["ticket_code"] == "TCK-0001"
    assert normal_res["final_response"] == "Your support ticket TCK-0001 has been created."
    assert normal_res["messages"][-1].content == "Your support ticket TCK-0001 has been created."
    normal_history = ConversationHistoryService(checkpointer=normal_saver).get_thread_history(
        "t-blank-tck-1"
    )
    assert [m.content for m in normal_history] == [
        "Open a return ticket.",
        "Your support ticket TCK-0001 has been created.",
    ]

    # Case 2: Synthesis-cap round (max_tool_iterations=1) returns blank text after ticket creation.
    cap_saver = InMemorySaver()
    cap_calls = 0

    def _blank_synthesis_agent(_messages: list[BaseMessage]) -> AIMessage:
        nonlocal cap_calls
        cap_calls += 1
        if cap_calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {"category": "return", "summary": "Return request"},
                        "id": "call_blank_cap_1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="")

    cap_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(ticket_code="TCK-0002"),
        checkpointer=cap_saver,
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_blank_synthesis_agent).as_runnable(),
        max_tool_iterations=1,
    )
    cap_res = cap_graph.invoke(
        {"messages": [HumanMessage(content="Open a return ticket.")]},
        config=RunnableConfig(configurable={"thread_id": "t-blank-tck-2", "customer_id": "c-1"}),
    )
    assert cap_res["ticket_code"] == "TCK-0002"
    assert cap_res["final_response"] == "Your support ticket TCK-0002 has been created."
    assert cap_res["messages"][-1].content == "Your support ticket TCK-0002 has been created."
    cap_history = ConversationHistoryService(checkpointer=cap_saver).get_thread_history(
        "t-blank-tck-2"
    )
    assert [m.content for m in cap_history] == [
        "Open a return ticket.",
        "Your support ticket TCK-0002 has been created.",
    ]


def test_graph_short_circuits_duplicate_create_support_ticket_calls_within_same_turn() -> None:
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.ORDER_SUPPORT)
    )

    class _SequentialTicketService:
        def __init__(self, *, fail_first: bool = False) -> None:
            self._fail_first = fail_first
            self._created = 0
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
            if self._fail_first and len(self.calls) == 1:
                raise RuntimeError("transient ticket storage error")
            self._created += 1
            return TicketResponse(
                id=self._created,
                ticket_code=f"TCK-{self._created:04d}",
                thread_id=thread_id,
                customer_id=customer_id,
                order_number=order_number,
                category=str(category),
                summary=summary,
                status="open",
                created_at=datetime(2026, 12, 16, 12, 0, tzinfo=UTC),
            )

    # Case 1: Two create_support_ticket calls in a single batch + an interleaved search_products.
    batch_ticket_svc = _SequentialTicketService()
    batch_product_svc = _FakeProductService(products=[_make_product()])

    def _batch_dup_agent(messages: list[BaseMessage]) -> AIMessage:
        if not any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {"category": "return", "summary": "First return call"},
                        "id": "call_batch_t1",
                        "type": "tool_call",
                    },
                    {
                        "name": "search_products",
                        "args": {"category": "monitors"},
                        "id": "call_batch_prod",
                        "type": "tool_call",
                    },
                    {
                        "name": "create_support_ticket",
                        "args": {"category": "return", "summary": "Duplicate return call"},
                        "id": "call_batch_t2",
                        "type": "tool_call",
                    },
                ],
            )
        return AIMessage(content="Opened return ticket TCK-0001.")

    batch_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=batch_product_svc,
        order_service=_FakeOrderService(),
        ticket_service=batch_ticket_svc,
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_batch_dup_agent).as_runnable(),
    )
    batch_res = batch_graph.invoke(
        {"messages": [HumanMessage(content="Open a return ticket and check monitors.")]},
        config=RunnableConfig(configurable={"thread_id": "t-dup-batch", "customer_id": "c-1"}),
    )
    assert len(batch_ticket_svc.calls) == 1
    assert len(batch_product_svc.calls) == 1
    assert batch_res["ticket_code"] == "TCK-0001"
    batch_tool_msgs = {
        m.tool_call_id: json.loads(str(m.content))
        for m in batch_res["messages"]
        if isinstance(m, ToolMessage)
    }
    assert set(batch_tool_msgs) == {"call_batch_t1", "call_batch_prod", "call_batch_t2"}
    assert batch_tool_msgs["call_batch_t2"]["status"] == "ok"
    assert batch_tool_msgs["call_batch_t2"]["ticket_code"] == "TCK-0001"
    assert batch_tool_msgs["call_batch_t2"]["duplicate"] is True

    # Case 2: Second create_support_ticket in a later round of the SAME turn is short-circuited;
    # a brand-new turn on the same thread is allowed to create a second ticket (TCK-0002).
    round_saver = InMemorySaver()
    round_ticket_svc = _SequentialTicketService()

    def _multi_round_dup_agent(messages: list[BaseMessage]) -> AIMessage:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        current_tools = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        question = str(messages[last_human].content)
        if "first turn" in question:
            if len(current_tools) == 0:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "create_support_ticket",
                            "args": {"category": "return", "summary": "Round 1 ticket"},
                            "id": "call_r1",
                            "type": "tool_call",
                        }
                    ],
                )
            if len(current_tools) == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "create_support_ticket",
                            "args": {"category": "return", "summary": "Round 2 duplicate"},
                            "id": "call_r2",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(content="Your ticket TCK-0001 is open.")
        if len(current_tools) == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {"category": "warranty", "summary": "Second turn new issue"},
                        "id": "call_turn2",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Opened new warranty ticket TCK-0002.")

    round_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=round_ticket_svc,
        checkpointer=round_saver,
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_multi_round_dup_agent).as_runnable(),
    )
    cfg = RunnableConfig(configurable={"thread_id": "t-dup-rounds", "customer_id": "c-1"})
    turn1_res = round_graph.invoke(
        {"messages": [HumanMessage(content="Handle first turn return.")]},
        config=cfg,
    )
    assert len(round_ticket_svc.calls) == 1
    assert turn1_res["ticket_code"] == "TCK-0001"
    r2_msg = next(
        m
        for m in turn1_res["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "call_r2"
    )
    assert json.loads(str(r2_msg.content))["duplicate"] is True

    turn2_res = round_graph.invoke(
        {"messages": [HumanMessage(content="Now open a warranty ticket on second turn.")]},
        config=cfg,
    )
    assert len(round_ticket_svc.calls) == 2
    assert turn2_res["ticket_code"] == "TCK-0002"

    # Case 3: A failed first create_support_ticket in a turn does NOT block a successful retry.
    retry_ticket_svc = _SequentialTicketService(fail_first=True)

    def _retry_after_failure_agent(messages: list[BaseMessage]) -> AIMessage:
        current_tools = [m for m in messages if isinstance(m, ToolMessage)]
        if len(current_tools) == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {"category": "return", "summary": "Attempt 1"},
                        "id": "call_retry_1",
                        "type": "tool_call",
                    }
                ],
            )
        if len(current_tools) == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {"category": "return", "summary": "Attempt 2"},
                        "id": "call_retry_2",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Successfully opened ticket TCK-0001 on retry.")

    retry_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=retry_ticket_svc,
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_retry_after_failure_agent).as_runnable(),
    )
    retry_res = retry_graph.invoke(
        {"messages": [HumanMessage(content="Retry creating my ticket if needed.")]},
        config=RunnableConfig(configurable={"thread_id": "t-dup-retry", "customer_id": "c-1"}),
    )
    assert len(retry_ticket_svc.calls) == 2
    assert retry_res["ticket_code"] == "TCK-0001"
    assert retry_res["final_response"] == "Successfully opened ticket TCK-0001 on retry."


def test_multi_turn_checkpoint_isolation_and_thread_history_persistence() -> None:
    saver = InMemorySaver()
    kb_chunk = _FakeChunk(
        content="Opened electronics may be returned within 15 days.",
        chunk_metadata={"source": "returns_policy.md", "category": "returns"},
        similarity=0.92,
    )
    rag_service = _FakeRAGService(chunks=[kb_chunk])
    product_service = _FakeProductService(products=[_make_product()])
    ticket_service = _FakeTicketService(ticket_code="TCK-0001")

    classifier_turn = 0

    def _classify(messages: Any) -> IntentClassification:
        nonlocal classifier_turn
        classifier_turn += 1
        if classifier_turn == 1:
            return IntentClassification(intent=IntentType.ORDER_SUPPORT)
        return IntentClassification(intent=IntentType.CATALOG_QUERY)

    classifier = _ScriptedClassifier(_classify)

    def _agent_handler(messages: list[BaseMessage]) -> AIMessage:
        # Count ToolMessages strictly after the latest HumanMessage.
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        current_turn_tools = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        latest_question = str(messages[last_human].content)

        if "return" in latest_question.lower():
            if not current_turn_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_knowledge_base",
                            "args": {"query": "opened electronics return window"},
                            "id": "call_t1_kb",
                            "type": "tool_call",
                        },
                        {
                            "name": "create_support_ticket",
                            "args": {
                                "category": "return",
                                "order_number": "SR-2026-1001",
                                "summary": "Return headphones",
                            },
                            "id": "call_t1_tck",
                            "type": "tool_call",
                        },
                    ],
                )
            return AIMessage(content="Opened return ticket TCK-0001 per [returns_policy.md].")

        if not current_turn_tools:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_products",
                        "args": {"category": "monitors"},
                        "id": "call_t2_prod",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="We have the UltraView 27 4K Monitor in stock for $449.99.")

    agent = _ScriptedAgent(_agent_handler)
    graph = build_chat_graph(
        rag_service=rag_service,
        product_service=product_service,
        order_service=_FakeOrderService(),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=classifier.as_runnable(),
        agent_model=agent.as_runnable(),
    )

    chat_svc = ChatService(graph=graph, checkpointer=saver)
    history_svc = ConversationHistoryService(checkpointer=saver)

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: chat_svc
    app.dependency_overrides[get_conversation_history_service] = lambda: history_svc

    with TestClient(app) as client:
        # Turn 1: order_support -> ticket_code="TCK-0001", sources=["returns_policy.md"]
        resp_1 = client.post(
            "/api/v1/chat",
            json={
                "message": "Please open a return for SR-2026-1001.",
                "thread_id": "thread-multi-1",
                "customer_id": "cust-101",
            },
        )
        assert resp_1.status_code == 200
        assert resp_1.json() == {
            "thread_id": "thread-multi-1",
            "intent": "order_support",
            "answer": "Opened return ticket TCK-0001 per [returns_policy.md].",
            "ticket_code": "TCK-0001",
            "sources": ["returns_policy.md"],
        }

        # Turn 2 on SAME thread_id: catalog_query -> ticket_code=None, sources=[]
        resp_2 = client.post(
            "/api/v1/chat",
            json={
                "message": "Also show me your 4K monitors.",
                "thread_id": "thread-multi-1",
                "customer_id": "cust-101",
            },
        )
        assert resp_2.status_code == 200
        assert resp_2.json() == {
            "thread_id": "thread-multi-1",
            "intent": "catalog_query",
            "answer": "We have the UltraView 27 4K Monitor in stock for $449.99.",
            "ticket_code": None,
            "sources": [],
        }

        # Turn 2's router received Turn 1's conversation history.
        turn_2_router_human = str(classifier.calls[1][1].content)
        assert "<recent_conversation>" in turn_2_router_human
        assert "Please open a return for SR-2026-1001." in turn_2_router_human
        assert "Opened return ticket TCK-0001" in turn_2_router_human

        # Thread history exposes all 4 user/assistant turns without internal tool/system messages.
        hist_resp = client.get("/api/v1/threads/thread-multi-1/history")
        assert hist_resp.status_code == 200
        assert hist_resp.json() == [
            {"role": "user", "content": "Please open a return for SR-2026-1001."},
            {
                "role": "assistant",
                "content": "Opened return ticket TCK-0001 per [returns_policy.md].",
            },
            {"role": "user", "content": "Also show me your 4K monitors."},
            {
                "role": "assistant",
                "content": "We have the UltraView 27 4K Monitor in stock for $449.99.",
            },
        ]


# ---------------------------------------------------------------------------
# 4. Bounded Tool-Loop Safety & Fallback Model Wiring
# ---------------------------------------------------------------------------


def test_graph_bounds_runaway_tool_loop_without_recursion_error() -> None:
    product_service = _FakeProductService(products=[_make_product()])
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.CATALOG_QUERY)
    )

    call_count = 0

    def _runaway_agent(_messages: list[BaseMessage]) -> AIMessage:
        nonlocal call_count
        call_count += 1
        # Malfunctioning model keeps emitting tool_calls on every single invocation.
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_products",
                    "args": {"query": "monitor"},
                    "id": f"loop_call_{call_count}",
                    "type": "tool_call",
                }
            ],
        )

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=product_service,
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_runaway_agent).as_runnable(),
        max_tool_iterations=2,
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="Find monitors")]},
        config=RunnableConfig(configurable={"thread_id": "t-loop", "customer_id": "cust-1"}),
    )

    # 2 tool rounds + 1 synthesis round = 3 agent calls, 2 product tool executions.
    assert call_count == 3
    assert len(product_service.calls) == 2
    assert result["final_response"] == AGENT_SYNTHESIS_FALLBACK_RESPONSE
    assert isinstance(result["messages"][-1], AIMessage)
    assert not result["messages"][-1].tool_calls
    assert result["messages"][-1].content == AGENT_SYNTHESIS_FALLBACK_RESPONSE


def test_graph_handles_empty_final_agent_response_with_fallback_message() -> None:
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.CATALOG_QUERY)
    )
    empty_agent = _ScriptedAgent(lambda _msgs: AIMessage(content="   "))
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        intent_classifier=classifier.as_runnable(),
        agent_model=empty_agent.as_runnable(),
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="Anything on sale?")]},
        config=RunnableConfig(configurable={"thread_id": "t-blank-ai", "customer_id": "cust-1"}),
    )

    assert result["final_response"] == AGENT_SYNTHESIS_FALLBACK_RESPONSE
    ai_messages = [msg for msg in result["messages"] if isinstance(msg, AIMessage)]
    assert len(ai_messages) == 1
    assert ai_messages[0].content == AGENT_SYNTHESIS_FALLBACK_RESPONSE
    assert len(result["messages"]) == 2
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content == AGENT_SYNTHESIS_FALLBACK_RESPONSE


def test_graph_falls_back_to_fallback_chat_model_for_router_and_agent() -> None:
    product_service = _FakeProductService(products=[_make_product()])
    primary_calls: list[str] = []
    fallback_calls: list[str] = []

    def _primary_router(_msgs: Any) -> Any:
        primary_calls.append("router")
        raise RuntimeError("primary OpenAI rate limit 429")

    def _primary_agent(_msgs: Any) -> BaseMessage:
        primary_calls.append("agent")
        raise RuntimeError("primary OpenAI 503")

    def _fallback_router(_msgs: Any) -> IntentClassification:
        fallback_calls.append("router")
        return IntentClassification(intent=IntentType.CATALOG_QUERY)

    def _fallback_agent(messages: Any) -> AIMessage:
        fallback_calls.append("agent")
        msg_list = list(messages)
        tool_msgs = [m for m in msg_list if isinstance(m, ToolMessage)]
        if not tool_msgs:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_products",
                        "args": {"category": "monitors"},
                        "id": "fb_call_1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Fallback model found the UltraView 27 4K Monitor.")

    primary_model = _FakeChatModel(
        model_label="primary",
        structured_handler=_primary_router,
        tool_handler=_primary_agent,
    )
    fallback_model = _FakeChatModel(
        model_label="fallback",
        structured_handler=_fallback_router,
        tool_handler=_fallback_agent,
    )

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=product_service,
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        chat_model=primary_model,
        fallback_chat_model=fallback_model,
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="List monitors")]},
        config=RunnableConfig(configurable={"thread_id": "t-fb", "customer_id": "cust-1"}),
    )

    assert result["intent"] == "catalog_query"
    assert result["final_response"] == "Fallback model found the UltraView 27 4K Monitor."
    assert primary_calls == ["router", "agent", "agent"]
    assert fallback_calls == ["router", "agent", "agent"]
    assert len(product_service.calls) == 1


@pytest.mark.parametrize(
    "bad_primary_output",
    [
        None,
        12345,
        {"intent": "not_a_real_intent"},
    ],
)
def test_graph_router_falls_back_when_primary_structured_output_returns_none_or_invalid(
    bad_primary_output: Any,
) -> None:
    primary_calls = 0
    fallback_calls = 0

    def _primary_router(_msgs: Any) -> Any:
        nonlocal primary_calls
        primary_calls += 1
        return bad_primary_output

    def _fallback_router(_msgs: Any) -> IntentClassification:
        nonlocal fallback_calls
        fallback_calls += 1
        return IntentClassification(intent=IntentType.POLICY_FAQ)

    primary_model = _FakeChatModel(
        model_label="primary-null",
        structured_handler=_primary_router,
    )
    fallback_model = _FakeChatModel(
        model_label="fallback-ok",
        structured_handler=_fallback_router,
    )
    rag_service = _FakeRAGService(
        rag_response=_FakeRAGResponse(
            answer="Unopened items may be returned within 30 days [returns_policy.md].",
            sources=["returns_policy.md"],
            retrieved_chunks=[],
            is_grounded=True,
        )
    )

    graph = build_chat_graph(
        rag_service=rag_service,
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        chat_model=primary_model,
        fallback_chat_model=fallback_model,
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="What is your return policy?")]},
        config=RunnableConfig(configurable={"thread_id": "t-fb-null", "customer_id": "cust-1"}),
    )

    assert primary_calls == 1
    assert fallback_calls == 1
    assert result["intent"] == "policy_faq"
    assert result["sources"] == ["returns_policy.md"]


def test_graph_bounds_support_agent_context_at_turn_boundaries_while_keeping_full_history() -> None:
    assert MAX_AGENT_CONTEXT_MESSAGES == 30
    assert MAX_AGENT_CONTEXT_CHARS == 24_000

    saver = InMemorySaver()
    product_service = _FakeProductService(products=[_make_product()])
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.CATALOG_QUERY)
    )

    seen_prompts: list[list[BaseMessage]] = []

    def _agent_handler(messages: list[BaseMessage]) -> AIMessage:
        seen_prompts.append(list(messages))
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        current_tools = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        question = str(messages[last_human].content)
        if not current_tools:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_products",
                        "args": {"query": question},
                        "id": f"call_{len(seen_prompts)}",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content=f"Answer for {question}")

    # Each turn produces 4 messages (Human, AI(tool_calls), Tool, AI).
    # With max_context_messages=7, at most 1 prior turn (4) + current turn's 3 messages fit,
    # while oldest turns are dropped cleanly at complete turn boundaries.
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=product_service,
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_agent_handler).as_runnable(),
        max_context_messages=7,
        max_context_chars=24_000,
    )
    cfg = RunnableConfig(configurable={"thread_id": "t-ctx-bound", "customer_id": "cust-1"})

    for turn_num in range(1, 5):
        res = graph.invoke(
            {"messages": [HumanMessage(content=f"Turn {turn_num} monitor query")]},
            config=cfg,
        )
        assert res["final_response"] == f"Answer for Turn {turn_num} monitor query"

    # Inspect the final agent invocation on Turn 4 (after Turn 4's tool ran):
    # Prompt has [SystemMessage, ...trimmed conversation].
    final_prompt = seen_prompts[-1]
    assert isinstance(final_prompt[0], SystemMessage)
    non_system = final_prompt[1:]
    assert len(non_system) <= 7
    assert isinstance(non_system[0], HumanMessage)

    # Oldest turns (1 & 2) were trimmed; current turn (4) and its tool call/result
    # stay intact, and every AIMessage(tool_calls) has its matching ToolMessage right after it.
    human_texts = [str(m.content) for m in non_system if isinstance(m, HumanMessage)]
    assert "Turn 1 monitor query" not in human_texts
    assert "Turn 2 monitor query" not in human_texts
    assert human_texts[-1] == "Turn 4 monitor query"

    pending_ids: set[str] = set()
    for msg in non_system:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            assert not pending_ids
            pending_ids.update(str(tc["id"]) for tc in msg.tool_calls)
        elif isinstance(msg, ToolMessage):
            assert msg.tool_call_id in pending_ids
            pending_ids.remove(msg.tool_call_id)
        else:
            assert not pending_ids
    assert not pending_ids

    # Full persisted history in checkpoint storage remains completely intact (all 4 turns = 8 msgs).
    full_history = ConversationHistoryService(checkpointer=saver).get_thread_history("t-ctx-bound")
    assert len(full_history) == 8
    assert [m.content for m in full_history if m.role.value == "user"] == [
        "Turn 1 monitor query",
        "Turn 2 monitor query",
        "Turn 3 monitor query",
        "Turn 4 monitor query",
    ]

    # Char budget also drops older large turns while ALWAYS retaining the current turn and its tools
    # even when the current turn itself exceeds max_context_chars.
    char_saver = InMemorySaver()
    char_prompts: list[list[BaseMessage]] = []

    def _char_agent(messages: list[BaseMessage]) -> AIMessage:
        char_prompts.append(list(messages))
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        current_tools = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if not current_tools:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_products",
                        "args": {"query": "big"},
                        "id": f"char_call_{len(char_prompts)}",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="x" * 200)

    char_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=product_service,
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=char_saver,
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_char_agent).as_runnable(),
        max_context_messages=30,
        max_context_chars=120,
    )
    char_cfg = RunnableConfig(configurable={"thread_id": "t-char-bound", "customer_id": "cust-1"})
    char_graph.invoke({"messages": [HumanMessage(content="First long turn")]}, config=char_cfg)
    char_graph.invoke({"messages": [HumanMessage(content="Second turn question")]}, config=char_cfg)

    second_turn_final_prompt = char_prompts[-1][1:]
    assert [str(m.content) for m in second_turn_final_prompt if isinstance(m, HumanMessage)] == [
        "Second turn question"
    ]
    assert any(isinstance(m, ToolMessage) for m in second_turn_final_prompt)
    assert (
        len(ConversationHistoryService(checkpointer=char_saver).get_thread_history("t-char-bound"))
        == 4
    )


# ---------------------------------------------------------------------------
# 5. ChatService, Ownership Protection & POST /api/v1/chat API Contract
# ---------------------------------------------------------------------------


def test_chat_service_constructor_and_customer_id_validation() -> None:
    stub_graph = _StubGraph()
    stub_cp = _StubCheckpointer()

    with pytest.raises(ValueError, match="graph or graph_factory"):
        ChatService()
    with pytest.raises(ValueError, match="graph or graph_factory"):
        ChatService(graph=stub_graph, graph_factory=lambda: stub_graph)
    with pytest.raises(ValueError, match="checkpointer or checkpointer_factory"):
        ChatService(graph=stub_graph, checkpointer=stub_cp, checkpointer_factory=lambda: stub_cp)
    for bad_limit in (0, -5, True, False):
        with pytest.raises(ValueError, match="recursion_limit"):
            ChatService(graph=stub_graph, recursion_limit=bad_limit)  # type: ignore[arg-type]

    assert validate_customer_id("  cust-42  ") == "cust-42"
    for bad_id in ("", "   ", "cust\x001", "c" * 129):
        with pytest.raises(ValueError, match="customer_id"):
            validate_customer_id(bad_id)


def test_chat_route_is_synchronous_and_dependencies_construct_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "database_url", None)
    monkeypatch.setattr(settings, "openai_api_key", None)
    monkeypatch.setattr(settings, "gemini_api_key", None)

    assert not inspect.iscoroutinefunction(chat_api.chat)

    app = create_app()
    iter_contexts = getattr(fastapi_routing, "iter_route_contexts", None)
    if callable(iter_contexts):
        chat_endpoints = [
            route_ctx.endpoint
            for route_ctx in iter_contexts(app.routes)
            if isinstance(route_ctx.route, APIRoute)
            and route_ctx.path == "/api/v1/chat"
            and route_ctx.methods is not None
            and "POST" in route_ctx.methods
        ]
    else:
        chat_endpoints = [
            route.endpoint
            for route in app.routes
            if isinstance(route, APIRoute)
            and route.path == "/api/v1/chat"
            and route.methods is not None
            and "POST" in route.methods
        ]
    assert len(chat_endpoints) == 1
    assert chat_endpoints[0] is chat_api.chat
    assert not inspect.iscoroutinefunction(chat_endpoints[0])

    # Both dependencies construct lazily without requiring live DB or API keys.
    rag_svc = get_rag_service()
    chat_svc = get_chat_service()
    assert rag_svc is not None
    assert isinstance(chat_svc, ChatService)


def test_chat_service_and_endpoint_block_cross_customer_thread_hijacking_with_403() -> None:
    saver = InMemorySaver()
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.OUT_OF_SCOPE)
    )
    agent = _ScriptedAgent(lambda _msgs: AIMessage(content="ok"))
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=classifier.as_runnable(),
        agent_model=agent.as_runnable(),
    )

    chat_svc = ChatService(graph=graph, checkpointer=saver)
    history_svc = ConversationHistoryService(checkpointer=saver)

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: chat_svc
    app.dependency_overrides[get_conversation_history_service] = lambda: history_svc

    with TestClient(app) as client:
        # Customer user-42 establishes thread-shared-1.
        resp_owner = client.post(
            "/api/v1/chat",
            json={
                "message": "How do I cook pasta?",
                "thread_id": "thread-shared-1",
                "customer_id": "user-42",
            },
        )
        assert resp_owner.status_code == 200
        assert len(classifier.calls) == 1

        # Different customer cust-101 attempts to hijack thread-shared-1 -> HTTP 403.
        resp_hijack = client.post(
            "/api/v1/chat",
            json={
                "message": "Tell me about the previous order.",
                "thread_id": "thread-shared-1",
                "customer_id": "cust-101",
            },
        )
        assert resp_hijack.status_code == 403
        assert resp_hijack.json() == {"detail": "Thread belongs to a different customer."}
        # Graph was NOT invoked on the hijacking attempt.
        assert len(classifier.calls) == 1

        # Owner's history remains untouched.
        hist_resp = client.get("/api/v1/threads/thread-shared-1/history")
        assert hist_resp.status_code == 200
        assert hist_resp.json() == [
            {"role": "user", "content": "How do I cook pasta?"},
            {"role": "assistant", "content": OUT_OF_SCOPE_FALLBACK_RESPONSE},
        ]


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"message": "", "thread_id": "t-1", "customer_id": "c-1"},
        {"message": "   ", "thread_id": "t-1", "customer_id": "c-1"},
        {"message": "bad\x00msg", "thread_id": "t-1", "customer_id": "c-1"},
        {"message": "x" * (MAX_CHAT_MESSAGE_LENGTH + 1), "thread_id": "t-1", "customer_id": "c-1"},
        {"message": "hello", "thread_id": "bad\x07id", "customer_id": "c-1"},
        {"message": "hello", "thread_id": "returns/42", "customer_id": "c-1"},
        {"message": "hello", "thread_id": "returns\\42", "customer_id": "c-1"},
        {"message": "hello", "thread_id": "thread?x=1", "customer_id": "c-1"},
        {"message": "hello", "thread_id": "thread#frag", "customer_id": "c-1"},
        {"message": "hello", "thread_id": "thread%2F42", "customer_id": "c-1"},
        {"message": "hello", "thread_id": ".", "customer_id": "c-1"},
        {"message": "hello", "thread_id": "..", "customer_id": "c-1"},
        {"message": "hello", "thread_id": "t" * 129, "customer_id": "c-1"},
        {"message": "hello", "thread_id": "t-1", "customer_id": "bad\nid"},
        {"message": "hello", "thread_id": "t-1", "customer_id": "c" * 129},
        {"message": "hello", "thread_id": "t-1"},
        {"thread_id": "t-1", "customer_id": "c-1"},
    ],
)
def test_post_chat_returns_422_for_invalid_payloads_offline(
    monkeypatch: pytest.MonkeyPatch,
    bad_payload: dict[str, Any],
) -> None:
    monkeypatch.setattr(settings, "database_url", None)
    monkeypatch.setattr(settings, "openai_api_key", None)
    monkeypatch.setattr(settings, "gemini_api_key", None)

    with TestClient(create_app()) as client:
        resp = client.post("/api/v1/chat", json=bad_payload)

    assert resp.status_code == 422


@pytest.mark.parametrize(
    ("service_builder", "secret_tokens"),
    [
        (
            lambda: ChatService(
                graph=_StubGraph(
                    error=LLMConfigurationError("Missing key sk-live-secret-9999 for OpenAI")
                )
            ),
            ("sk-live-secret-9999",),
        ),
        (
            lambda: ChatService(
                graph=_StubGraph(
                    error=RuntimeError(
                        "postgresql://admin:db-secret-pw@db.internal:5432/shop "
                        "failed for alice@example.com"
                    )
                )
            ),
            ("db-secret-pw", "db.internal", "alice@example.com", "postgresql://"),
        ),
        (
            lambda: ChatService(
                graph=_StubGraph(result={"intent": "policy_faq", "final_response": "ok"}),
                checkpointer=_StubCheckpointer(
                    error=RuntimeError("checkpointer failed: password=cp-secret-pw")
                ),
            ),
            ("cp-secret-pw",),
        ),
        (
            lambda: ChatService(
                graph=_StubGraph(result="unexpected-non-mapping-state"),
            ),
            ("unexpected-non-mapping-state",),
        ),
        (
            lambda: ChatService(
                graph=_StubGraph(result={"intent": "invalid_intent", "final_response": "ok"}),
            ),
            ("invalid_intent",),
        ),
    ],
)
def test_post_chat_returns_sanitized_503_on_backend_failures_without_leaking_secrets(
    caplog: pytest.LogCaptureFixture,
    service_builder: Callable[[], ChatService],
    secret_tokens: tuple[str, ...],
) -> None:
    app = create_app()
    app.dependency_overrides[get_chat_service] = service_builder

    with caplog.at_level(logging.WARNING, logger="app.services.chat"), TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={
                "message": "Check my order status",
                "thread_id": "thread-err-1",
                "customer_id": "cust-101",
            },
        )

    assert resp.status_code == 503
    assert resp.json() == {"detail": "Chat assistant service is temporarily unavailable."}
    for secret in secret_tokens:
        assert secret not in resp.text
        assert secret not in caplog.text


def test_post_chat_returns_503_when_database_url_is_unset_without_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "database_url", None)
    monkeypatch.setattr(settings, "openai_api_key", None)
    monkeypatch.setattr(settings, "gemini_api_key", None)

    with TestClient(create_app()) as client:
        resp = client.post(
            "/api/v1/chat",
            json={
                "message": "Hello",
                "thread_id": "thread-no-db",
                "customer_id": "cust-101",
            },
        )

    assert resp.status_code == 503
    assert resp.json() == {"detail": "Chat assistant service is temporarily unavailable."}


def test_chat_service_passes_recursion_limit_and_configurable_context_to_graph() -> None:
    stub_graph = _StubGraph(
        result={
            "intent": "policy_faq",
            "final_response": "30-day return window.",
            "ticket_code": None,
            "sources": ["returns_policy.md"],
        }
    )
    service = ChatService(graph=stub_graph, recursion_limit=17)

    response = service.chat(
        ChatRequest(
            message="What is your return policy?",
            thread_id="thread-cfg",
            customer_id="cust-cfg",
        )
    )

    assert response == ChatResponse(
        thread_id="thread-cfg",
        intent=IntentType.POLICY_FAQ,
        answer="30-day return window.",
        ticket_code=None,
        sources=["returns_policy.md"],
    )
    assert len(stub_graph.invocations) == 1
    graph_input, config = stub_graph.invocations[0]
    assert graph_input["customer_id"] == "cust-cfg"
    assert graph_input["thread_id"] == "thread-cfg"
    assert config == {
        "configurable": {"thread_id": "thread-cfg", "customer_id": "cust-cfg"},
        "recursion_limit": 17,
    }
    assert DEFAULT_CHAT_RECURSION_LIMIT == DEFAULT_GRAPH_RECURSION_LIMIT == 25
    assert MAX_AGENT_TOOL_ITERATIONS == 6


def test_chat_service_raises_thread_ownership_error_directly() -> None:
    stub_graph = _StubGraph(
        result={"intent": "out_of_scope", "final_response": "hi", "ticket_code": None}
    )
    stub_cp = _StubCheckpointer(
        tuple_result=_FakeCheckpointTuple(
            checkpoint={"channel_values": {"customer_id": "owner-cust"}}
        )
    )
    service = ChatService(graph=stub_graph, checkpointer=stub_cp)

    with pytest.raises(ThreadOwnershipError, match="different customer"):
        service.chat(
            ChatRequest(
                message="Hello",
                thread_id="thread-owned",
                customer_id="other-cust",
            )
        )

    assert stub_graph.invocations == []

    failing_cp_service = ChatService(
        graph=stub_graph,
        checkpointer=_StubCheckpointer(error=RuntimeError("db down")),
    )
    with pytest.raises(ConversationStorageError) as cp_exc:
        failing_cp_service.chat(
            ChatRequest(message="Hello", thread_id="thread-owned", customer_id="owner-cust")
        )
    assert cp_exc.value.__cause__ is None

    failing_graph_service = ChatService(graph=_StubGraph(error=RuntimeError("boom")))
    with pytest.raises(ChatExecutionError) as graph_exc:
        failing_graph_service.chat(
            ChatRequest(message="Hello", thread_id="thread-owned", customer_id="owner-cust")
        )
    assert graph_exc.value.__cause__ is None


def test_chat_service_supports_readonly_checkpointer_and_fast_fails_cross_customer() -> None:
    stub_graph = _StubGraph(
        result={"intent": "out_of_scope", "final_response": "hi", "ticket_code": None}
    )

    # Minimal CheckpointerProtocol implementing only get_tuple works without syntheticsaver.put.
    readonly_saver = _StubCheckpointer(tuple_result=None)
    readonly_service = ChatService(graph=stub_graph, checkpointer=readonly_saver)

    ok_resp = readonly_service.chat(
        ChatRequest(message="Hello", thread_id="thread-ro-1", customer_id="cust-a")
    )
    assert ok_resp.thread_id == "thread-ro-1"
    assert len(stub_graph.invocations) == 1

    # Competing customer on the same claimed thread immediately receives ThreadOwnershipError.
    with pytest.raises(ThreadOwnershipError):
        readonly_service.chat(
            ChatRequest(message="Hijack", thread_id="thread-ro-1", customer_id="cust-b")
        )
    assert len(stub_graph.invocations) == 1

    # Persisted checkpoint owned by another customer fails immediately on pre-lock check (HTTP 403)
    # even when turn_lock_timeout_seconds is tiny and a turn is already active.
    existing_ro_saver = _StubCheckpointer(
        tuple_result=_FakeCheckpointTuple(
            checkpoint={"channel_values": {"customer_id": "owner-cust"}}
        )
    )
    existing_ro_service = ChatService(
        graph=stub_graph,
        checkpointer=existing_ro_saver,
        turn_lock_timeout_seconds=0.05,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: existing_ro_service
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/chat",
            json={"message": "Hijack", "thread_id": "thread-ro-3", "customer_id": "other-cust"},
        )
    assert resp.status_code == 403
    assert resp.json() == {"detail": "Thread belongs to a different customer."}


def test_chat_service_atomic_first_turn_claim_blocks_concurrent_hijack_race() -> None:
    saver = InMemorySaver()
    entered_graph = Event()
    release_graph = Event()
    seen_customers: list[str] = []

    def _blocking_classify(messages: Any) -> IntentClassification:
        _ = messages
        entered_graph.set()
        assert release_graph.wait(timeout=10.0)
        return IntentClassification(intent=IntentType.OUT_OF_SCOPE)

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=_ScriptedClassifier(_blocking_classify).as_runnable(),
        agent_model=_ScriptedAgent(lambda _msgs: AIMessage(content="ok")).as_runnable(),
    )

    class _TrackingGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            if isinstance(config, Mapping):
                cfg = config.get("configurable")
                if isinstance(cfg, Mapping) and isinstance(cfg.get("customer_id"), str):
                    seen_customers.append(cfg["customer_id"])
            return graph.invoke(input, config=config, **kwargs)

    service = ChatService(graph=_TrackingGraph(), checkpointer=saver)
    barrier = Barrier(2)

    def _run(customer_id: str) -> tuple[str, ChatResponse | Exception]:
        barrier.wait(timeout=5.0)
        try:
            resp = service.chat(
                ChatRequest(
                    message=f"Hello from {customer_id}",
                    thread_id="thread-race-1",
                    customer_id=customer_id,
                )
            )
            return customer_id, resp
        except Exception as exc:
            return customer_id, exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        future_a = pool.submit(_run, "cust-a")
        future_b = pool.submit(_run, "cust-b")
        try:
            # Keep the winning request blocked inside graph execution (before first checkpoint save)
            # until the competing request completes with ThreadOwnershipError.
            assert entered_graph.wait(timeout=2.0)
            done, pending = wait(
                {future_a, future_b},
                timeout=2.0,
                return_when=FIRST_COMPLETED,
            )
            assert len(done) == 1
            assert len(pending) == 1
            _loser_cid, loser_res = next(iter(done)).result(timeout=5.0)
            assert isinstance(loser_res, ThreadOwnershipError)
        finally:
            release_graph.set()
        results = dict([future_a.result(timeout=5.0), future_b.result(timeout=5.0)])

    successes = [cid for cid, res in results.items() if isinstance(res, ChatResponse)]
    ownership_errors = [
        cid for cid, res in results.items() if isinstance(res, ThreadOwnershipError)
    ]

    assert len(successes) == 1
    assert len(ownership_errors) == 1
    winner = successes[0]
    loser = ownership_errors[0]
    assert seen_customers == [winner]

    # Persisted thread history contains ONLY the winning customer's messages.
    history = ConversationHistoryService(checkpointer=saver).get_thread_history("thread-race-1")
    assert history == [
        ConversationMessage(
            role=MessageRole.USER,
            content=f"Hello from {winner}",
        ),
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            content=OUT_OF_SCOPE_FALLBACK_RESPONSE,
        ),
    ]

    # Continuing turns by the winning customer still succeed, while the loser stays blocked.
    follow_up = service.chat(
        ChatRequest(message="Follow up", thread_id="thread-race-1", customer_id=winner)
    )
    assert follow_up.thread_id == "thread-race-1"
    with pytest.raises(ThreadOwnershipError):
        service.chat(ChatRequest(message="Try again", thread_id="thread-race-1", customer_id=loser))

    # Even if the winning customer's first turn fails before checkpointing, ownership stays claimed
    # so another customer cannot hijack it while the owner can retry.
    fail_saver = InMemorySaver()
    should_fail = True

    def _flaky_invoke(
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any:
        _ = (input, config, kwargs)
        if should_fail:
            raise RuntimeError("transient graph error")
        return {"intent": "out_of_scope", "final_response": OUT_OF_SCOPE_FALLBACK_RESPONSE}

    class _FlakyGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            return _flaky_invoke(input, config, **kwargs)

    flaky_service = ChatService(graph=_FlakyGraph(), checkpointer=fail_saver)
    with pytest.raises(ChatExecutionError):
        flaky_service.chat(
            ChatRequest(message="First try", thread_id="thread-failed-first", customer_id="cust-a")
        )
    with pytest.raises(ThreadOwnershipError):
        flaky_service.chat(
            ChatRequest(message="Hijack", thread_id="thread-failed-first", customer_id="cust-b")
        )
    should_fail = False
    retry_resp = flaky_service.chat(
        ChatRequest(message="First try", thread_id="thread-failed-first", customer_id="cust-a")
    )
    assert retry_resp.thread_id == "thread-failed-first"


def _make_wait_signaling_condition(wait_entered: Event) -> type[Any]:
    """Return a Condition wrapper that signals ``wait_entered`` when a contender waits."""

    class _NotifyingCondition:
        def __init__(self, lock: Lock) -> None:
            self._cond = Condition(lock)

        def wait(self, timeout: float | None = None) -> bool:
            wait_entered.set()
            return self._cond.wait(timeout=timeout)

        def notify_all(self) -> None:
            self._cond.notify_all()

    return _NotifyingCondition


def test_chat_service_serializes_same_customer_concurrent_turns_per_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    first_entered = Event()
    release_first = Event()
    second_waiting = Event()
    second_entered_graph_early = Event()
    state_lock = Lock()
    in_flight = 0
    max_in_flight = 0
    execution_order: list[str] = []

    monkeypatch.setattr(
        chat_service_module,
        "Condition",
        _make_wait_signaling_condition(second_waiting),
    )

    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.CATALOG_QUERY)
    )

    def _echo_agent(messages: list[BaseMessage]) -> AIMessage:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        question = str(messages[last_human].content)
        return AIMessage(content=f"Handled: {question}")

    base_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_echo_agent).as_runnable(),
    )

    class _SerializedTrackingGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            nonlocal in_flight, max_in_flight
            question = str(input["messages"][0].content)
            with state_lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                execution_order.append(question)
            if question != "Turn A" and not release_first.is_set():
                second_entered_graph_early.set()
                second_waiting.set()
            try:
                if question == "Turn A":
                    first_entered.set()
                    assert release_first.wait(timeout=10.0)
                return base_graph.invoke(input, config=config, **kwargs)
            finally:
                with state_lock:
                    in_flight -= 1

    service = ChatService(graph=_SerializedTrackingGraph(), checkpointer=saver)

    def _run_first() -> ChatResponse:
        return service.chat(
            ChatRequest(message="Turn A", thread_id="thread-same-cust", customer_id="cust-1")
        )

    def _run_second() -> ChatResponse:
        assert first_entered.wait(timeout=5.0)
        return service.chat(
            ChatRequest(message="Turn B", thread_id="thread-same-cust", customer_id="cust-1")
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_first)
        f2 = pool.submit(_run_second)
        try:
            assert first_entered.wait(timeout=2.0)
            # Wait until Turn B blocks inside turn coordination while Turn A holds the slot.
            assert second_waiting.wait(timeout=2.0)
            assert not second_entered_graph_early.is_set()
            assert not f2.done()
        finally:
            release_first.set()
        resp_a = f1.result(timeout=5.0)
        resp_b = f2.result(timeout=5.0)

    assert max_in_flight == 1
    assert execution_order == ["Turn A", "Turn B"]
    assert resp_a.answer == "Handled: Turn A"
    assert resp_b.answer == "Handled: Turn B"

    history = ConversationHistoryService(checkpointer=saver).get_thread_history("thread-same-cust")
    assert [(m.role, m.content) for m in history] == [
        (MessageRole.USER, "Turn A"),
        (MessageRole.ASSISTANT, "Handled: Turn A"),
        (MessageRole.USER, "Turn B"),
        (MessageRole.ASSISTANT, "Handled: Turn B"),
    ]


def test_chat_service_serializes_interrupted_retry_against_concurrent_same_customer_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saver = InMemorySaver()
    ticket_service = _FakeTicketService(ticket_code="TCK-0001")
    retry_entered = Event()
    release_retry = Event()
    catalog_waiting = Event()
    catalog_entered_graph_early = Event()
    state_lock = Lock()
    in_flight = 0
    max_in_flight = 0

    def _classify(messages: Any) -> IntentClassification:
        text = str(messages[-1].content).lower()
        if "monitor" in text:
            return IntentClassification(intent=IntentType.CATALOG_QUERY)
        return IntentClassification(intent=IntentType.ORDER_SUPPORT)

    fail_first_post_tool = True

    def _agent(messages: list[BaseMessage]) -> AIMessage:
        nonlocal fail_first_post_tool
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        question = str(messages[last_human].content)
        current_tools = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if "monitor" in question.lower():
            return AIMessage(content="Monitors available: UltraView 27 4K Monitor.")
        if not current_tools:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {"category": "return", "summary": "Return request"},
                        "id": "call_retry_serial",
                        "type": "tool_call",
                    }
                ],
            )
        if fail_first_post_tool:
            fail_first_post_tool = False
            raise RuntimeError("transient LLM outage after ticket creation")
        return AIMessage(content="Return ticket TCK-0001 has been opened.")

    base_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(products=[_make_product()]),
        order_service=_FakeOrderService(),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=_ScriptedClassifier(_classify).as_runnable(),
        agent_model=_ScriptedAgent(_agent).as_runnable(),
    )

    class _TrackingResumeGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            nonlocal in_flight, max_in_flight
            with state_lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            if input is not None and retry_entered.is_set() and not release_retry.is_set():
                catalog_entered_graph_early.set()
                catalog_waiting.set()
            try:
                if input is None:
                    retry_entered.set()
                    assert release_retry.wait(timeout=10.0)
                return base_graph.invoke(input, config=config, **kwargs)
            finally:
                with state_lock:
                    in_flight -= 1

    service = ChatService(graph=_TrackingResumeGraph(), checkpointer=saver)

    # First attempt commits ticket TCK-0001 then fails before final assistant reply.
    with pytest.raises(ChatExecutionError):
        service.chat(
            ChatRequest(
                message="Please open a return ticket.",
                thread_id="thread-retry-serial",
                customer_id="cust-1",
            )
        )
    assert len(ticket_service.calls) == 1

    monkeypatch.setattr(
        chat_service_module,
        "Condition",
        _make_wait_signaling_condition(catalog_waiting),
    )

    def _run_retry() -> ChatResponse:
        return service.chat(
            ChatRequest(
                message="Please open a return ticket.",
                thread_id="thread-retry-serial",
                customer_id="cust-1",
            )
        )

    def _run_catalog() -> ChatResponse:
        assert retry_entered.wait(timeout=5.0)
        return service.chat(
            ChatRequest(
                message="Show me your monitors.",
                thread_id="thread-retry-serial",
                customer_id="cust-1",
            )
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_retry = pool.submit(_run_retry)
        f_catalog = pool.submit(_run_catalog)
        try:
            assert retry_entered.wait(timeout=2.0)
            # Wait until catalog blocks inside turn coordination while retry holds the slot.
            assert catalog_waiting.wait(timeout=2.0)
            assert not catalog_entered_graph_early.is_set()
            assert not f_catalog.done()
        finally:
            release_retry.set()
        retry_resp = f_retry.result(timeout=5.0)
        catalog_resp = f_catalog.result(timeout=5.0)

    assert max_in_flight == 1
    assert len(ticket_service.calls) == 1
    assert retry_resp.intent is IntentType.ORDER_SUPPORT
    assert retry_resp.ticket_code == "TCK-0001"
    assert retry_resp.answer == "Return ticket TCK-0001 has been opened."
    assert catalog_resp.intent is IntentType.CATALOG_QUERY
    assert catalog_resp.ticket_code is None
    assert catalog_resp.answer == "Monitors available: UltraView 27 4K Monitor."


def test_chat_service_idempotent_retry_resumes_interrupted_turn_without_duplicate_ticket() -> None:
    saver = InMemorySaver()
    ticket_service = _FakeTicketService(ticket_code="TCK-0001")
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.ORDER_SUPPORT)
    )

    fail_after_tool = True

    def _flaky_post_tool_agent(messages: list[BaseMessage]) -> AIMessage:
        nonlocal fail_after_tool
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        current_tools = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if not current_tools:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {
                            "category": "return",
                            "order_number": "SR-2026-1001",
                            "summary": "Return request for headphones",
                        },
                        "id": "call_retry_ticket",
                        "type": "tool_call",
                    }
                ],
            )
        if fail_after_tool:
            fail_after_tool = False
            raise RuntimeError("transient LLM outage after ticket commit")
        return AIMessage(content="Return ticket TCK-0001 has been opened for order SR-2026-1001.")

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=ticket_service,
        checkpointer=saver,
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_flaky_post_tool_agent).as_runnable(),
    )

    chat_svc = ChatService(graph=graph, checkpointer=saver)
    history_svc = ConversationHistoryService(checkpointer=saver)

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: chat_svc
    app.dependency_overrides[get_conversation_history_service] = lambda: history_svc

    payload = {
        "message": "Please open a return ticket for order SR-2026-1001.",
        "thread_id": "thread-retry-1",
        "customer_id": "cust-101",
    }

    with TestClient(app) as client:
        # Attempt 1: create_support_ticket commits TCK-0001, then follow-up LLM call fails -> 503.
        first_resp = client.post("/api/v1/chat", json=payload)
        assert first_resp.status_code == 503
        assert len(ticket_service.calls) == 1

        # Attempt 2: retrying the exact same message resumes the interrupted checkpoint cleanly
        # without re-invoking create_support_ticket or duplicating the user turn.
        retry_resp = client.post("/api/v1/chat", json=payload)
        assert retry_resp.status_code == 200
        assert retry_resp.json() == {
            "thread_id": "thread-retry-1",
            "intent": "order_support",
            "answer": "Return ticket TCK-0001 has been opened for order SR-2026-1001.",
            "ticket_code": "TCK-0001",
            "sources": [],
        }
        assert len(ticket_service.calls) == 1
        assert len(classifier.calls) == 1

        hist_resp = client.get("/api/v1/threads/thread-retry-1/history")
        assert hist_resp.status_code == 200
        assert hist_resp.json() == [
            {
                "role": "user",
                "content": "Please open a return ticket for order SR-2026-1001.",
            },
            {
                "role": "assistant",
                "content": "Return ticket TCK-0001 has been opened for order SR-2026-1001.",
            },
        ]

    # Sending a DIFFERENT message after an interrupted turn starts a fresh turn instead of resuming.
    diff_saver = InMemorySaver()
    fail_once = True

    def _diff_agent(messages: list[BaseMessage]) -> AIMessage:
        nonlocal fail_once
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        question = str(messages[last_human].content)
        if fail_once:
            fail_once = False
            raise RuntimeError("interrupted on first question")
        return AIMessage(content=f"Handled fresh message: {question}")

    diff_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=diff_saver,
        intent_classifier=_ScriptedClassifier(
            lambda _msgs: IntentClassification(intent=IntentType.CATALOG_QUERY)
        ).as_runnable(),
        agent_model=_ScriptedAgent(_diff_agent).as_runnable(),
    )
    diff_svc = ChatService(graph=diff_graph, checkpointer=diff_saver)
    with pytest.raises(ChatExecutionError):
        diff_svc.chat(
            ChatRequest(message="Original message", thread_id="thread-diff-1", customer_id="cust-1")
        )
    fresh_resp = diff_svc.chat(
        ChatRequest(message="Different question", thread_id="thread-diff-1", customer_id="cust-1")
    )
    assert fresh_resp.answer == "Handled fresh message: Different question"


# ---------------------------------------------------------------------------
# 6. Opt-In Live PostgreSQL Return-Ticket End-to-End Test
# ---------------------------------------------------------------------------


@pytest.fixture
def live_test_postgres_db(monkeypatch: pytest.MonkeyPatch) -> Generator[str, None, None]:
    """Require explicit opt-in and a dedicated TEST_DATABASE_URL for live PostgreSQL E2E writes."""
    if os.environ.get("RUN_LIVE_POSTGRES_TESTS", "").strip().lower() not in {"1", "true", "yes"}:
        pytest.skip(
            "Set RUN_LIVE_POSTGRES_TESTS=1 and TEST_DATABASE_URL to run live PostgreSQL E2E tests."
        )

    raw_url = os.environ.get("TEST_DATABASE_URL", "").strip()
    if not raw_url:
        pytest.skip(
            "TEST_DATABASE_URL is not configured; refusing to write to application DATABASE_URL."
        )

    try:
        normalize_postgres_conninfo(raw_url)
    except CheckpointerConfigurationError as exc:
        pytest.skip(f"TEST_DATABASE_URL is not a PostgreSQL psycopg URI ({exc}); skipping test.")

    monkeypatch.setattr(settings, "database_url", raw_url)
    close_checkpointer()
    dispose_engine()

    try:
        with SessionLocal() as session:
            session.execute(text("SELECT 1"))
            tickets_table = session.execute(
                text("SELECT to_regclass('public.support_tickets')")
            ).scalar_one_or_none()
            if tickets_table is None:
                pytest.skip("support_tickets table does not exist; skipping live E2E test.")
    except (SQLAlchemyError, OSError) as exc:
        pytest.skip(
            f"Test PostgreSQL is unreachable ({type(exc).__name__}); skipping live chat E2E test."
        )

    try:
        yield raw_url
    finally:
        close_checkpointer()
        dispose_engine()


def test_chat_return_ticket_postgres_round_trip(live_test_postgres_db: str) -> None:
    _ = live_test_postgres_db
    suffix = uuid4().hex[:10]
    customer_id = f"e2e-cust-{suffix}"
    thread_id = f"e2e-thread-{suffix}"
    created_ticket_code: str | None = None

    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.ORDER_SUPPORT)
    )

    def _return_agent(messages: list[BaseMessage]) -> AIMessage:
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        tool_msgs = [m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)]
        if not tool_msgs:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {
                            "category": "return",
                            "order_number": "SR-2026-1001",
                            "summary": "Customer requested a return via live PostgreSQL E2E test.",
                        },
                        "id": f"e2e_call_{suffix}",
                        "type": "tool_call",
                    }
                ],
            )
        tool_payload = json.loads(str(tool_msgs[-1].content))
        code = tool_payload["ticket_code"]
        return AIMessage(content=f"Your return ticket {code} has been created.")

    agent = _ScriptedAgent(_return_agent)

    try:
        app = create_app()
        app.dependency_overrides[get_chat_service] = lambda: ChatService(
            graph_factory=lambda: build_chat_graph(
                rag_service=_FakeRAGService(),
                product_service=get_product_service(),
                order_service=get_order_service(),
                ticket_service=get_ticket_service(),
                checkpointer=get_checkpointer(),
                intent_classifier=classifier.as_runnable(),
                agent_model=agent.as_runnable(),
            ),
            checkpointer_factory=get_checkpointer,
        )

        with TestClient(app) as client:
            chat_resp = client.post(
                "/api/v1/chat",
                json={
                    "message": "Please open a return ticket for order SR-2026-1001.",
                    "thread_id": thread_id,
                    "customer_id": customer_id,
                },
            )
            assert chat_resp.status_code == 200
            body = chat_resp.json()
            assert body["thread_id"] == thread_id
            assert body["intent"] == "order_support"
            assert body["ticket_code"] is not None
            assert re.fullmatch(r"TCK-\d{4,}", body["ticket_code"]) is not None
            created_ticket_code = body["ticket_code"]

            # Verify persisted SupportTicket row via GET /api/v1/tickets.
            tickets_resp = client.get("/api/v1/tickets", params={"customer_id": customer_id})
            assert tickets_resp.status_code == 200
            tickets = tickets_resp.json()
            assert any(
                t["ticket_code"] == created_ticket_code and t["thread_id"] == thread_id
                for t in tickets
            )

            # Verify persisted conversation via GET /api/v1/threads/{thread_id}/history.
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

            # Cross-customer request against the same persisted thread returns HTTP 403.
            hijack_resp = client.post(
                "/api/v1/chat",
                json={
                    "message": "Show me that ticket.",
                    "thread_id": thread_id,
                    "customer_id": f"e2e-other-{suffix}",
                },
            )
            assert hijack_resp.status_code == 403
            assert hijack_resp.json() == {"detail": "Thread belongs to a different customer."}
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


def test_graph_module_preserves_strict_layer_boundaries() -> None:
    imported = _collect_resolved_imports(
        REPO_ROOT / "app" / "ai" / "graph.py",
        package_parts=("app", "ai"),
    )
    forbidden = (
        "fastapi",
        "starlette",
        "psycopg",
        "psycopg_pool",
        "sqlalchemy",
        "app.db",
        "app.repositories",
    )
    assert _find_forbidden_imports(imported, forbidden) == []


def test_dependencies_module_has_no_psycopg_imports_or_raw_checkpoint_sql() -> None:
    deps_path = REPO_ROOT / "app" / "api" / "dependencies.py"
    imported = _collect_resolved_imports(deps_path, package_parts=("app", "api"))
    assert (
        _find_forbidden_imports(
            imported,
            (
                "psycopg",
                "psycopg_pool",
                "app.repositories.checkpoint_owner",
                "app.ai.thread_ownership",
            ),
        )
        == []
    )

    source = deps_path.read_text(encoding="utf-8")
    assert "INSERT INTO checkpoints" not in source
    assert "FROM checkpoints" not in source
    assert "pg_try_advisory_lock" not in source

    assert not (REPO_ROOT / "app" / "ai" / "thread_ownership.py").exists()
    repositories_dir = REPO_ROOT / "app" / "repositories"
    assert not (repositories_dir / "checkpoint_owner.py").exists()
    for repo_file in sorted(repositories_dir.glob("*.py")):
        repo_imports = _collect_resolved_imports(repo_file, package_parts=("app", "repositories"))
        assert _find_forbidden_imports(repo_imports, ("app.ai",)) == []

    chat_svc = get_chat_service()
    assert isinstance(chat_svc, ChatService)


def test_chat_service_turn_coordination_times_out_with_chat_execution_error_and_503() -> None:
    saver = InMemorySaver()
    holder_entered = Event()
    release_holder = Event()

    class _BlockingGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = (config, kwargs)
            msg = str(input["messages"][0].content)
            if msg == "slow turn":
                holder_entered.set()
                assert release_holder.wait(timeout=10.0)
            return {
                "intent": IntentType.OUT_OF_SCOPE.value,
                "final_response": f"Done: {msg}",
                "ticket_code": None,
                "sources": [],
            }

    service = ChatService(
        graph=_BlockingGraph(),
        checkpointer=saver,
        turn_lock_timeout_seconds=0.1,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_holder = pool.submit(
            service.chat,
            ChatRequest(message="slow turn", thread_id="t-timeout-1", customer_id="cust-1"),
        )
        try:
            assert holder_entered.wait(timeout=2.0)
            # Cross-customer caller during an active turn still fast-fails with 403 (not 503).
            with TestClient(app) as client:
                hijack_resp = client.post(
                    "/api/v1/chat",
                    json={
                        "message": "cross-customer attempt",
                        "thread_id": "t-timeout-1",
                        "customer_id": "cust-other",
                    },
                )
            assert hijack_resp.status_code == 403
            assert hijack_resp.json() == {"detail": "Thread belongs to a different customer."}

            # Same-customer contender times out cleanly with ChatExecutionError / HTTP 503.
            with pytest.raises(ChatExecutionError):
                service.chat(
                    ChatRequest(
                        message="contender turn",
                        thread_id="t-timeout-1",
                        customer_id="cust-1",
                    )
                )
            with TestClient(app) as client:
                resp = client.post(
                    "/api/v1/chat",
                    json={
                        "message": "api contender",
                        "thread_id": "t-timeout-1",
                        "customer_id": "cust-1",
                    },
                )
            assert resp.status_code == 503
            assert resp.json() == {"detail": "Chat assistant service is temporarily unavailable."}
        finally:
            release_holder.set()
        holder_res = f_holder.result(timeout=5.0)
    assert holder_res.answer == "Done: slow turn"

    after_res = service.chat(
        ChatRequest(message="after release", thread_id="t-timeout-1", customer_id="cust-1")
    )
    assert after_res.answer == "Done: after release"


def test_blank_normal_branch_support_agent_persists_single_fallback_ai_message_across_turns() -> (
    None
):
    saver = InMemorySaver()
    seen_agent_histories: list[list[BaseMessage]] = []
    classifier = _ScriptedClassifier(
        lambda _msgs: IntentClassification(intent=IntentType.CATALOG_QUERY)
    )

    def _agent_fn(msgs: list[BaseMessage]) -> BaseMessage:
        seen_agent_histories.append(list(msgs))
        if len(seen_agent_histories) == 1:
            return AIMessage(content="   \n\t ")
        return AIMessage(content="Yes, we have monitors in stock.")

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=classifier.as_runnable(),
        agent_model=_ScriptedAgent(_agent_fn).as_runnable(),
    )
    config = RunnableConfig(
        configurable={"thread_id": "t-blank-single-ai", "customer_id": "cust-1"}
    )

    turn1 = graph.invoke({"messages": [HumanMessage(content="Any deals today?")]}, config=config)
    assert turn1["final_response"] == AGENT_SYNTHESIS_FALLBACK_RESPONSE
    turn1_ai_messages = [msg for msg in turn1["messages"] if isinstance(msg, AIMessage)]
    assert len(turn1_ai_messages) == 1
    assert turn1_ai_messages[0].content == AGENT_SYNTHESIS_FALLBACK_RESPONSE
    assert len(turn1["messages"]) == 2

    turn2 = graph.invoke(
        {"messages": [HumanMessage(content="Do you have monitors?")]},
        config=config,
    )
    assert turn2["final_response"] == "Yes, we have monitors in stock."
    turn2_history_ai = [msg for msg in seen_agent_histories[1] if isinstance(msg, AIMessage)]
    assert len(turn2_history_ai) == 1
    assert turn2_history_ai[0].content == AGENT_SYNTHESIS_FALLBACK_RESPONSE
    all_ai_messages = [msg for msg in turn2["messages"] if isinstance(msg, AIMessage)]
    assert [msg.content for msg in all_ai_messages] == [
        AGENT_SYNTHESIS_FALLBACK_RESPONSE,
        "Yes, we have monitors in stock.",
    ]
