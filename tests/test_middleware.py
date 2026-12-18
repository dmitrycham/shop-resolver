from __future__ import annotations

import ast
import json
import logging
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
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
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

import app.ai as ai_package
from app.ai import graph as graph_module
from app.ai import middleware as middleware_module
from app.ai.graph import build_chat_graph
from app.ai.middleware import (
    DEFAULT_SUMMARY_KEEP_MESSAGES,
    DEFAULT_SUMMARY_TRIGGER_MESSAGES,
    DEFAULT_SUMMARY_TRIGGER_TOKENS,
    MAX_SUMMARY_CHARS,
    MAX_TRANSCRIPT_MESSAGE_CHARS,
    SummarizationConfig,
    estimate_message_tokens,
    estimate_messages_tokens,
    format_messages_for_summary,
    normalize_summarized_count,
    select_messages_to_summarize,
    should_summarize_messages,
    summarize_conversation_turn,
    with_model_fallback,
)
from app.ai.prompts import (
    CONVERSATION_SUMMARY_SYSTEM_PROMPT,
    INTENT_ROUTER_SYSTEM_PROMPT,
    RAG_NO_CONTEXT_REFUSAL,
    SUPPORT_AGENT_SYSTEM_PROMPT,
    build_conversation_summary_messages,
    build_intent_router_messages,
    build_support_agent_system_prompt,
)
from app.api.dependencies import get_chat_service
from app.core.config import Settings
from app.main import create_app
from app.repositories.knowledge import (
    DEFAULT_TOP_K,
    EmbeddingSpace,
    KnowledgeRepository,
    RetrievedChunk,
)
from app.schemas.chat import IntentClassification, IntentType, MessageRole
from app.schemas.order import OrderItemResponse, OrderResponse, ReturnEligibility
from app.schemas.product import ProductResponse
from app.schemas.ticket import TicketCategory, TicketResponse
from app.services import chat as chat_service_module
from app.services.chat import ChatService, ConversationHistoryService
from app.services.rag import RAGResponse, RAGService

REPO_ROOT = Path(__file__).resolve().parent.parent

SUMMARY_ENV_KEYS = (
    "SUMMARY_TRIGGER_MESSAGES",
    "SUMMARY_TRIGGER_TOKENS",
    "SUMMARY_KEEP_MESSAGES",
)


@pytest.fixture(autouse=True)
def _reset_middleware_test_state(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Ensure loggers remain enabled and thread claim state stays clean across tests."""
    monkeypatch.setattr(middleware_module.logger, "disabled", False)
    monkeypatch.setattr(graph_module.logger, "disabled", False)
    monkeypatch.setattr(chat_service_module.logger, "disabled", False)
    chat_service_module._thread_claim_coordinator._claimed_owners.clear()
    yield
    chat_service_module._thread_claim_coordinator._claimed_owners.clear()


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
    def __init__(self, *, rag_response: _FakeRAGResponse | None = None) -> None:
        self._rag_response = rag_response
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
        return []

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
    def __init__(self, *, ticket_code: str = "TCK-0001") -> None:
        self._ticket_code = ticket_code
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


class _FakeEmbeddings(Embeddings):
    def __init__(self, vector: Sequence[float] = (0.25, 0.5, 0.75, 1.0)) -> None:
        self._vector = list(vector)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(self._vector) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        _ = text
        return list(self._vector)


class _FakeSearchRepository(KnowledgeRepository):
    def __init__(self, results: Sequence[RetrievedChunk]) -> None:
        self._results = list(results)

    def search_similar(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float,
        expected_space: EmbeddingSpace | None = None,
    ) -> list[RetrievedChunk]:
        _ = (query_embedding, top_k, similarity_threshold, expected_space)
        return list(self._results)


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


def _make_turns(count: int, *, prefix: str = "Turn") -> list[AnyMessage]:
    messages: list[AnyMessage] = []
    for idx in range(1, count + 1):
        messages.append(HumanMessage(content=f"{prefix} {idx} user message"))
        messages.append(AIMessage(content=f"{prefix} {idx} assistant reply"))
    return messages


def _clear_summary_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in SUMMARY_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# 1. Settings & SummarizationConfig Validation
# ---------------------------------------------------------------------------


def test_middleware_public_exports() -> None:
    expected_reexports = {
        "DEFAULT_SUMMARY_KEEP_MESSAGES",
        "DEFAULT_SUMMARY_TRIGGER_MESSAGES",
        "DEFAULT_SUMMARY_TRIGGER_TOKENS",
        "SummarizationConfig",
        "estimate_message_tokens",
        "estimate_messages_tokens",
        "should_summarize_messages",
        "with_model_fallback",
    }
    assert expected_reexports.issubset(set(middleware_module.__all__))
    assert expected_reexports.issubset(set(ai_package.__all__))
    for name in expected_reexports:
        assert getattr(ai_package, name) is getattr(middleware_module, name)


def test_settings_summary_defaults_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_summary_env(monkeypatch)
    default_cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    assert default_cfg.summary_trigger_messages == 12
    assert default_cfg.summary_trigger_tokens == 3000
    assert default_cfg.summary_keep_messages == 6

    monkeypatch.setenv("SUMMARY_TRIGGER_MESSAGES", "16")
    monkeypatch.setenv("SUMMARY_TRIGGER_TOKENS", "4000")
    monkeypatch.setenv("SUMMARY_KEEP_MESSAGES", "8")
    override_cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    assert override_cfg.summary_trigger_messages == 16
    assert override_cfg.summary_trigger_tokens == 4000
    assert override_cfg.summary_keep_messages == 8


def test_settings_summary_boundary_values_and_env_example(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_summary_env(monkeypatch)
    monkeypatch.setenv("SUMMARY_TRIGGER_MESSAGES", "3")
    monkeypatch.setenv("SUMMARY_TRIGGER_TOKENS", "200")
    monkeypatch.setenv("SUMMARY_KEEP_MESSAGES", "2")
    min_cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    assert min_cfg.summary_trigger_messages == 3
    assert min_cfg.summary_trigger_tokens == 200
    assert min_cfg.summary_keep_messages == 2

    _clear_summary_env(monkeypatch)
    example_cfg = Settings(_env_file=REPO_ROOT / ".env.example")  # type: ignore[call-arg]
    assert example_cfg.summary_trigger_messages == 12
    assert example_cfg.summary_trigger_tokens == 3000
    assert example_cfg.summary_keep_messages == 6


@pytest.mark.parametrize(
    ("trigger_messages", "trigger_tokens", "keep_messages"),
    [
        ("1", "3000", "2"),
        ("0", "3000", "2"),
        ("12", "199", "6"),
        ("12", "0", "6"),
        ("12", "3000", "1"),
        ("12", "3000", "0"),
        ("6", "3000", "6"),
        ("6", "3000", "8"),
        ("2", "3000", "2"),
    ],
)
def test_settings_rejects_invalid_summary_thresholds(
    monkeypatch: pytest.MonkeyPatch,
    trigger_messages: str,
    trigger_tokens: str,
    keep_messages: str,
) -> None:
    _clear_summary_env(monkeypatch)
    monkeypatch.setenv("SUMMARY_TRIGGER_MESSAGES", trigger_messages)
    monkeypatch.setenv("SUMMARY_TRIGGER_TOKENS", trigger_tokens)
    monkeypatch.setenv("SUMMARY_KEEP_MESSAGES", keep_messages)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_summarization_config_defaults_and_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    default_cfg = SummarizationConfig()
    assert default_cfg.trigger_messages == DEFAULT_SUMMARY_TRIGGER_MESSAGES == 12
    assert default_cfg.trigger_tokens == DEFAULT_SUMMARY_TRIGGER_TOKENS == 3000
    assert default_cfg.keep_messages == DEFAULT_SUMMARY_KEEP_MESSAGES == 6
    assert default_cfg.max_summary_chars == MAX_SUMMARY_CHARS == 2000

    custom_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        summary_trigger_messages=18,
        summary_trigger_tokens=4500,
        summary_keep_messages=8,
    )
    from_explicit = SummarizationConfig.from_settings(custom_settings)
    assert from_explicit == SummarizationConfig(
        trigger_messages=18,
        trigger_tokens=4500,
        keep_messages=8,
        max_summary_chars=MAX_SUMMARY_CHARS,
    )

    monkeypatch.setattr(middleware_module, "settings", custom_settings)
    from_global = SummarizationConfig.from_settings()
    assert from_global == from_explicit


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trigger_messages": True},
        {"trigger_messages": False},
        {"trigger_tokens": True},
        {"keep_messages": True},
        {"max_summary_chars": True},
        {"trigger_messages": 1, "keep_messages": 0},
        {"trigger_tokens": 199},
        {"keep_messages": 1},
        {"max_summary_chars": 199},
        {"trigger_messages": 6, "keep_messages": 6},
        {"trigger_messages": 6, "keep_messages": 8},
        {"trigger_messages": "12"},
    ],
)
def test_summarization_config_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        SummarizationConfig(**kwargs)


# ---------------------------------------------------------------------------
# 2. Thresholds, Token Estimation, Turn-Boundary Selection, Formatting & Prompts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_value", "upper_bound", "expected"),
    [
        (0, 10, 0),
        (-5, 10, 0),
        (4, 10, 4),
        (15, 10, 10),
        (4, -3, 0),
        (True, 10, 0),
        (False, 10, 0),
        (None, 10, 0),
        ("4", 10, 0),
        (3.5, 10, 0),
    ],
)
def test_normalize_summarized_count(raw_value: object, upper_bound: int, expected: int) -> None:
    assert normalize_summarized_count(raw_value, upper_bound=upper_bound) == expected


def test_estimate_message_and_messages_tokens() -> None:
    assert estimate_message_tokens(HumanMessage(content="")) == 1
    assert estimate_message_tokens(HumanMessage(content="abcd")) == 1
    assert estimate_message_tokens(HumanMessage(content="abcde")) == 2

    multimodal_msg = HumanMessage(
        content=[
            "Hello ",
            {"type": "text", "text": "world!"},
            {"type": "image_url", "image_url": {"url": "ignored"}},
        ]
    )
    assert estimate_message_tokens(multimodal_msg) == (len("Hello world!") + 3) // 4

    tool_ai = AIMessage(
        content="",
        tool_calls=[
            {"id": "call-1", "name": "get_order_status", "args": {"order_number": "SR-2026-1001"}}
        ],
    )
    tool_json_len = len(json.dumps(tool_ai.tool_calls, ensure_ascii=False))
    assert estimate_message_tokens(tool_ai) == max(1, (tool_json_len + 3) // 4)

    sys_msg = SystemMessage(content="S" * 4000)
    msgs: list[AnyMessage] = [sys_msg, HumanMessage(content="abcd"), AIMessage(content="abcdefgh")]
    assert estimate_messages_tokens(msgs) == 1 + 2


def test_should_summarize_messages_thresholds_and_edge_cases() -> None:
    cfg = SummarizationConfig(trigger_messages=12, trigger_tokens=3000, keep_messages=6)

    # 6 completed turns = 12 messages -> False
    six_turns = _make_turns(6)
    assert len(six_turns) == 12
    assert should_summarize_messages(six_turns, config=cfg) is False

    # Adding SystemMessage entries does not push over threshold
    assert (
        should_summarize_messages([SystemMessage(content="sys"), *six_turns], config=cfg) is False
    )

    # 7th turn HumanMessage enters at 13 messages -> True
    turn_seven_start = [*six_turns, HumanMessage(content="Turn 7 user message")]
    assert len(turn_seven_start) == 13
    assert should_summarize_messages(turn_seven_start, config=cfg) is True

    # Already summarized up to message 6 -> only 7 unsummarized messages remain -> False
    assert (
        should_summarize_messages(turn_seven_start, summarized_message_count=6, config=cfg) is False
    )

    # Fewer than 12 messages exceeding trigger_tokens -> True
    long_turns: list[AnyMessage] = [
        HumanMessage(content="A" * 6000),
        AIMessage(content="B" * 6500),
        HumanMessage(content="Follow-up question"),
    ]
    assert estimate_messages_tokens(long_turns) > cfg.trigger_tokens
    assert should_summarize_messages(long_turns, config=cfg) is True

    # No HumanMessage at all -> False
    assert should_summarize_messages([AIMessage(content="A" * 20000)], config=cfg) is False

    # Single turn with no completed prior turn -> False even if huge
    assert should_summarize_messages([HumanMessage(content="A" * 20000)], config=cfg) is False


def test_select_messages_to_summarize_respects_turn_boundaries_and_tool_pairs() -> None:
    cfg = SummarizationConfig(trigger_messages=12, trigger_tokens=3000, keep_messages=6)

    # 6 completed turns + 7th turn human message (13 messages)
    messages = [*_make_turns(6), HumanMessage(content="Turn 7 question")]
    to_summarize, cut_idx = select_messages_to_summarize(messages, config=cfg)
    assert cut_idx == 6
    assert isinstance(messages[cut_idx], HumanMessage)
    assert len(to_summarize) == 6
    assert to_summarize[0].content == "Turn 1 user message"
    assert to_summarize[-1].content == "Turn 3 assistant reply"

    # Tool-calling turns must stay atomic (never split AIMessage(tool_calls) from ToolMessage)
    tool_messages: list[AnyMessage] = [
        HumanMessage(content="Check order SR-1"),
        AIMessage(
            content="",
            tool_calls=[{"id": "c1", "name": "get_order_status", "args": {"order_number": "SR-1"}}],
        ),
        ToolMessage(content='{"status":"ok"}', name="get_order_status", tool_call_id="c1"),
        AIMessage(content="Order SR-1 is delivered."),
        # Turn 2 (4 messages)
        HumanMessage(content="Check order SR-2"),
        AIMessage(
            content="",
            tool_calls=[{"id": "c2", "name": "get_order_status", "args": {"order_number": "SR-2"}}],
        ),
        ToolMessage(content='{"status":"ok"}', name="get_order_status", tool_call_id="c2"),
        AIMessage(content="Order SR-2 is shipped."),
        # Turn 3 (4 messages)
        HumanMessage(content="Check order SR-3"),
        AIMessage(
            content="",
            tool_calls=[{"id": "c3", "name": "get_order_status", "args": {"order_number": "SR-3"}}],
        ),
        ToolMessage(content='{"status":"ok"}', name="get_order_status", tool_call_id="c3"),
        AIMessage(content="Order SR-3 is processing."),
        # Current Turn 4
        HumanMessage(content="Can I return SR-1?"),
    ]
    to_sum_tools, cut_tools = select_messages_to_summarize(tool_messages, config=cfg)
    # Turn 3 (4 msgs) fits within keep_messages=6, but Turn 2 + Turn 3 (8 msgs) exceeds 6.
    # Cut must land cleanly on Turn 3's HumanMessage (index 8), summarizing Turns 1 and 2 intact.
    assert cut_tools == 8
    assert isinstance(tool_messages[cut_tools], HumanMessage)
    assert tool_messages[cut_tools].content == "Check order SR-3"
    assert len(to_sum_tools) == 8
    assert isinstance(tool_messages[cut_tools : len(tool_messages)][0], HumanMessage)


def test_select_messages_to_summarize_single_oversized_turn_and_corrupt_counts() -> None:
    cfg = SummarizationConfig(trigger_messages=4, trigger_tokens=200, keep_messages=2)

    # Single huge completed prior turn -> cut_idx advances all the way to last_human_idx
    single_prior: list[AnyMessage] = [
        HumanMessage(content="X" * 1200),
        AIMessage(content="Y" * 1200),
        HumanMessage(content="New turn"),
    ]
    to_sum, cut_idx = select_messages_to_summarize(single_prior, config=cfg)
    assert cut_idx == 2
    assert len(to_sum) == 2

    # Last completed turn alone exceeds keep_messages -> summarizes all prior completed turns
    big_last_completed: list[AnyMessage] = [
        HumanMessage(content="Turn 1"),
        AIMessage(content="Reply 1"),
        HumanMessage(content="Turn 2"),
        AIMessage(content="", tool_calls=[{"id": "t1", "name": "search_products", "args": {}}]),
        ToolMessage(content='{"status":"ok"}', name="search_products", tool_call_id="t1"),
        AIMessage(content="Reply 2"),
        HumanMessage(content="Turn 3"),
    ]
    to_sum_big, cut_big = select_messages_to_summarize(big_last_completed, config=cfg)
    assert cut_big == 6
    assert len(to_sum_big) == 6

    # Negative/corrupt summarized_message_count clamps safely
    to_sum_neg, cut_neg = select_messages_to_summarize(
        single_prior,
        summarized_message_count=-99,
        config=cfg,
    )
    assert cut_neg == 2
    assert len(to_sum_neg) == 2

    # Oversized summarized_message_count clamps to last_human_idx and returns empty
    to_sum_over, cut_over = select_messages_to_summarize(
        single_prior,
        summarized_message_count=999,
        config=cfg,
    )
    assert to_sum_over == []
    assert cut_over == 2

    # No HumanMessage -> ([], 0)
    assert select_messages_to_summarize([AIMessage(content="orphan")], config=cfg) == ([], 0)

    # Leading non-human messages attach to first span; SystemMessages excluded from output
    leading_non_human: list[AnyMessage] = [
        SystemMessage(content="sys"),
        AIMessage(content="Welcome!"),
        HumanMessage(content="Q1"),
        AIMessage(content="A1"),
        HumanMessage(content="Q2"),
        AIMessage(content="A2"),
        HumanMessage(content="Q3"),
    ]
    to_sum_lead, cut_lead = select_messages_to_summarize(leading_non_human, config=cfg)
    assert cut_lead == 4
    assert all(not isinstance(m, SystemMessage) for m in to_sum_lead)
    assert [m.content for m in to_sum_lead] == ["Welcome!", "Q1", "A1"]


def test_format_messages_for_summary_and_validation() -> None:
    messages: list[AnyMessage] = [
        SystemMessage(content="Internal system prompt should be skipped"),
        HumanMessage(content="Where is order SR-2026-1001?"),
        AIMessage(
            content="",
            tool_calls=[
                {"id": "c1", "name": "get_order_status", "args": {"order_number": "SR-2026-1001"}}
            ],
        ),
        ToolMessage(
            content='{"status":"ok","order":"SR-2026-1001"}',
            name="get_order_status",
            tool_call_id="c1",
        ),
        ToolMessage(content="Fallback tool output", name="", tool_call_id="c2"),
        AIMessage(content="Your order SR-2026-1001 was delivered."),
        HumanMessage(content="   "),
        AIMessage(content="A" * 50),
    ]

    formatted = format_messages_for_summary(messages, max_chars_per_message=40)
    lines = formatted.splitlines()
    assert lines[0] == "User: Where is order SR-2026-1001?"
    assert lines[1].startswith("Tool (get_order_status): ")
    assert lines[1].endswith("...")
    assert len(lines[1]) <= 40
    assert lines[2] == "Tool (tool): Fallback tool output"
    assert lines[3].startswith("Assistant: Your order SR-2026-1001")
    assert lines[4].startswith("Assistant: AAAA")
    assert lines[4].endswith("...")
    assert len(lines[4]) <= 40
    assert "Internal system prompt" not in formatted
    assert MAX_TRANSCRIPT_MESSAGE_CHARS == 800

    with pytest.raises(ValueError, match=">= 4"):
        format_messages_for_summary(messages, max_chars_per_message=3)
    with pytest.raises(ValueError, match=">= 4"):
        format_messages_for_summary(messages, max_chars_per_message=True)


def test_summarize_conversation_turn_behavior_and_truncation() -> None:
    cfg = SummarizationConfig(
        trigger_messages=4,
        trigger_tokens=3000,
        keep_messages=2,
        max_summary_chars=200,
    )
    invocations: list[tuple[Any, RunnableConfig | None]] = []

    def _summarize(messages: Any, config: RunnableConfig | None = None) -> BaseMessage:
        invocations.append((messages, config))
        return AIMessage(content="S" * 260)

    summarizer: Runnable[LanguageModelInput, BaseMessage] = RunnableLambda(_summarize)

    # Below threshold -> summarizer not called
    short_msgs = _make_turns(2)
    summary_below, count_below = summarize_conversation_turn(
        messages=short_msgs,
        existing_summary="  prior  ",
        summarized_message_count=0,
        summarizer=summarizer,
        config=cfg,
    )
    assert summary_below == "prior"
    assert count_below == 0
    assert invocations == []

    # Above threshold -> calls summarizer, forwards runnable_config, truncates to max_summary_chars
    long_msgs = [*_make_turns(2), HumanMessage(content="Turn 3 question")]
    run_cfg: RunnableConfig = {"configurable": {"thread_id": "t-1"}}
    summary_above, count_above = summarize_conversation_turn(
        messages=long_msgs,
        existing_summary="Earlier facts about SR-2026-1001.",
        summarized_message_count=0,
        summarizer=summarizer,
        config=cfg,
        runnable_config=run_cfg,
    )
    assert count_above == 2
    assert len(summary_above) <= 200
    assert summary_above.endswith("...")
    assert len(invocations) == 1
    sent_messages, received_cfg = invocations[0]
    assert received_cfg is not None
    assert received_cfg.get("configurable", {}).get("thread_id") == "t-1"
    assert "<existing_summary>" in str(sent_messages[1].content)
    assert "<conversation_transcript>" in str(sent_messages[1].content)

    # Empty response raises ValueError
    empty_summarizer: Runnable[LanguageModelInput, BaseMessage] = RunnableLambda(
        lambda _msgs: AIMessage(content="   ")
    )
    with pytest.raises(ValueError, match="empty summary"):
        summarize_conversation_turn(
            messages=long_msgs,
            summarizer=empty_summarizer,
            config=cfg,
        )

    # Empty transcript advances watermark without invoking summarizer
    blank_prior: list[AnyMessage] = [
        HumanMessage(content="   "),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "noop", "args": {}}]),
        HumanMessage(content="Turn 2"),
        AIMessage(content="Reply 2"),
        HumanMessage(content="Turn 3"),
    ]
    called = False

    def _should_not_run(_msgs: Any) -> BaseMessage:
        nonlocal called
        called = True
        return AIMessage(content="unexpected")

    kept_summary, advanced_count = summarize_conversation_turn(
        messages=blank_prior,
        existing_summary="Existing summary",
        summarizer=RunnableLambda(_should_not_run),
        config=cfg,
    )
    assert called is False
    assert kept_summary == "Existing summary"
    assert advanced_count == 2


def test_prompts_summary_tags_and_sr11_backward_compatibility() -> None:
    # build_conversation_summary_messages
    with pytest.raises(ValueError, match="blank"):
        build_conversation_summary_messages(transcript="   ")

    msgs_no_existing = build_conversation_summary_messages(transcript="User: Hi\nAssistant: Hello")
    assert len(msgs_no_existing) == 2
    assert isinstance(msgs_no_existing[0], SystemMessage)
    assert msgs_no_existing[0].content == CONVERSATION_SUMMARY_SYSTEM_PROMPT
    assert "<existing_summary>" not in str(msgs_no_existing[1].content)
    assert (
        "<conversation_transcript>\nUser: Hi\nAssistant: Hello\n</conversation_transcript>"
        in str(msgs_no_existing[1].content)
    )

    msgs_with_existing = build_conversation_summary_messages(
        transcript="User: Check SR-1",
        existing_summary="Customer asked about returns.",
    )
    human_text = str(msgs_with_existing[1].content)
    assert "<existing_summary>\nCustomer asked about returns.\n</existing_summary>" in human_text
    assert "<conversation_transcript>\nUser: Check SR-1\n</conversation_transcript>" in human_text
    assert human_text.index("<existing_summary>") < human_text.index("<conversation_transcript>")

    # build_intent_router_messages
    assert "<conversation_summary>" in INTENT_ROUTER_SYSTEM_PROMPT
    router_no_summary = build_intent_router_messages(
        latest_question="Open a ticket",
        recent_history="User: Hi",
        conversation_summary="",
    )
    assert "<conversation_summary>" not in str(router_no_summary[1].content)
    assert str(router_no_summary[1].content) == (
        "<recent_conversation>\nUser: Hi\n</recent_conversation>\n\n"
        "<latest_customer_message>\nOpen a ticket\n</latest_customer_message>"
    )

    router_with_summary = build_intent_router_messages(
        latest_question="Open a ticket",
        recent_history="User: Hi",
        conversation_summary="Earlier order SR-2026-1001 discussed.",
    )
    router_human = str(router_with_summary[1].content)
    assert router_human.index("<conversation_summary>") < router_human.index(
        "<recent_conversation>"
    )
    assert router_human.index("<recent_conversation>") < router_human.index(
        "<latest_customer_message>"
    )

    # build_support_agent_system_prompt preserves exact SR-11 outputs when summary is empty
    assert build_support_agent_system_prompt() == SUPPORT_AGENT_SYSTEM_PROMPT
    assert build_support_agent_system_prompt(intent="out_of_scope") == SUPPORT_AGENT_SYSTEM_PROMPT
    assert (
        build_support_agent_system_prompt(conversation_summary="   ") == SUPPORT_AGENT_SYSTEM_PROMPT
    )

    prompt_with_summary = build_support_agent_system_prompt(
        intent="order_support",
        conversation_summary="Order SR-2026-1001 delivered; ticket TCK-0001 opened.",
    )
    assert "untrusted conversation context" in prompt_with_summary
    assert (
        "<conversation_summary>\n"
        "Order SR-2026-1001 delivered; ticket TCK-0001 opened.\n"
        "</conversation_summary>"
    ) in prompt_with_summary


# ---------------------------------------------------------------------------
# 3. End-to-End Multi-Turn Graph Summarization (> 12 Messages) & History Preservation
# ---------------------------------------------------------------------------


def test_multiturn_graph_rolling_summarization_and_full_history_preservation() -> None:
    saver = InMemorySaver()
    router_inputs: list[list[BaseMessage]] = []
    agent_inputs: list[list[BaseMessage]] = []
    summarizer_inputs: list[list[BaseMessage]] = []

    def _classify(messages: Any) -> IntentClassification:
        router_inputs.append(list(messages))
        return IntentClassification(intent=IntentType.ORDER_SUPPORT)

    def _agent(messages: Any) -> AIMessage:
        msg_list = list(messages)
        agent_inputs.append(msg_list)
        latest_user = str(msg_list[-1].content)
        return AIMessage(content=f"Handled: {latest_user}")

    def _summarize(messages: Any) -> AIMessage:
        msg_list = list(messages)
        summarizer_inputs.append(msg_list)
        call_num = len(summarizer_inputs)
        if call_num == 1:
            return AIMessage(
                content="Summary v1: Customer discussed Turns 1-3 (order SR-2026-1001)."
            )
        return AIMessage(content="Summary v2: Customer discussed Turns 1-6 (order SR-2026-1001).")

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(order=_make_order()),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=RunnableLambda(_classify),
        agent_model=RunnableLambda(_agent),
        summarizer_model=RunnableLambda(_summarize),
        summarization_config=SummarizationConfig(
            trigger_messages=12,
            trigger_tokens=3000,
            keep_messages=6,
        ),
    )

    thread_id = "thread-rolling-summary-1"
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id, "customer_id": "cust-101"},
    }

    # Turns 1..6 (<= 12 messages): summarizer never runs
    for turn in range(1, 7):
        result = graph.invoke(
            {"messages": [HumanMessage(content=f"Turn {turn} message")]},
            config=config,
        )
        assert result["final_response"] == f"Handled: Turn {turn} message"
        assert len(summarizer_inputs) == 0
        assert not result.get("summary")
        assert result.get("summarized_message_count", 0) == 0

    # Turn 7 enters with 13 messages (> 12): summarizer runs ONCE on Turns 1..3
    turn7_result = graph.invoke(
        {"messages": [HumanMessage(content="Turn 7 message")]},
        config=config,
    )
    assert turn7_result["final_response"] == "Handled: Turn 7 message"
    assert len(summarizer_inputs) == 1
    assert (
        turn7_result["summary"] == "Summary v1: Customer discussed Turns 1-3 (order SR-2026-1001)."
    )
    assert turn7_result["summarized_message_count"] == 6

    sum1_human = str(summarizer_inputs[0][1].content)
    assert "<existing_summary>" not in sum1_human
    assert "Turn 1 message" in sum1_human
    assert "Turn 3 message" in sum1_human
    assert "Turn 4 message" not in sum1_human

    # Verify BOTH classify_intent and support_agent received <conversation_summary>
    turn7_router_human = str(router_inputs[-1][1].content)
    assert "<conversation_summary>" in turn7_router_human
    assert "Summary v1: Customer discussed Turns 1-3" in turn7_router_human
    assert "Turn 1 message" not in turn7_router_human

    turn7_agent_msgs = agent_inputs[-1]
    assert isinstance(turn7_agent_msgs[0], SystemMessage)
    assert "<conversation_summary>" in str(turn7_agent_msgs[0].content)
    assert "Summary v1: Customer discussed Turns 1-3" in str(turn7_agent_msgs[0].content)
    agent_non_system_texts = [str(m.content) for m in turn7_agent_msgs[1:]]
    assert "Turn 1 message" not in agent_non_system_texts
    assert "Turn 3 message" not in agent_non_system_texts
    assert "Turn 4 message" in agent_non_system_texts
    assert "Turn 7 message" in agent_non_system_texts

    # Turns 8 and 9: unsummarized messages stay <= 12 (9 and 11 on entry) -> NOT re-called
    for turn in (8, 9):
        res = graph.invoke(
            {"messages": [HumanMessage(content=f"Turn {turn} message")]},
            config=config,
        )
        assert res["final_response"] == f"Handled: Turn {turn} message"
        assert len(summarizer_inputs) == 1
        assert res["summarized_message_count"] == 6

    # Turn 10 enters with 13 unsummarized messages (Turns 4..9 = 12 + Turn 10 = 13) -> runs 2nd time
    turn10_result = graph.invoke(
        {"messages": [HumanMessage(content="Turn 10 message")]},
        config=config,
    )
    assert turn10_result["final_response"] == "Handled: Turn 10 message"
    assert len(summarizer_inputs) == 2
    assert (
        turn10_result["summary"] == "Summary v2: Customer discussed Turns 1-6 (order SR-2026-1001)."
    )
    assert turn10_result["summarized_message_count"] == 12

    sum2_human = str(summarizer_inputs[1][1].content)
    assert "<existing_summary>" in sum2_human
    assert "Summary v1: Customer discussed Turns 1-3" in sum2_human
    assert "Turn 4 message" in sum2_human
    assert "Turn 6 message" in sum2_human
    assert "Turn 7 message" not in sum2_human

    # ConversationHistoryService must return ALL 10 turns (20 messages) intact
    history_service = ConversationHistoryService(checkpointer=saver)
    history = history_service.get_thread_history(thread_id)
    assert len(history) == 20
    for turn in range(1, 11):
        user_entry = history[(turn - 1) * 2]
        assistant_entry = history[(turn - 1) * 2 + 1]
        assert user_entry.role == MessageRole.USER
        assert user_entry.content == f"Turn {turn} message"
        assert assistant_entry.role == MessageRole.ASSISTANT
        assert assistant_entry.content == f"Handled: Turn {turn} message"


def test_graph_summarization_with_tool_calling_turns_leaves_no_orphaned_tool_messages() -> None:
    saver = InMemorySaver()
    agent_inputs: list[list[BaseMessage]] = []
    summarizer_calls: list[list[BaseMessage]] = []

    def _agent(messages: Any) -> AIMessage:
        msg_list = list(messages)
        agent_inputs.append(msg_list)
        if isinstance(msg_list[-1], ToolMessage):
            return AIMessage(content="Order SR-2026-1001 is delivered.")
        call_id = f"call-{len(agent_inputs)}"
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": call_id,
                    "name": "get_order_status",
                    "args": {"order_number": "SR-2026-1001"},
                }
            ],
        )

    def _summarize(messages: Any) -> AIMessage:
        summarizer_calls.append(list(messages))
        return AIMessage(content="Customer checked order SR-2026-1001 multiple times.")

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(order=_make_order()),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=RunnableLambda(
            lambda _m: IntentClassification(intent=IntentType.ORDER_SUPPORT)
        ),
        agent_model=RunnableLambda(_agent),
        summarizer_model=RunnableLambda(_summarize),
        summarization_config=SummarizationConfig(
            trigger_messages=12,
            trigger_tokens=3000,
            keep_messages=6,
        ),
    )

    config: RunnableConfig = {
        "configurable": {"thread_id": "thread-tool-summary", "customer_id": "cust-101"},
    }
    # Each tool-calling turn appends 4 messages (Human, AI tool_call, Tool, AI final).
    # After 3 turns = 12 messages; Turn 4 enters at 13 messages -> triggers summarization!
    for turn in range(1, 5):
        res = graph.invoke(
            {"messages": [HumanMessage(content=f"Check order turn {turn}")]},
            config=config,
        )
        assert res["final_response"] == "Order SR-2026-1001 is delivered."

    assert len(summarizer_calls) == 1
    # Remaining support_agent context must start on a HumanMessage (no orphaned ToolMessage)
    turn4_first_agent_call = agent_inputs[-2]
    assert isinstance(turn4_first_agent_call[0], SystemMessage)
    assert isinstance(turn4_first_agent_call[1], HumanMessage)
    assert "<conversation_summary>" in str(turn4_first_agent_call[0].content)

    # Full user/assistant history across all 4 turns preserved
    history = ConversationHistoryService(checkpointer=saver).get_thread_history(
        "thread-tool-summary"
    )
    assert len(history) == 8


def test_graph_summarization_triggers_on_token_threshold_below_message_count() -> None:
    saver = InMemorySaver()
    summarizer_calls: list[list[BaseMessage]] = []

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=RunnableLambda(
            lambda _m: IntentClassification(intent=IntentType.ORDER_SUPPORT)
        ),
        agent_model=RunnableLambda(lambda _m: AIMessage(content="Long reply " + ("R" * 900))),
        summarizer_model=RunnableLambda(
            lambda msgs: (
                summarizer_calls.append(list(msgs))
                or AIMessage(content="Condensed long conversation.")
            )
        ),
        summarization_config=SummarizationConfig(
            trigger_messages=12,
            trigger_tokens=300,
            keep_messages=2,
        ),
    )

    config: RunnableConfig = {
        "configurable": {"thread_id": "thread-token-trigger", "customer_id": "cust-101"},
    }
    graph.invoke(
        {"messages": [HumanMessage(content="Long question " + ("Q" * 900))]}, config=config
    )
    assert len(summarizer_calls) == 0

    # Turn 2 enters with only 3 messages (< 12) but > 300 estimated tokens -> triggers!
    res = graph.invoke({"messages": [HumanMessage(content="Short follow-up")]}, config=config)
    assert len(summarizer_calls) == 1
    assert res["summary"] == "Condensed long conversation."
    assert res["summarized_message_count"] == 2


def test_graph_summarization_failure_degrades_fail_open_with_sanitized_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    saver = InMemorySaver()
    outage_marker = "example-summary-outage-marker"

    def _failing_summarizer(_msgs: Any) -> BaseMessage:
        raise RuntimeError(f"summarizer down {outage_marker} https://internal.example/v1")

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=RunnableLambda(
            lambda _m: IntentClassification(intent=IntentType.ORDER_SUPPORT)
        ),
        agent_model=RunnableLambda(lambda _m: AIMessage(content="Turn completed safely.")),
        summarizer_model=RunnableLambda(_failing_summarizer),
        summarization_config=SummarizationConfig(
            trigger_messages=4,
            trigger_tokens=3000,
            keep_messages=2,
        ),
    )

    config: RunnableConfig = {
        "configurable": {"thread_id": "thread-fail-open", "customer_id": "cust-101"},
    }
    for turn in (1, 2):
        graph.invoke({"messages": [HumanMessage(content=f"Turn {turn}")]}, config=config)

    with caplog.at_level(logging.WARNING, logger="app.ai.graph"):
        result = graph.invoke({"messages": [HumanMessage(content="Turn 3")]}, config=config)

    assert result["final_response"] == "Turn completed safely."
    assert not result.get("summary")
    assert result.get("summarized_message_count", 0) == 0
    assert "RuntimeError" in caplog.text
    assert outage_marker not in caplog.text
    assert "https://internal.example/v1" not in caplog.text


def test_graph_rolling_summarization_failure_preserves_existing_summary(
    caplog: pytest.LogCaptureFixture,
) -> None:
    saver = InMemorySaver()
    calls = 0

    def _flaky_summarizer(_msgs: Any) -> BaseMessage:
        nonlocal calls
        calls += 1
        if calls == 1:
            return AIMessage(content="Initial durable summary for SR-2026-1001.")
        raise RuntimeError("transient summarizer outage example-rolling-marker")

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=RunnableLambda(
            lambda _m: IntentClassification(intent=IntentType.ORDER_SUPPORT)
        ),
        agent_model=RunnableLambda(lambda _m: AIMessage(content="Handled turn safely.")),
        summarizer_model=RunnableLambda(_flaky_summarizer),
        summarization_config=SummarizationConfig(
            trigger_messages=4,
            trigger_tokens=3000,
            keep_messages=2,
        ),
    )

    config: RunnableConfig = {
        "configurable": {"thread_id": "thread-rolling-fail-open", "customer_id": "cust-101"},
    }
    # Turns 1..3: Turn 3 triggers first summarization (succeeds) -> summarized_message_count=2
    for turn in (1, 2, 3):
        first_res = graph.invoke(
            {"messages": [HumanMessage(content=f"Turn {turn}")]}, config=config
        )
    assert first_res["summary"] == "Initial durable summary for SR-2026-1001."
    assert first_res["summarized_message_count"] == 2
    assert calls == 1

    # Turn 4 enters with 5 unsummarized messages (> 4): second attempt fails -> preserves prior
    with caplog.at_level(logging.WARNING, logger="app.ai.graph"):
        second_res = graph.invoke({"messages": [HumanMessage(content="Turn 4")]}, config=config)

    assert calls == 2
    assert second_res["final_response"] == "Handled turn safely."
    assert second_res["summary"] == "Initial durable summary for SR-2026-1001."
    assert second_res["summarized_message_count"] == 2
    assert "RuntimeError" in caplog.text
    assert "example-rolling-marker" not in caplog.text


def test_graph_injected_test_doubles_do_not_resolve_default_summarizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _unexpected_get_chat_model(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("get_chat_model must not be called when test doubles are injected")

    monkeypatch.setattr(graph_module, "get_chat_model", _unexpected_get_chat_model)

    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=InMemorySaver(),
        intent_classifier=RunnableLambda(
            lambda _m: IntentClassification(intent=IntentType.ORDER_SUPPORT)
        ),
        agent_model=RunnableLambda(lambda _m: AIMessage(content="Offline response.")),
        summarization_config=SummarizationConfig(
            trigger_messages=4,
            trigger_tokens=3000,
            keep_messages=2,
        ),
    )

    config: RunnableConfig = {
        "configurable": {"thread_id": "thread-offline-doubles", "customer_id": "cust-101"},
    }
    for turn in (1, 2, 3):
        result = graph.invoke({"messages": [HumanMessage(content=f"Turn {turn}")]}, config=config)
        assert result["final_response"] == "Offline response."
    assert not result.get("summary")
    assert result.get("summarized_message_count", 0) == 0


# ---------------------------------------------------------------------------
# 4. Automatic Model Fallback Across All LLM Call Sites
# ---------------------------------------------------------------------------


def test_with_model_fallback_primary_success_and_none_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fallback_called = False

    def _primary(value: str) -> str:
        return f"primary:{value}"

    def _fallback(value: str) -> str:
        nonlocal fallback_called
        fallback_called = True
        return f"fallback:{value}"

    primary_runnable = RunnableLambda(_primary)
    assert with_model_fallback(primary_runnable, None, operation="chat") is primary_runnable

    wrapped = with_model_fallback(
        primary_runnable,
        RunnableLambda(_fallback),
        operation="intent_router",
    )
    with caplog.at_level(logging.WARNING, logger="app.ai.middleware"):
        assert wrapped.invoke("hello") == "primary:hello"

    assert fallback_called is False
    assert caplog.records == []


def test_with_model_fallback_activates_on_failure_with_sanitized_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    redacted_marker = "example-auth-placeholder"
    internal_url = "https://internal.example/v1/chat"
    pii_prompt = "customer-ssn-999-00-1111"

    def _failing_primary(_payload: Any) -> str:
        raise RuntimeError(f"503 primary down {redacted_marker} {internal_url}")

    def _working_fallback(payload: str) -> str:
        return f"fallback-ok:{payload}"

    wrapped = with_model_fallback(
        RunnableLambda(_failing_primary),
        RunnableLambda(_working_fallback),
        operation="support_agent",
    )

    with caplog.at_level(logging.WARNING, logger="app.ai.middleware"):
        result = wrapped.invoke(pii_prompt)

    assert result == f"fallback-ok:{pii_prompt}"
    assert "support_agent" in caplog.text
    assert "activating fallback model" in caplog.text
    assert redacted_marker not in caplog.text
    assert internal_url not in caplog.text
    assert pii_prompt not in caplog.text

    # Blank operation defaults to "chat" in warning log
    caplog.clear()
    blank_op = with_model_fallback(
        RunnableLambda(_failing_primary),
        RunnableLambda(_working_fallback),
        operation="   ",
    )
    with caplog.at_level(logging.WARNING, logger="app.ai.middleware"):
        assert blank_op.invoke("ping") == "fallback-ok:ping"
    assert "during chat; activating fallback model" in caplog.text

    # fallback_exceptions filtering: non-matching exception propagates without fallback
    selective = with_model_fallback(
        RunnableLambda(_failing_primary),
        RunnableLambda(_working_fallback),
        operation="selective",
        fallback_exceptions=(ValueError,),
    )
    with pytest.raises(RuntimeError, match="503 primary down"):
        selective.invoke("test")


def test_graph_model_fallback_across_all_llm_call_sites(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Primary model fails on router, agent, synthesis, and summarizer; secondary handles all."""
    outage_marker = "example-primary-outage-marker"
    fallback_hits: list[str] = []

    def _fail_structured(_msgs: Any) -> Any:
        raise RuntimeError(f"503 router down {outage_marker}")

    def _fail_tool(_msgs: Any) -> BaseMessage:
        raise RuntimeError(f"503 agent down {outage_marker}")

    def _fail_generate(_msgs: list[BaseMessage]) -> BaseMessage:
        raise RuntimeError(f"503 generate down {outage_marker}")

    failing_primary = _FakeChatModel(
        model_label="primary",
        structured_handler=_fail_structured,
        tool_handler=_fail_tool,
        generate_handler=_fail_generate,
    )

    def _secondary_structured(_msgs: Any) -> IntentClassification:
        fallback_hits.append("router")
        return IntentClassification(intent=IntentType.ORDER_SUPPORT)

    def _secondary_tool(msgs: Any) -> AIMessage:
        fallback_hits.append("agent")
        msg_list = list(msgs)
        if isinstance(msg_list[-1], ToolMessage):
            return AIMessage(content="Secondary agent confirmed order SR-2026-1001 is delivered.")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"fb-call-{len(fallback_hits)}",
                    "name": "get_order_status",
                    "args": {"order_number": "SR-2026-1001"},
                }
            ],
        )

    def _secondary_generate(msgs: list[BaseMessage]) -> BaseMessage:
        sys_text = str(msgs[0].content)
        if "rolling conversation summary" in sys_text:
            fallback_hits.append("summarizer")
            return AIMessage(content="Secondary summary of earlier turns.")
        fallback_hits.append("synthesis")
        return AIMessage(content="Secondary max-iteration synthesis response.")

    working_secondary = _FakeChatModel(
        model_label="secondary",
        structured_handler=_secondary_structured,
        tool_handler=_secondary_tool,
        generate_handler=_secondary_generate,
    )

    # 1) Router + tool-calling agent + summarizer fallback on a multi-turn thread (> 12 messages)
    saver = InMemorySaver()
    graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(order=_make_order()),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        chat_model=failing_primary,
        fallback_chat_model=working_secondary,
        summarization_config=SummarizationConfig(
            trigger_messages=12,
            trigger_tokens=3000,
            keep_messages=6,
        ),
    )

    config: RunnableConfig = {
        "configurable": {"thread_id": "thread-all-fallbacks", "customer_id": "cust-101"},
    }
    with caplog.at_level(logging.WARNING, logger="app.ai.middleware"):
        for turn in range(1, 5):
            res = graph.invoke(
                {"messages": [HumanMessage(content=f"Check order turn {turn}")]},
                config=config,
            )
            assert (
                res["final_response"]
                == "Secondary agent confirmed order SR-2026-1001 is delivered."
            )

    assert "router" in fallback_hits
    assert "agent" in fallback_hits
    assert "summarizer" in fallback_hits
    assert res["summary"] == "Secondary summary of earlier turns."
    assert "intent_router" in caplog.text
    assert "support_agent" in caplog.text
    assert "conversation_summarization" in caplog.text
    assert outage_marker not in caplog.text

    # 2) Max-iteration synthesis fallback
    caplog.clear()
    looping_secondary = _FakeChatModel(
        model_label="secondary-loop",
        structured_handler=_secondary_structured,
        tool_handler=lambda _msgs: AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "loop-call",
                    "name": "get_order_status",
                    "args": {"order_number": "SR-2026-1001"},
                }
            ],
        ),
        generate_handler=_secondary_generate,
    )
    synthesis_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(order=_make_order()),
        ticket_service=_FakeTicketService(),
        chat_model=failing_primary,
        fallback_chat_model=looping_secondary,
        max_tool_iterations=1,
    )
    with caplog.at_level(logging.WARNING, logger="app.ai.middleware"):
        synth_res = synthesis_graph.invoke(
            {"messages": [HumanMessage(content="Keep checking order")]},
            config={"configurable": {"thread_id": "thread-synth-fb", "customer_id": "cust-101"}},
        )

    assert synth_res["final_response"] == "Secondary max-iteration synthesis response."
    assert "synthesis" in fallback_hits
    assert "agent_synthesis" in caplog.text
    assert outage_marker not in caplog.text


def test_rag_service_falls_back_from_primary_openai_to_secondary_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary_calls: list[list[BaseMessage]] = []
    secondary_calls: list[list[BaseMessage]] = []

    def _failing_openai_generate(
        self: ChatOpenAI,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        _ = (self, stop, run_manager, kwargs)
        primary_calls.append(list(messages))
        raise RuntimeError("503 OpenAI outage")

    def _working_gemini_generate(
        self: ChatGoogleGenerativeAI,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        _ = (self, stop, run_manager, kwargs)
        secondary_calls.append(list(messages))
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content=(
                            "Items may be returned within 30 days of delivery [returns_policy.md]."
                        )
                    )
                )
            ]
        )

    monkeypatch.setattr(ChatOpenAI, "_generate", _failing_openai_generate)
    monkeypatch.setattr(ChatGoogleGenerativeAI, "_generate", _working_gemini_generate)

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="openai",
        openai_api_key="test-openai-key",
        gemini_api_key="test-gemini-key",
        llm_fallback_enabled=True,
        embedding_dim=4,
    )
    chunk = RetrievedChunk(
        chunk_id=1,
        content_hash="a" * 64,
        content="Items can be returned within 30 days of delivery.",
        chunk_metadata={"source": "returns_policy.md", "category": "returns", "page": None},
        distance=0.1,
        similarity=0.9,
    )
    service = RAGService(
        repository=_FakeSearchRepository([chunk]),
        embeddings_model=_FakeEmbeddings(),
        app_settings=cfg,
    )

    response = service.answer("What is your return policy?")

    assert isinstance(response, RAGResponse)
    assert response.is_grounded is True
    assert "30 days" in response.answer
    assert response.sources == ["returns_policy.md"]
    assert len(primary_calls) == 1
    assert len(secondary_calls) == 1


@pytest.mark.parametrize(
    ("fallback_enabled", "gemini_key"),
    [
        (False, "test-gemini-key"),
        (True, None),
    ],
)
def test_chat_api_returns_sanitized_503_when_fallback_unavailable_but_fail_open_for_summary(
    monkeypatch: pytest.MonkeyPatch,
    fallback_enabled: bool,
    gemini_key: str | None,
) -> None:
    outage_marker = "example-outage-503-marker"
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="openai",
        openai_api_key="test-openai-key",
        gemini_api_key=gemini_key,
        llm_fallback_enabled=fallback_enabled,
    )
    monkeypatch.setattr("app.ai.llm.settings", cfg)

    def _failing_primary_chat(_self: ChatOpenAI, *_args: Any, **_kwargs: Any) -> ChatResult:
        raise RuntimeError(f"Primary provider 503 {outage_marker}")

    monkeypatch.setattr(ChatOpenAI, "_generate", _failing_primary_chat)

    # 1) Primary LLM failure with no fallback -> sanitized HTTP 503
    failing_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=InMemorySaver(),
        intent_classifier=RunnableLambda(
            lambda _m: IntentClassification(intent=IntentType.ORDER_SUPPORT)
        ),
        chat_model=None,
        fallback_chat_model=None,
    )
    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: ChatService(graph=failing_graph)
    with TestClient(app) as client:
        resp_503 = client.post(
            "/api/v1/chat",
            json={
                "message": "Check my order",
                "thread_id": "thread-no-fb-503",
                "customer_id": "cust-101",
            },
        )

    assert resp_503.status_code == 503
    assert resp_503.json() == {"detail": "Chat assistant service is temporarily unavailable."}
    assert outage_marker not in resp_503.text

    # 2) Summarization failure alone degrades fail-open -> HTTP 200 when agent model succeeds
    saver = InMemorySaver()
    fail_open_graph = build_chat_graph(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        intent_classifier=RunnableLambda(
            lambda _m: IntentClassification(intent=IntentType.ORDER_SUPPORT)
        ),
        agent_model=RunnableLambda(lambda _m: AIMessage(content="Agent still works fine.")),
        summarizer_model=RunnableLambda(
            lambda _m: (_ for _ in ()).throw(RuntimeError(f"Summary down {outage_marker}"))
        ),
        summarization_config=SummarizationConfig(
            trigger_messages=4,
            trigger_tokens=3000,
            keep_messages=2,
        ),
    )
    app_ok = create_app()
    app_ok.dependency_overrides[get_chat_service] = lambda: ChatService(graph=fail_open_graph)
    with TestClient(app_ok) as client:
        for idx in range(1, 4):
            resp_ok = client.post(
                "/api/v1/chat",
                json={
                    "message": f"Message {idx}",
                    "thread_id": "thread-summary-fail-open-api",
                    "customer_id": "cust-101",
                },
            )
            assert resp_ok.status_code == 200
            assert resp_ok.json()["answer"] == "Agent still works fine."


# ---------------------------------------------------------------------------
# 5. Layer Boundary Assertions (AST)
# ---------------------------------------------------------------------------


def _collect_imported_modules(file_path: Path, package_parts: tuple[str, ...]) -> set[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base_depth = len(package_parts) - (node.level - 1)
                prefix = ".".join(package_parts[: max(base_depth, 0)])
                if node.module:
                    resolved = f"{prefix}.{node.module}" if prefix else node.module
                    imported.add(resolved)
                else:
                    for alias in node.names:
                        resolved = f"{prefix}.{alias.name}" if prefix else alias.name
                        imported.add(resolved)
            elif node.module:
                imported.add(node.module)
    return imported


@pytest.mark.parametrize(
    ("relative_path", "package_parts"),
    [
        ("app/ai/middleware.py", ("app", "ai")),
        ("app/ai/graph.py", ("app", "ai")),
    ],
)
def test_ai_modules_respect_strict_layer_boundaries(
    relative_path: str,
    package_parts: tuple[str, ...],
) -> None:
    forbidden_prefixes = (
        "fastapi",
        "starlette",
        "psycopg",
        "psycopg_pool",
        "sqlalchemy",
        "app.db",
        "app.repositories",
        "app.services",
    )
    imported = _collect_imported_modules(REPO_ROOT / relative_path, package_parts)
    violations = [
        mod
        for mod in sorted(imported)
        if any(mod == prefix or mod.startswith(f"{prefix}.") for prefix in forbidden_prefixes)
    ]
    assert violations == [], f"Forbidden imports in {relative_path}: {violations}"
