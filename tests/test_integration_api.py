import json
import re
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest
from fastapi import FastAPI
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
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy.exc import OperationalError

from app.ai.graph import build_chat_graph
from app.ai.prompts import OUT_OF_SCOPE_FALLBACK_RESPONSE
from app.api.dependencies import (
    get_chat_service,
    get_conversation_history_service,
    get_health_service,
    get_ticket_service,
)
from app.api.v1 import chat as chat_api
from app.core.config import Settings
from app.db.seed import build_seed_orders, build_seed_products
from app.main import create_app
from app.repositories.health import HealthRepository
from app.repositories.knowledge import RetrievedChunk
from app.repositories.order import DEFAULT_CUSTOMER_ORDERS_LIMIT, OrderRecord
from app.repositories.product import DEFAULT_PRODUCT_SEARCH_LIMIT, ProductRecord
from app.repositories.ticket import (
    DEFAULT_TICKETS_LIMIT,
    TicketRecord,
    TicketStorageError,
    format_ticket_code,
)
from app.schemas.chat import IntentClassification, IntentType
from app.services import chat as chat_service_module
from app.services.chat import (
    ChatExecutionError,
    ChatService,
    ConversationHistoryService,
    ConversationStorageError,
)
from app.services.health import HealthService
from app.services.order import OrderService
from app.services.product import ProductService
from app.services.rag import RAGService
from app.services.ticket import TicketService

_REFERENCE_TIME = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
_ORDER_NUMBER_RE = re.compile(r"\bSR-\d{4}-\d{4}\b")


@pytest.fixture(autouse=True)
def _isolate_lifespan_and_runtime_state(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[None, None, None]:
    """Ensure every integration test runs 100% offline with clean process-wide state."""
    monkeypatch.setattr("app.main.initialize_checkpointer", lambda: None)
    monkeypatch.setattr("app.main.initialize_langfuse", lambda: None)
    monkeypatch.setattr("app.main.shutdown_langfuse", lambda: None)
    monkeypatch.setattr("app.main.close_checkpointer", lambda: None)
    monkeypatch.setattr("app.main.dispose_engine", lambda: None)
    monkeypatch.setattr(chat_api, "_stream_admission_gate", chat_api._StreamAdmissionGate())
    chat_service_module._thread_claim_coordinator._claimed_owners.clear()
    chat_service_module._thread_claim_coordinator._slots.clear()
    yield
    chat_service_module._thread_claim_coordinator._claimed_owners.clear()
    chat_service_module._thread_claim_coordinator._slots.clear()


# ---------------------------------------------------------------------------
# In-Memory Repositories & Offline Model Doubles
# ---------------------------------------------------------------------------


class _HealthySession:
    def __enter__(self) -> "_HealthySession":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None

    def execute(self, statement: Any) -> None:
        _ = statement


class _FailingSession:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def __enter__(self) -> "_FailingSession":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None

    def execute(self, statement: Any) -> None:
        _ = statement
        raise self._exc


class _InMemoryProductRepository:
    def __init__(self) -> None:
        self._records: list[ProductRecord] = [
            ProductRecord(
                id=idx,
                sku=seed.sku,
                name=seed.name,
                category=seed.category,
                price=seed.price,
                stock_qty=seed.stock_qty,
                warranty_months=seed.warranty_months,
                specs=dict(seed.specs),
            )
            for idx, seed in enumerate(build_seed_products(), start=1)
        ]

    def search(
        self,
        *,
        query: str | None = None,
        category: str | None = None,
        max_price: Decimal | None = None,
        in_stock_only: bool = False,
        limit: int = DEFAULT_PRODUCT_SEARCH_LIMIT,
    ) -> list[ProductRecord]:
        results: list[ProductRecord] = []
        q_lower = query.lower() if query else None
        cat_lower = category.lower() if category else None
        for record in self._records:
            if cat_lower is not None and record.category.lower() != cat_lower:
                continue
            if max_price is not None and record.price > max_price:
                continue
            if in_stock_only and record.stock_qty <= 0:
                continue
            if q_lower is not None:
                haystack = " ".join(
                    [
                        record.sku,
                        record.name,
                        record.category,
                        json.dumps(record.specs, sort_keys=True),
                    ]
                ).lower()
                if q_lower not in haystack:
                    continue
            results.append(record)
        return results[:limit]

    def get_by_sku(self, sku: str) -> ProductRecord | None:
        sku_lower = sku.lower()
        for record in self._records:
            if record.sku.lower() == sku_lower:
                return record
        return None


class _InMemoryOrderRepository:
    def __init__(self) -> None:
        self._records: list[OrderRecord] = [
            OrderRecord(
                id=idx,
                order_number=seed.order_number,
                customer_id=seed.customer_id,
                status=seed.status.value,
                tracking_number=seed.tracking_number,
                total_amount=seed.total_amount,
                items=[dict(item) for item in seed.items],
                created_at=seed.created_at,
                delivered_at=seed.delivered_at,
            )
            for idx, seed in enumerate(
                build_seed_orders(reference_time=_REFERENCE_TIME),
                start=1,
            )
        ]

    def get_by_order_number(
        self,
        *,
        order_number: str,
        customer_id: str,
    ) -> OrderRecord | None:
        for record in self._records:
            if (
                record.order_number.upper() == order_number.upper()
                and record.customer_id == customer_id
            ):
                return record
        return None

    def list_by_customer(
        self,
        customer_id: str,
        *,
        limit: int = DEFAULT_CUSTOMER_ORDERS_LIMIT,
    ) -> list[OrderRecord]:
        matched = [r for r in self._records if r.customer_id == customer_id]
        matched.sort(key=lambda r: r.created_at, reverse=True)
        return matched[:limit]


class _InMemoryTicketRepository:
    def __init__(self) -> None:
        self._records: list[TicketRecord] = []

    def create(
        self,
        *,
        thread_id: str,
        customer_id: str,
        category: str,
        summary: str,
        order_number: str | None = None,
        status: str = "open",
    ) -> TicketRecord:
        seq_id = len(self._records) + 1
        record = TicketRecord(
            id=seq_id,
            ticket_code=format_ticket_code(seq_id),
            thread_id=thread_id,
            customer_id=customer_id,
            order_number=order_number,
            category=category,
            summary=summary,
            status=status,
            created_at=_REFERENCE_TIME,
        )
        self._records.append(record)
        return record

    def get_by_code(self, ticket_code: str) -> TicketRecord | None:
        for record in self._records:
            if record.ticket_code == ticket_code:
                return record
        return None

    def list_tickets(
        self,
        *,
        customer_id: str | None = None,
        limit: int = DEFAULT_TICKETS_LIMIT,
        offset: int = 0,
    ) -> list[TicketRecord]:
        filtered = [
            record
            for record in reversed(self._records)
            if customer_id is None or record.customer_id == customer_id
        ]
        return filtered[offset : offset + limit]


class _FakeEmbeddings(Embeddings):
    def __init__(self, dim: int = 1536) -> None:
        self._dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        _ = text
        return [0.25] + [0.0] * (self._dim - 1)


class _InMemoryKnowledgeRepository:
    def __init__(self, chunks: Sequence[RetrievedChunk]) -> None:
        self._chunks = list(chunks)

    def search_similar(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = 4,
        similarity_threshold: float = 0.0,
        expected_space: Any = None,
    ) -> list[RetrievedChunk]:
        _ = (query_embedding, expected_space)
        matched = [c for c in self._chunks if c.similarity >= similarity_threshold]
        return matched[:top_k]


class _StreamingFakeAgentModel(BaseChatModel):
    """Offline streaming BaseChatModel that drives deterministic tool calls and answers."""

    stream_handler: Callable[[list[BaseMessage]], Iterator[AIMessageChunk]]

    @property
    def _llm_type(self) -> str:
        return "integration-streaming-fake"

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

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        _ = (tools, tool_choice, kwargs)
        return self


def _parse_sse_frames(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    normalized = raw_text.replace("\r\n", "\n")
    if normalized:
        assert normalized.endswith("\n\n"), (
            f"SSE payload missing terminal blank line: {normalized!r}"
        )
    frames = [frame for frame in normalized.split("\n\n") if frame]
    parsed: list[tuple[str, dict[str, Any]]] = []
    for frame in frames:
        lines = frame.split("\n")
        assert len(lines) == 2, f"Expected 2 lines per SSE frame, got {lines!r}"
        assert lines[0].startswith("event: ")
        assert lines[1].startswith("data: ")
        event_name = lines[0][len("event: ") :]
        payload = json.loads(lines[1][len("data: ") :])
        assert isinstance(payload, dict)
        parsed.append((event_name, payload))
    return parsed


@dataclass
class _IntegrationAppBundle:
    app: FastAPI
    checkpointer: InMemorySaver
    ticket_repo: _InMemoryTicketRepository
    tool_calls_log: list[str]


def _build_integration_bundle() -> _IntegrationAppBundle:
    checkpointer = InMemorySaver()
    product_repo = _InMemoryProductRepository()
    order_repo = _InMemoryOrderRepository()
    ticket_repo = _InMemoryTicketRepository()
    tool_calls_log: list[str] = []

    knowledge_repo = _InMemoryKnowledgeRepository(
        chunks=[
            RetrievedChunk(
                chunk_id=1,
                content_hash="returns-policy-chunk-1",
                content=(
                    "Standard returns are accepted within 30 days of delivery. "
                    "Opened electronics may be returned within 14 days of delivery."
                ),
                chunk_metadata={"source": "returns_policy.md", "category": "returns"},
                distance=0.08,
                similarity=0.92,
            )
        ]
    )

    rag_settings = Settings(
        llm_provider="openai",
        embedding_model="text-embedding-3-small",
        embedding_dim=1536,
        similarity_threshold=0.7,
    )
    rag_chat_model = RunnableLambda(
        lambda _msgs: AIMessage(
            content=(
                "Per our returns policy, standard items can be returned within 30 days of "
                "delivery, and opened electronics within 14 days [returns_policy.md]."
            )
        )
    )

    product_service = ProductService(repository=product_repo)
    order_service = OrderService(repository=order_repo, clock=lambda: _REFERENCE_TIME)
    ticket_service = TicketService(repository=ticket_repo)
    rag_service = RAGService(
        repository=knowledge_repo,  # type: ignore[arg-type]
        embeddings_model=_FakeEmbeddings(dim=1536),
        chat_model=rag_chat_model,
        app_settings=rag_settings,
    )

    def _classify_intent(messages: Any) -> IntentClassification:
        raw_text = ""
        if isinstance(messages, Sequence):
            for msg in reversed(messages):
                if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
                    raw_text = msg.content
                    break
        latest_match = re.search(
            r"<latest_customer_message>\s*(.*?)\s*</latest_customer_message>",
            raw_text,
            re.DOTALL,
        )
        text = (latest_match.group(1) if latest_match else raw_text).lower()
        if "return policy" in text or "returns policy" in text:
            return IntentClassification(intent=IntentType.POLICY_FAQ)
        if "headphone" in text or "catalog" in text or "audio" in text:
            return IntentClassification(intent=IntentType.CATALOG_QUERY)
        if "order" in text or "sr-2026-" in text or "ticket" in text:
            return IntentClassification(intent=IntentType.ORDER_SUPPORT)
        return IntentClassification(intent=IntentType.OUT_OF_SCOPE)

    def _agent_stream_handler(messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        last_human_idx = max(
            idx for idx, msg in enumerate(messages) if isinstance(msg, HumanMessage)
        )
        turn_messages = messages[last_human_idx:]
        user_text = str(turn_messages[0].content)
        tool_messages = [msg for msg in turn_messages if isinstance(msg, ToolMessage)]
        tool_names_seen = [msg.name for msg in tool_messages]

        if "headphone" in user_text.lower() or "audio" in user_text.lower():
            if not tool_messages:
                tool_calls_log.append("search_products")
                yield AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": "search_products",
                            "args": json.dumps(
                                {
                                    "category": "audio",
                                    "max_price": 300.0,
                                    "in_stock_only": True,
                                }
                            ),
                            "id": "call_search_products_1",
                            "index": 0,
                        }
                    ],
                )
                return

            payload = json.loads(str(tool_messages[-1].content))
            products = payload.get("products", [])
            first_name = products[0]["name"] if products else "No products"
            first_sku = products[0]["sku"] if products else "N/A"
            for part in (
                f"Found {len(products)} in-stock audio option(s) under $300, ",
                f"including {first_name} ({first_sku}).",
            ):
                yield AIMessageChunk(content=part)
            return

        order_match = _ORDER_NUMBER_RE.search(user_text)
        order_number = order_match.group(0) if order_match else "SR-2026-1001"
        wants_ticket = "ticket" in user_text.lower() or "return" in user_text.lower()

        if "get_order_status" not in tool_names_seen:
            tool_calls_log.append("get_order_status")
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "get_order_status",
                        "args": json.dumps({"order_number": order_number}),
                        "id": "call_order_status_1",
                        "index": 0,
                    }
                ],
            )
            return

        order_tool_msg = next(m for m in tool_messages if m.name == "get_order_status")
        order_payload = json.loads(str(order_tool_msg.content))
        if order_payload.get("status") != "ok":
            yield AIMessageChunk(
                content=(
                    f"I could not find order {order_number} under your account. "
                    "Please verify the order number."
                )
            )
            return

        if wants_ticket and "create_support_ticket" not in tool_names_seen:
            tool_calls_log.append("create_support_ticket")
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "create_support_ticket",
                        "args": json.dumps(
                            {
                                "category": "return",
                                "order_number": order_number,
                                "summary": (
                                    f"Customer requested return assistance for {order_number}."
                                ),
                            }
                        ),
                        "id": "call_create_ticket_1",
                        "index": 0,
                    }
                ],
            )
            return

        order_data = order_payload["order"]
        if "create_support_ticket" in tool_names_seen:
            ticket_msg = next(m for m in tool_messages if m.name == "create_support_ticket")
            ticket_payload = json.loads(str(ticket_msg.content))
            ticket_code = ticket_payload["ticket"]["ticket_code"]
            yield AIMessageChunk(
                content=(
                    f"Order {order_number} is {order_data['status']} and eligible for return. "
                    f"I created support ticket {ticket_code} for you."
                )
            )
            return

        yield AIMessageChunk(content=f"Order {order_number} is currently {order_data['status']}.")

    graph = build_chat_graph(
        rag_service=rag_service,
        product_service=product_service,
        order_service=order_service,
        ticket_service=ticket_service,
        checkpointer=checkpointer,
        intent_classifier=RunnableLambda(_classify_intent),
        agent_model=_StreamingFakeAgentModel(stream_handler=_agent_stream_handler),
    )

    health_service = HealthService(
        repository=HealthRepository(session_factory=lambda: _HealthySession())  # type: ignore[arg-type,return-value]
    )
    chat_service = ChatService(
        graph_factory=lambda: graph,
        checkpointer_factory=lambda: checkpointer,
        trace_config_factory=lambda **_kwargs: None,
    )
    history_service = ConversationHistoryService(checkpointer_factory=lambda: checkpointer)

    application = create_app()
    application.dependency_overrides[get_health_service] = lambda: health_service
    application.dependency_overrides[get_ticket_service] = lambda: ticket_service
    application.dependency_overrides[get_chat_service] = lambda: chat_service
    application.dependency_overrides[get_conversation_history_service] = lambda: history_service

    return _IntegrationAppBundle(
        app=application,
        checkpointer=checkpointer,
        ticket_repo=ticket_repo,
        tool_calls_log=tool_calls_log,
    )


# ---------------------------------------------------------------------------
# 1. End-to-End Multi-Turn Customer Support Journey
# ---------------------------------------------------------------------------


def test_end_to_end_multi_turn_customer_support_journey() -> None:
    bundle = _build_integration_bundle()
    thread_id = "journey-user-42"

    with TestClient(bundle.app) as client:
        # 1. Demo UI & Health check
        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "text/html" in ui_resp.headers["content-type"]
        assert "<html" in ui_resp.text.lower()

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok", "db": "connected"}

        # 2. Turn 1: Sync policy_faq (RAG with citations)
        turn1_msg = "What is your return policy for electronics?"
        t1_resp = client.post(
            "/api/v1/chat",
            json={
                "thread_id": thread_id,
                "customer_id": "user-42",
                "message": turn1_msg,
            },
        )
        assert t1_resp.status_code == 200
        t1_data = t1_resp.json()
        assert t1_data["thread_id"] == thread_id
        assert t1_data["intent"] == "policy_faq"
        assert t1_data["sources"] == ["returns_policy.md"]
        assert t1_data["ticket_code"] is None
        assert "30 days" in t1_data["answer"]

        # 3. Turn 2: Streamed catalog_query (SSE + search_products)
        turn2_msg = "Show me in-stock audio headphones under $300."
        t2_resp = client.post(
            "/api/v1/chat/stream",
            json={
                "thread_id": thread_id,
                "customer_id": "user-42",
                "message": turn2_msg,
            },
        )
        assert t2_resp.status_code == 200
        assert t2_resp.headers["content-type"].startswith("text/event-stream")
        t2_frames = _parse_sse_frames(t2_resp.text)
        t2_event_names = [name for name, _ in t2_frames]
        assert "token" in t2_event_names
        assert t2_event_names[-2:] == ["meta", "done"]

        t2_streamed_text = "".join(
            payload["content"] for name, payload in t2_frames if name == "token"
        )
        t2_meta = next(payload for name, payload in t2_frames if name == "meta")
        assert t2_meta["thread_id"] == thread_id
        assert t2_meta["intent"] == "catalog_query"
        assert t2_meta["ticket_code"] is None
        assert "search_products" in bundle.tool_calls_log
        assert "SR-AUD-" in t2_streamed_text

        # 4. Turn 3: Sync order_support (get_order_status + create_support_ticket)
        turn3_msg = "Check order SR-2026-1001 and open a return ticket for it."
        t3_resp = client.post(
            "/api/v1/chat",
            json={
                "thread_id": thread_id,
                "customer_id": "user-42",
                "message": turn3_msg,
            },
        )
        assert t3_resp.status_code == 200
        t3_data = t3_resp.json()
        assert t3_data["thread_id"] == thread_id
        assert t3_data["intent"] == "order_support"
        assert t3_data["ticket_code"] == "TCK-0001"
        assert "TCK-0001" in t3_data["answer"]
        assert "get_order_status" in bundle.tool_calls_log
        assert "create_support_ticket" in bundle.tool_calls_log

        # 5. Tickets endpoint lists the persisted ticket from Turn 3
        tickets_resp = client.get("/api/v1/tickets", params={"customer_id": "user-42"})
        assert tickets_resp.status_code == 200
        tickets = tickets_resp.json()
        assert len(tickets) == 1
        assert tickets[0]["ticket_code"] == "TCK-0001"
        assert tickets[0]["thread_id"] == thread_id
        assert tickets[0]["customer_id"] == "user-42"
        assert tickets[0]["order_number"] == "SR-2026-1001"
        assert tickets[0]["category"] == "return"
        assert "SR-2026-1001" in tickets[0]["summary"]
        assert tickets[0]["status"] == "open"

        # 6. Turn 4: Streamed out_of_scope refusal with zero tool calls
        tool_count_before_t4 = len(bundle.tool_calls_log)
        turn4_msg = "What is the weather forecast in Tokyo tomorrow?"
        t4_resp = client.post(
            "/api/v1/chat/stream",
            json={
                "thread_id": thread_id,
                "customer_id": "user-42",
                "message": turn4_msg,
            },
        )
        assert t4_resp.status_code == 200
        assert len(bundle.tool_calls_log) == tool_count_before_t4
        t4_frames = _parse_sse_frames(t4_resp.text)
        t4_text = "".join(payload["content"] for name, payload in t4_frames if name == "token")
        t4_meta = next(payload for name, payload in t4_frames if name == "meta")
        assert t4_text == OUT_OF_SCOPE_FALLBACK_RESPONSE
        assert t4_meta["intent"] == "out_of_scope"
        assert t4_meta["ticket_code"] is None
        assert t4_meta["sources"] == []
        assert t4_frames[-1][0] == "done"

        # 7. Conversation history contains all 8 messages in exact chronological order
        history_resp = client.get(f"/api/v1/threads/{thread_id}/history")
        assert history_resp.status_code == 200
        history = history_resp.json()
        assert len(history) == 8
        assert [(item["role"], item["content"]) for item in history] == [
            ("user", turn1_msg),
            ("assistant", t1_data["answer"]),
            ("user", turn2_msg),
            ("assistant", t2_streamed_text),
            ("user", turn3_msg),
            ("assistant", t3_data["answer"]),
            ("user", turn4_msg),
            ("assistant", OUT_OF_SCOPE_FALLBACK_RESPONSE),
        ]


# ---------------------------------------------------------------------------
# 2. Cross-Customer Isolation Across All Endpoints
# ---------------------------------------------------------------------------


def test_cross_customer_isolation_across_chat_stream_tickets_and_orders() -> None:
    bundle = _build_integration_bundle()
    owner_thread = "owner-thread-42"

    with TestClient(bundle.app) as client:
        # Owner establishes thread and creates a support ticket on SR-2026-1001.
        owner_resp = client.post(
            "/api/v1/chat",
            json={
                "thread_id": owner_thread,
                "customer_id": "user-42",
                "message": "Check order SR-2026-1001 and open a return ticket.",
            },
        )
        assert owner_resp.status_code == 200
        assert owner_resp.json()["ticket_code"] == "TCK-0001"

        history_before = client.get(f"/api/v1/threads/{owner_thread}/history").json()
        assert len(history_before) == 2

        # Secondary customer blocked with 403 on sync chat for owner's thread.
        sync_hijack = client.post(
            "/api/v1/chat",
            json={
                "thread_id": owner_thread,
                "customer_id": "cust-101",
                "message": "Show me the details of this thread.",
            },
        )
        assert sync_hijack.status_code == 403
        assert sync_hijack.json()["detail"] == "Thread belongs to a different customer."

        # Secondary customer blocked with 403 on SSE stream for owner's thread.
        stream_hijack = client.post(
            "/api/v1/chat/stream",
            json={
                "thread_id": owner_thread,
                "customer_id": "cust-101",
                "message": "Stream the owner's private thread.",
            },
        )
        assert stream_hijack.status_code == 403
        assert stream_hijack.json()["detail"] == "Thread belongs to a different customer."

        # Owner's thread history was not mutated by rejected hijack attempts.
        history_after = client.get(f"/api/v1/threads/{owner_thread}/history").json()
        assert history_after == history_before

        # Ticket listing for cust-101 excludes user-42's ticket.
        cust_tickets = client.get("/api/v1/tickets", params={"customer_id": "cust-101"})
        assert cust_tickets.status_code == 200
        assert cust_tickets.json() == []

        # cust-101 asking about user-42's order SR-2026-1001 gets safe not-found without data leak.
        cross_order_resp = client.post(
            "/api/v1/chat",
            json={
                "thread_id": "cust-101-thread",
                "customer_id": "cust-101",
                "message": "Check order SR-2026-1001 status please.",
            },
        )
        assert cross_order_resp.status_code == 200
        cross_data = cross_order_resp.json()
        assert cross_data["ticket_code"] is None
        assert "could not find" in cross_data["answer"].lower()
        # Verify user-42's seeded tracking number and SKU are never leaked.
        assert "1Z999AA10123456784" not in cross_data["answer"]
        assert "SR-AUD-101" not in cross_data["answer"]


# ---------------------------------------------------------------------------
# 3. OpenAPI Contract & Sanitized 503 Degradation Paths
# ---------------------------------------------------------------------------


def test_openapi_schema_exposes_public_v1_endpoints_and_hides_root() -> None:
    bundle = _build_integration_bundle()

    with TestClient(bundle.app) as client:
        resp = client.get("/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()

    paths = schema.get("paths", {})
    assert "/" not in paths
    assert "get" in paths["/health"]
    assert "post" in paths["/api/v1/chat"]
    assert "post" in paths["/api/v1/chat/stream"]
    assert "get" in paths["/api/v1/threads/{thread_id}/history"]
    assert "get" in paths["/api/v1/tickets"]


def test_unknown_thread_history_returns_empty_list() -> None:
    bundle = _build_integration_bundle()

    with TestClient(bundle.app) as client:
        resp = client.get("/api/v1/threads/nonexistent-thread-999/history")
        assert resp.status_code == 200
        assert resp.json() == []


def test_sanitized_503_degradation_across_all_api_endpoints() -> None:
    fake_dsn = "postgresql://admin:supersecret@db.internal:5432/shop_resolver"
    fake_api_key = "sk-secret-token-should-never-leak"
    secret_fragments = ("supersecret", "postgresql://", "db.internal", fake_api_key)

    class _FailingTicketService:
        def list_tickets(
            self,
            *,
            customer_id: str | None = None,
            limit: int = 50,
            offset: int = 0,
        ) -> list[Any]:
            _ = (customer_id, limit, offset)
            raise TicketStorageError(f"DB connection failed: {fake_dsn}")

    class _FailingChatService:
        def chat(self, request: Any) -> Any:
            _ = request
            raise ChatExecutionError(f"Upstream failure using key {fake_api_key} and {fake_dsn}")

        def stream_chat(self, request: Any) -> Any:
            _ = request
            raise ConversationStorageError(f"Checkpointer failed for {fake_dsn} ({fake_api_key})")

    class _FailingHistoryService:
        def get_thread_history(self, thread_id: str) -> list[Any]:
            _ = thread_id
            raise ConversationStorageError(f"Checkpoint read failed: {fake_dsn}")

    unhealthy_service = HealthService(
        repository=HealthRepository(
            session_factory=lambda: _FailingSession(  # type: ignore[arg-type,return-value]
                OperationalError("SELECT 1", {}, Exception(f"FATAL {fake_dsn} {fake_api_key}"))
            )
        )
    )

    application = create_app()
    application.dependency_overrides[get_health_service] = lambda: unhealthy_service
    application.dependency_overrides[get_ticket_service] = lambda: _FailingTicketService()
    application.dependency_overrides[get_chat_service] = lambda: _FailingChatService()
    application.dependency_overrides[get_conversation_history_service] = lambda: (
        _FailingHistoryService()
    )

    with TestClient(application) as client:
        responses = [
            client.get("/health"),
            client.get("/api/v1/tickets", params={"customer_id": "user-42"}),
            client.post(
                "/api/v1/chat",
                json={
                    "thread_id": "err-thread-1",
                    "customer_id": "user-42",
                    "message": "Hello",
                },
            ),
            client.post(
                "/api/v1/chat/stream",
                json={
                    "thread_id": "err-thread-2",
                    "customer_id": "user-42",
                    "message": "Hello",
                },
            ),
            client.get("/api/v1/threads/err-thread-3/history"),
        ]

    assert responses[0].status_code == 503
    assert responses[0].json() == {"status": "error", "db": "disconnected"}

    for resp in responses[1:]:
        assert resp.status_code == 503

    for resp in responses:
        for secret in secret_fragments:
            assert secret not in resp.text, f"Leaked secret {secret!r} in response: {resp.text!r}"
