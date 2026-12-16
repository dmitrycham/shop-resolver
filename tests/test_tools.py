import ast
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from app.ai import tools as tools_module
from app.ai.tools import (
    DEFAULT_ORDERS_TOOL_LIMIT,
    DEFAULT_PRODUCT_TOOL_LIMIT,
    MAX_KB_TOOL_TOP_K,
    MAX_ORDERS_TOOL_LIMIT,
    MAX_PRODUCT_TOOL_LIMIT,
    TOOL_NAMES,
    CreateSupportTicketInput,
    GetCustomerOrdersInput,
    GetOrderStatusInput,
    SearchKnowledgeBaseInput,
    SearchProductsInput,
    build_agent_tools,
)
from app.schemas.order import OrderItemResponse, OrderResponse, ReturnEligibility
from app.schemas.product import ProductResponse
from app.schemas.ticket import TicketCategory, TicketResponse
from app.services.rag import RAGError
from app.services.ticket import TicketStorageError

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _enable_tools_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    # Earlier Alembic tests call fileConfig() with disable_existing_loggers=True.
    monkeypatch.setattr(tools_module.logger, "disabled", False)


# ---------------------------------------------------------------------------
# Offline Fakes & Fixture Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FakeChunk:
    content: str
    chunk_metadata: Mapping[str, Any]
    similarity: float


class _FakeRAGService:
    def __init__(
        self,
        chunks: Sequence[_FakeChunk] = (),
        *,
        error: Exception | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> Sequence[_FakeChunk]:
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "similarity_threshold": similarity_threshold,
            }
        )
        if self._error is not None:
            raise self._error
        return list(self._chunks)


class _FakeProductService:
    def __init__(
        self,
        products: Sequence[ProductResponse] = (),
        *,
        error: Exception | None = None,
    ) -> None:
        self._products = list(products)
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def search_products(
        self,
        query: str | None = None,
        *,
        category: str | None = None,
        max_price: Decimal | float | int | None = None,
        in_stock_only: bool = False,
        limit: int = DEFAULT_PRODUCT_TOOL_LIMIT,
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
        if self._error is not None:
            raise self._error
        return list(self._products)


class _FakeOrderService:
    def __init__(
        self,
        *,
        order: OrderResponse | None = None,
        orders: Sequence[OrderResponse] = (),
        error: Exception | None = None,
    ) -> None:
        self._order = order
        self._orders = list(orders)
        self._error = error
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
        if self._error is not None:
            raise self._error
        return self._order

    def get_customer_orders(
        self,
        customer_id: str,
        *,
        limit: int = DEFAULT_ORDERS_TOOL_LIMIT,
        reference_time: datetime | None = None,
    ) -> list[OrderResponse]:
        self.list_calls.append(
            {
                "customer_id": customer_id,
                "limit": limit,
                "reference_time": reference_time,
            }
        )
        if self._error is not None:
            raise self._error
        return list(self._orders)


class _FakeTicketService:
    def __init__(
        self,
        ticket: TicketResponse | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._ticket = ticket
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
        if self._ticket is not None:
            return self._ticket
        return _make_ticket(
            thread_id=thread_id,
            customer_id=customer_id,
            category=str(category),
            summary=summary,
            order_number=order_number,
        )


def _make_product(
    *,
    product_id: int = 1,
    sku: str = "MON-27-4K",
    name: str = "UltraView 27 4K Monitor",
    category: str = "monitors",
    price: Decimal = Decimal("449.99"),
    stock_qty: int = 12,
    warranty_months: int = 24,
    specs: dict[str, Any] | None = None,
) -> ProductResponse:
    return ProductResponse(
        id=product_id,
        sku=sku,
        name=name,
        category=category,
        price=price,
        stock_qty=stock_qty,
        in_stock=stock_qty > 0,
        warranty_months=warranty_months,
        specs=specs if specs is not None else {"panel": "IPS", "refresh_hz": 144},
    )


def _make_order(
    *,
    order_id: int = 10,
    order_number: str = "SR-2026-1001",
    customer_id: str = "cust-101",
    tracking_number: str | None = "1Z999AA10123456784",
) -> OrderResponse:
    delivered_at = datetime(2026, 12, 10, 14, 30, tzinfo=UTC)
    return OrderResponse(
        id=order_id,
        order_number=order_number,
        customer_id=customer_id,
        status="delivered",
        tracking_number=tracking_number,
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
        delivered_at=delivered_at,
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


def _make_ticket(
    *,
    ticket_id: int = 1,
    ticket_code: str = "TCK-0001",
    thread_id: str = "thread-1",
    customer_id: str = "cust-101",
    order_number: str | None = "SR-2026-1001",
    category: str = "return",
    summary: str = "Customer requests return label for headphones.",
    status: str = "open",
) -> TicketResponse:
    return TicketResponse(
        id=ticket_id,
        ticket_code=ticket_code,
        thread_id=thread_id,
        customer_id=customer_id,
        order_number=order_number,
        category=category,
        summary=summary,
        status=status,
        created_at=datetime(2026, 12, 16, 12, 0, tzinfo=UTC),
    )


def _build_tool_map(
    *,
    rag_service: _FakeRAGService | None = None,
    product_service: _FakeProductService | None = None,
    order_service: _FakeOrderService | None = None,
    ticket_service: _FakeTicketService | None = None,
    default_customer_id: str | None = None,
    default_thread_id: str | None = None,
) -> dict[str, StructuredTool]:
    tools = build_agent_tools(
        rag_service=rag_service or _FakeRAGService(),
        product_service=product_service or _FakeProductService(),
        order_service=order_service or _FakeOrderService(),
        ticket_service=ticket_service or _FakeTicketService(),
        default_customer_id=default_customer_id,
        default_thread_id=default_thread_id,
    )
    return {tool.name: tool for tool in tools}


# ---------------------------------------------------------------------------
# 1. Tool Suite Construction & Schema Compatibility
# ---------------------------------------------------------------------------


def test_build_agent_tools_returns_five_tools_in_exact_order() -> None:
    tools = build_agent_tools(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
    )

    assert len(tools) == 5
    assert tuple(tool.name for tool in tools) == TOOL_NAMES
    expected_schemas = (
        SearchKnowledgeBaseInput,
        SearchProductsInput,
        GetOrderStatusInput,
        GetCustomerOrdersInput,
        CreateSupportTicketInput,
    )
    for tool, expected_schema in zip(tools, expected_schemas, strict=True):
        assert isinstance(tool, StructuredTool)
        assert tool.description.strip() != ""
        assert tool.args_schema is expected_schema
        assert tool.response_format == "content"


def test_convert_to_openai_tool_succeeds_and_hides_internal_fields() -> None:
    tools = build_agent_tools(
        rag_service=_FakeRAGService(),
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(),
        ticket_service=_FakeTicketService(),
    )

    for tool in tools:
        schema = convert_to_openai_tool(tool)
        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["name"] == tool.name
        assert isinstance(fn["description"], str) and fn["description"].strip()
        params = fn["parameters"]
        properties = params.get("properties", {})
        required = params.get("required", [])
        assert "config" not in properties
        assert "thread_id" not in properties
        assert "config" not in required
        assert "thread_id" not in required


@pytest.mark.parametrize(
    ("default_customer_id", "default_thread_id", "expected_field"),
    [
        ("", None, "default_customer_id"),
        ("   \t\n ", None, "default_customer_id"),
        (None, "", "default_thread_id"),
        (None, "   ", "default_thread_id"),
    ],
)
def test_build_agent_tools_rejects_blank_default_context(
    default_customer_id: str | None,
    default_thread_id: str | None,
    expected_field: str,
) -> None:
    with pytest.raises(ValueError, match=expected_field):
        build_agent_tools(
            rag_service=_FakeRAGService(),
            product_service=_FakeProductService(),
            order_service=_FakeOrderService(),
            ticket_service=_FakeTicketService(),
            default_customer_id=default_customer_id,
            default_thread_id=default_thread_id,
        )


def test_build_agent_tools_strips_default_context_whitespace() -> None:
    ticket_service = _FakeTicketService()
    tools = _build_tool_map(
        ticket_service=ticket_service,
        default_customer_id="  cust-77  ",
        default_thread_id="  thread-77  ",
    )

    raw = tools["create_support_ticket"].invoke(
        {"category": "other", "summary": "Need invoice copy."}
    )
    payload = json.loads(raw)

    assert payload["status"] == "ok"
    assert ticket_service.calls == [
        {
            "thread_id": "thread-77",
            "customer_id": "cust-77",
            "category": TicketCategory.OTHER,
            "summary": "Need invoice copy.",
            "order_number": None,
        }
    ]


# ---------------------------------------------------------------------------
# 2. search_knowledge_base
# ---------------------------------------------------------------------------


def test_search_knowledge_base_returns_deduplicated_sources_and_chunks() -> None:
    chunks = [
        _FakeChunk(
            content="  Press and hold the power button for 5 seconds to reset.  ",
            chunk_metadata={
                "source": "manual_voltcore_powerbank_20k.pdf",
                "page": 3,
                "category": "manual",
            },
            similarity=0.9123456,
        ),
        _FakeChunk(
            content="LED indicators blink white while fast charging.",
            chunk_metadata={
                "source": "manual_voltcore_powerbank_20k.pdf",
                "page": 3,
                "category": "   ",
            },
            similarity=0.8765432,
        ),
        _FakeChunk(
            content="Unopened items may be returned within 30 days.\n",
            chunk_metadata={
                "source": "returns_policy.md",
                "page": None,
                "category": "returns",
            },
            similarity=0.81,
        ),
    ]
    rag_service = _FakeRAGService(chunks=chunks)
    tools = _build_tool_map(rag_service=rag_service)

    raw = tools["search_knowledge_base"].invoke({"query": "  reset powerbank  ", "top_k": 5})
    assert ": " not in raw  # compact JSON formatting
    payload = json.loads(raw)

    assert payload == {
        "status": "ok",
        "query": "reset powerbank",
        "sources": [
            "manual_voltcore_powerbank_20k.pdf (page 3)",
            "returns_policy.md",
        ],
        "chunks": [
            {
                "source": "manual_voltcore_powerbank_20k.pdf (page 3)",
                "category": "manual",
                "similarity": 0.9123,
                "content": "Press and hold the power button for 5 seconds to reset.",
            },
            {
                "source": "manual_voltcore_powerbank_20k.pdf (page 3)",
                "category": None,
                "similarity": 0.8765,
                "content": "LED indicators blink white while fast charging.",
            },
            {
                "source": "returns_policy.md",
                "category": "returns",
                "similarity": 0.81,
                "content": "Unopened items may be returned within 30 days.",
            },
        ],
    }
    assert rag_service.calls == [
        {"query": "reset powerbank", "top_k": 5, "similarity_threshold": None}
    ]


def test_search_knowledge_base_returns_empty_payload_when_no_matches() -> None:
    rag_service = _FakeRAGService(chunks=[])
    tools = _build_tool_map(rag_service=rag_service)

    raw = tools["search_knowledge_base"].invoke({"query": "quantum toaster policy"})
    payload = json.loads(raw)

    assert payload["status"] == "empty"
    assert payload["query"] == "quantum toaster policy"
    assert payload["sources"] == []
    assert payload["chunks"] == []
    assert payload["message"]


@pytest.mark.parametrize(
    "bad_args",
    [
        {"query": ""},
        {"query": "    "},
        {"query": "returns", "top_k": 0},
        {"query": "returns", "top_k": MAX_KB_TOOL_TOP_K + 1},
        {"query": "returns", "top_k": True},
        {"query": "returns", "top_k": False},
    ],
)
def test_search_knowledge_base_validation_errors_return_structured_json(
    bad_args: dict[str, Any],
) -> None:
    rag_service = _FakeRAGService()
    tools = _build_tool_map(rag_service=rag_service)

    raw = tools["search_knowledge_base"].invoke(bad_args)
    payload = json.loads(raw)

    assert payload["status"] == "error"
    assert payload["error_type"] == "validation_error"
    assert payload["message"]
    assert rag_service.calls == []


@pytest.mark.parametrize(
    ("error", "expected_error_type"),
    [
        (
            RAGError("Embedding API failed with key sk-secret-12345 at https://api.example.com"),
            "retrieval_error",
        ),
        (
            RuntimeError("postgresql://user:supersecret@db.internal:5432/shop_resolver down"),
            "tool_error",
        ),
    ],
)
def test_search_knowledge_base_sanitizes_backend_errors_and_logs(
    error: Exception,
    expected_error_type: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    rag_service = _FakeRAGService(error=error)
    tools = _build_tool_map(rag_service=rag_service)

    with caplog.at_level(logging.WARNING, logger="app.ai.tools"):
        raw = tools["search_knowledge_base"].invoke({"query": "warranty coverage"})

    payload = json.loads(raw)
    assert payload["status"] == "error"
    assert payload["error_type"] == expected_error_type
    for sensitive in ("sk-secret-12345", "supersecret", "db.internal", "https://api.example.com"):
        assert sensitive not in raw
        assert sensitive not in caplog.text
    assert "search_knowledge_base" in caplog.text
    assert type(error).__name__ in caplog.text


def test_search_knowledge_base_service_value_error_returns_validation_error() -> None:
    rag_service = _FakeRAGService(error=ValueError("query is too short"))
    tools = _build_tool_map(rag_service=rag_service)

    raw = tools["search_knowledge_base"].invoke({"query": "x"})
    payload = json.loads(raw)

    assert payload == {
        "status": "error",
        "error_type": "validation_error",
        "message": "query is too short",
    }


# ---------------------------------------------------------------------------
# 3. search_products
# ---------------------------------------------------------------------------


def test_search_products_forwards_filters_and_serializes_products() -> None:
    product = _make_product()
    product_service = _FakeProductService(products=[product])
    tools = _build_tool_map(product_service=product_service)

    raw = tools["search_products"].invoke(
        {
            "category": "monitors",
            "max_price": 500.0,
            "in_stock_only": True,
            "limit": 5,
        }
    )
    payload = json.loads(raw)

    assert payload == {
        "status": "ok",
        "count": 1,
        "products": [
            {
                "id": 1,
                "sku": "MON-27-4K",
                "name": "UltraView 27 4K Monitor",
                "category": "monitors",
                "price": "449.99",
                "stock_qty": 12,
                "in_stock": True,
                "warranty_months": 24,
                "specs": {"panel": "IPS", "refresh_hz": 144},
            }
        ],
    }
    assert product_service.calls == [
        {
            "query": None,
            "category": "monitors",
            "max_price": 500.0,
            "in_stock_only": True,
            "limit": 5,
        }
    ]


@pytest.mark.parametrize("zero_price", [0, 0.0])
def test_search_products_normalizes_blank_filters_and_allows_zero_price(
    zero_price: int | float,
) -> None:
    product_service = _FakeProductService(products=[])
    tools = _build_tool_map(product_service=product_service)

    raw = tools["search_products"].invoke(
        {"query": "   ", "category": "\t ", "max_price": zero_price}
    )
    payload = json.loads(raw)

    assert payload["status"] == "empty"
    assert payload["count"] == 0
    assert payload["products"] == []
    assert payload["message"]
    assert product_service.calls == [
        {
            "query": None,
            "category": None,
            "max_price": 0.0,
            "in_stock_only": False,
            "limit": DEFAULT_PRODUCT_TOOL_LIMIT,
        }
    ]


@pytest.mark.parametrize(
    "bad_args",
    [
        {"max_price": -10},
        {"max_price": float("nan")},
        {"max_price": float("inf")},
        {"max_price": float("-inf")},
        {"max_price": 10**400},
        {"max_price": -(10**400)},
        {"max_price": Decimal("1e400")},
        {"max_price": Decimal("NaN")},
        {"max_price": Decimal("Infinity")},
        {"max_price": "1e400"},
        {"max_price": True},
        {"limit": 0},
        {"limit": MAX_PRODUCT_TOOL_LIMIT + 5},
        {"limit": True},
        {"limit": False},
    ],
)
def test_search_products_validation_errors_return_structured_json(
    bad_args: dict[str, Any],
) -> None:
    product_service = _FakeProductService()
    tools = _build_tool_map(product_service=product_service)

    raw = tools["search_products"].invoke(bad_args)
    payload = json.loads(raw)

    assert payload["status"] == "error"
    assert payload["error_type"] == "validation_error"
    assert payload["message"]
    assert product_service.calls == []


def test_search_products_overflow_max_price_reports_finite_non_negative_error() -> None:
    product_service = _FakeProductService()
    tools = _build_tool_map(product_service=product_service)

    raw = tools["search_products"].invoke({"max_price": 10**400})
    payload = json.loads(raw)

    assert payload["status"] == "error"
    assert payload["error_type"] == "validation_error"
    assert "max_price" in payload["message"]
    assert "finite non-negative" in payload["message"]
    assert product_service.calls == []


def test_search_products_sanitizes_unexpected_backend_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    product_service = _FakeProductService(
        error=RuntimeError("connection failed to postgresql://admin:pw123@db:5432/app")
    )
    tools = _build_tool_map(product_service=product_service)

    with caplog.at_level(logging.WARNING, logger="app.ai.tools"):
        raw = tools["search_products"].invoke({"query": "laptop"})

    payload = json.loads(raw)
    assert payload["status"] == "error"
    assert payload["error_type"] == "tool_error"
    assert len(caplog.records) == 1
    assert "search_products" in caplog.text
    assert "pw123" not in raw
    assert "pw123" not in caplog.text


# ---------------------------------------------------------------------------
# 4. get_order_status & get_customer_orders
# ---------------------------------------------------------------------------


def test_get_order_status_returns_full_order_payload() -> None:
    order = _make_order(order_number="SR-2026-1001", customer_id="cust-101")
    order_service = _FakeOrderService(order=order)
    tools = _build_tool_map(order_service=order_service)

    raw = tools["get_order_status"].invoke(
        {"order_number": "  SR-2026-1001  "},
        config=RunnableConfig(configurable={"customer_id": "cust-101"}),
    )
    payload = json.loads(raw)

    assert payload["status"] == "ok"
    assert payload["order"]["order_number"] == "SR-2026-1001"
    assert payload["order"]["tracking_number"] == "1Z999AA10123456784"
    assert payload["order"]["total_amount"] == "249.50"
    assert len(payload["order"]["items"]) == 1
    assert payload["order"]["items"][0]["sku"] == "AUD-ANC-01"
    assert payload["order"]["return_eligibility"]["eligible"] is True
    assert order_service.status_calls == [
        {
            "order_number": "SR-2026-1001",
            "customer_id": "cust-101",
            "reference_time": None,
        }
    ]


def test_get_order_status_returns_not_found_for_unknown_order() -> None:
    order_service = _FakeOrderService(order=None)
    tools = _build_tool_map(order_service=order_service)

    raw = tools["get_order_status"].invoke(
        {"order_number": "SR-2026-9999"},
        config=RunnableConfig(configurable={"customer_id": "cust-101"}),
    )
    payload = json.loads(raw)

    assert payload == {
        "status": "not_found",
        "order_number": "SR-2026-9999",
        "message": "No order 'SR-2026-9999' was found for this customer.",
    }


def test_get_customer_orders_returns_orders_and_empty_states() -> None:
    order = _make_order()
    order_service = _FakeOrderService(orders=[order])
    tools = _build_tool_map(order_service=order_service)

    raw = tools["get_customer_orders"].invoke(
        {"limit": 3},
        config=RunnableConfig(configurable={"customer_id": "cust-101"}),
    )
    payload = json.loads(raw)

    assert payload["status"] == "ok"
    assert payload["count"] == 1
    assert len(payload["orders"]) == 1
    assert payload["orders"][0]["order_number"] == "SR-2026-1001"
    assert order_service.list_calls == [
        {"customer_id": "cust-101", "limit": 3, "reference_time": None}
    ]

    empty_service = _FakeOrderService(orders=[])
    empty_tools = _build_tool_map(order_service=empty_service)
    empty_raw = empty_tools["get_customer_orders"].invoke(
        {},
        config=RunnableConfig(configurable={"customer_id": "cust-empty"}),
    )
    empty_payload = json.loads(empty_raw)

    assert empty_payload["status"] == "empty"
    assert empty_payload["count"] == 0
    assert empty_payload["orders"] == []
    assert empty_payload["message"]


def test_order_tools_runtime_customer_id_precedence() -> None:
    # 1. configurable["customer_id"] overrides both default_customer_id and LLM argument
    order_service = _FakeOrderService(order=_make_order(customer_id="user-42"), orders=[])
    tools = _build_tool_map(
        order_service=order_service,
        default_customer_id="cust-default",
    )
    cfg = RunnableConfig(configurable={"customer_id": "  user-42  "})

    tools["get_order_status"].invoke(
        {"order_number": "SR-2026-1001", "customer_id": "cust-101"},
        config=cfg,
    )
    tools["get_customer_orders"].invoke(
        {"customer_id": "cust-101"},
        config=cfg,
    )
    assert order_service.status_calls[-1]["customer_id"] == "user-42"
    assert order_service.list_calls[-1]["customer_id"] == "user-42"

    # 2. default_customer_id overrides LLM argument when config omits customer_id
    tools["get_order_status"].invoke(
        {"order_number": "SR-2026-1001", "customer_id": "cust-101"},
        config=RunnableConfig(configurable={"customer_id": "   "}),
    )
    tools["get_customer_orders"].invoke({"customer_id": "cust-101"})
    assert order_service.status_calls[-1]["customer_id"] == "cust-default"
    assert order_service.list_calls[-1]["customer_id"] == "cust-default"

    # 3. Model-supplied customer_id is rejected when neither config nor default is set
    unbound_service = _FakeOrderService(order=_make_order(customer_id="cust-101"), orders=[])
    unbound_tools = _build_tool_map(order_service=unbound_service)
    status_unbound_err = json.loads(
        unbound_tools["get_order_status"].invoke(
            {"order_number": "SR-2026-1001", "customer_id": "  cust-other  "}
        )
    )
    list_unbound_err = json.loads(
        unbound_tools["get_customer_orders"].invoke({"customer_id": "  cust-other  "})
    )
    assert status_unbound_err["status"] == "error"
    assert status_unbound_err["error_type"] == "validation_error"
    assert "customer_id" in status_unbound_err["message"]
    assert list_unbound_err["status"] == "error"
    assert list_unbound_err["error_type"] == "validation_error"
    assert "customer_id" in list_unbound_err["message"]
    assert unbound_service.status_calls == []
    assert unbound_service.list_calls == []

    # 4. Blank/non-string configurable customer_id without default also rejects model argument
    non_str_status_err = json.loads(
        unbound_tools["get_order_status"].invoke(
            {"order_number": "SR-2026-1001", "customer_id": "cust-other"},
            config=RunnableConfig(configurable={"customer_id": 12345}),
        )
    )
    assert non_str_status_err["status"] == "error"
    assert non_str_status_err["error_type"] == "validation_error"
    assert "customer_id" in non_str_status_err["message"]
    assert unbound_service.status_calls == []

    # 5. Omitting customer_id everywhere returns validation_error without calling service
    missing_service = _FakeOrderService()
    missing_tools = _build_tool_map(order_service=missing_service)
    status_err = json.loads(
        missing_tools["get_order_status"].invoke({"order_number": "SR-2026-1001"})
    )
    list_err = json.loads(missing_tools["get_customer_orders"].invoke({}))

    assert status_err["status"] == "error"
    assert status_err["error_type"] == "validation_error"
    assert list_err["status"] == "error"
    assert list_err["error_type"] == "validation_error"
    assert missing_service.status_calls == []
    assert missing_service.list_calls == []


@pytest.mark.parametrize(
    ("tool_name", "bad_args", "expected_field"),
    [
        ("get_order_status", {"order_number": "   ", "customer_id": "cust-101"}, "order_number"),
        ("get_customer_orders", {"customer_id": "cust-101", "limit": 0}, "limit"),
        (
            "get_customer_orders",
            {"customer_id": "cust-101", "limit": MAX_ORDERS_TOOL_LIMIT + 1},
            "limit",
        ),
        ("get_customer_orders", {"customer_id": "cust-101", "limit": True}, "limit"),
    ],
)
def test_order_tools_validation_errors(
    tool_name: str,
    bad_args: dict[str, Any],
    expected_field: str,
) -> None:
    order_service = _FakeOrderService()
    tools = _build_tool_map(order_service=order_service, default_customer_id="cust-101")

    payload = json.loads(tools[tool_name].invoke(bad_args))
    assert payload["status"] == "error"
    assert payload["error_type"] == "validation_error"
    assert expected_field in payload["message"]
    assert order_service.status_calls == []
    assert order_service.list_calls == []


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("get_order_status", {"order_number": "SR-2026-1001"}),
        ("get_customer_orders", {}),
    ],
)
def test_order_tools_sanitize_backend_errors(
    tool_name: str,
    args: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    order_service = _FakeOrderService(
        error=RuntimeError("DB timeout for customer alice@example.com on db://secret@host")
    )
    tools = _build_tool_map(order_service=order_service, default_customer_id="cust-101")

    with caplog.at_level(logging.WARNING, logger="app.ai.tools"):
        raw = tools[tool_name].invoke(args)

    payload = json.loads(raw)
    assert payload["status"] == "error"
    assert payload["error_type"] == "tool_error"
    assert len(caplog.records) == 1
    assert tool_name in caplog.text
    assert "alice@example.com" not in raw
    assert "db://secret@host" not in raw
    assert "alice@example.com" not in caplog.text
    assert "db://secret@host" not in caplog.text


# ---------------------------------------------------------------------------
# 5. create_support_ticket
# ---------------------------------------------------------------------------


def test_create_support_ticket_happy_path_normalizes_inputs() -> None:
    ticket = _make_ticket(
        ticket_code="TCK-0001",
        thread_id="thread-abc",
        customer_id="user-42",
        order_number=None,
        category="return",
        summary="Headphones left earcup stopped working.",
    )
    ticket_service = _FakeTicketService(ticket=ticket)
    tools = _build_tool_map(ticket_service=ticket_service)

    raw = tools["create_support_ticket"].invoke(
        {
            "customer_id": "cust-injected",
            "category": "  Return  ",
            "summary": "  Headphones left earcup stopped working.  ",
            "order_number": "   ",
        },
        config=RunnableConfig(
            configurable={
                "customer_id": "user-42",
                "thread_id": "thread-abc",
            }
        ),
    )
    payload = json.loads(raw)

    assert payload["status"] == "ok"
    assert payload["ticket_code"] == "TCK-0001"
    assert payload["ticket"]["ticket_code"] == "TCK-0001"
    assert payload["ticket"]["customer_id"] == "user-42"
    assert payload["ticket"]["thread_id"] == "thread-abc"
    assert payload["ticket"]["order_number"] is None
    assert "TCK-0001" in payload["message"]
    assert ticket_service.calls == [
        {
            "thread_id": "thread-abc",
            "customer_id": "user-42",
            "category": TicketCategory.RETURN,
            "summary": "Headphones left earcup stopped working.",
            "order_number": None,
        }
    ]


def test_create_support_ticket_thread_id_precedence_and_fallback() -> None:
    ticket_service = _FakeTicketService()
    tools = _build_tool_map(
        ticket_service=ticket_service,
        default_customer_id="cust-default",
        default_thread_id="thread-default",
    )

    # Config thread_id overrides default_thread_id
    tools["create_support_ticket"].invoke(
        {"category": "delivery", "summary": "Package delayed.", "order_number": "SR-2026-1001"},
        config=RunnableConfig(configurable={"thread_id": "thread-runtime"}),
    )
    assert ticket_service.calls[-1]["thread_id"] == "thread-runtime"
    assert ticket_service.calls[-1]["order_number"] == "SR-2026-1001"

    # Falls back to default_thread_id and default_customer_id when config omits/blanks them,
    # while ignoring any model-supplied customer_id argument
    tools["create_support_ticket"].invoke(
        {
            "customer_id": "cust-injected",
            "category": "warranty",
            "summary": "Battery swelling.",
        },
        config=RunnableConfig(configurable={"thread_id": "   ", "customer_id": "   "}),
    )
    assert ticket_service.calls[-1]["thread_id"] == "thread-default"
    assert ticket_service.calls[-1]["customer_id"] == "cust-default"


def test_create_support_ticket_missing_thread_id_or_customer_id_returns_validation_error() -> None:
    ticket_service = _FakeTicketService()
    tools = _build_tool_map(ticket_service=ticket_service)

    # Missing thread_id even when customer_id is present
    missing_thread = json.loads(
        tools["create_support_ticket"].invoke(
            {"category": "return", "summary": "Want to return laptop."},
            config=RunnableConfig(configurable={"customer_id": "cust-101"}),
        )
    )
    assert missing_thread["status"] == "error"
    assert missing_thread["error_type"] == "validation_error"
    assert "thread_id" in missing_thread["message"]

    # Missing customer_id even when thread_id is present
    missing_customer = json.loads(
        tools["create_support_ticket"].invoke(
            {"category": "return", "summary": "Want to return laptop."},
            config=RunnableConfig(configurable={"thread_id": "thread-1"}),
        )
    )
    assert missing_customer["status"] == "error"
    assert missing_customer["error_type"] == "validation_error"
    assert "customer_id" in missing_customer["message"]

    # Model-supplied customer_id is rejected when neither config nor default_customer_id is set
    injected_customer = json.loads(
        tools["create_support_ticket"].invoke(
            {
                "customer_id": "cust-other",
                "category": "return",
                "summary": "Want to return laptop.",
            },
            config=RunnableConfig(configurable={"thread_id": "thread-1"}),
        )
    )
    assert injected_customer["status"] == "error"
    assert injected_customer["error_type"] == "validation_error"
    assert "customer_id" in injected_customer["message"]

    assert ticket_service.calls == []


@pytest.mark.parametrize(
    ("bad_args", "sensitive_input"),
    [
        ({"category": "refund-secret-token", "summary": "Need refund."}, "refund-secret-token"),
        ({"category": "return", "summary": ""}, None),
        ({"category": "return", "summary": "   \n  "}, None),
    ],
)
def test_create_support_ticket_validation_errors_do_not_echo_raw_input(
    bad_args: dict[str, Any],
    sensitive_input: str | None,
) -> None:
    ticket_service = _FakeTicketService()
    tools = _build_tool_map(
        ticket_service=ticket_service,
        default_customer_id="cust-101",
        default_thread_id="thread-1",
    )

    raw = tools["create_support_ticket"].invoke(bad_args)
    payload = json.loads(raw)

    assert payload["status"] == "error"
    assert payload["error_type"] == "validation_error"
    if sensitive_input is not None:
        assert sensitive_input not in raw
    assert ticket_service.calls == []


@pytest.mark.parametrize(
    ("error", "expected_error_type"),
    [
        (
            TicketStorageError(
                "Insert failed on postgresql://admin:topsecret@db.prod:5432/shop_resolver"
            ),
            "storage_error",
        ),
        (
            RuntimeError("Unexpected crash with token=ghp_supersecret and user=bob@example.com"),
            "tool_error",
        ),
    ],
)
def test_create_support_ticket_sanitizes_storage_and_unexpected_errors(
    error: Exception,
    expected_error_type: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ticket_service = _FakeTicketService(error=error)
    tools = _build_tool_map(
        ticket_service=ticket_service,
        default_customer_id="cust-101",
        default_thread_id="thread-1",
    )

    with caplog.at_level(logging.WARNING, logger="app.ai.tools"):
        raw = tools["create_support_ticket"].invoke(
            {"category": "warranty", "summary": "Screen flickers after update."}
        )

    payload = json.loads(raw)
    assert payload["status"] == "error"
    assert payload["error_type"] == expected_error_type
    for sensitive in ("topsecret", "db.prod", "ghp_supersecret", "bob@example.com"):
        assert sensitive not in raw
        assert sensitive not in caplog.text
    assert "create_support_ticket" in caplog.text
    assert type(error).__name__ in caplog.text


# ---------------------------------------------------------------------------
# 6. Agent Tool-Call Dispatch Integration (Offline)
# ---------------------------------------------------------------------------


def test_tool_call_dispatch_returns_tool_messages_with_json_content() -> None:
    rag_service = _FakeRAGService(
        chunks=[
            _FakeChunk(
                content="Standard shipping takes 3-5 business days.",
                chunk_metadata={"source": "shipping_policy.md", "category": "shipping"},
                similarity=0.93,
            )
        ]
    )
    order_service = _FakeOrderService(order=None)
    ticket_service = _FakeTicketService(
        ticket=_make_ticket(
            ticket_code="TCK-0042",
            thread_id="thread-dispatch",
            customer_id="cust-dispatch",
            category="delivery",
            summary="Order missing after delivery scan.",
            order_number="SR-2026-2002",
        )
    )
    tools = _build_tool_map(
        rag_service=rag_service,
        order_service=order_service,
        ticket_service=ticket_service,
    )
    cfg = RunnableConfig(
        configurable={
            "customer_id": "cust-dispatch",
            "thread_id": "thread-dispatch",
        }
    )

    # Happy path: search_knowledge_base
    kb_msg = tools["search_knowledge_base"].invoke(
        {
            "name": "search_knowledge_base",
            "args": {"query": "shipping speed"},
            "id": "call_kb_1",
            "type": "tool_call",
        },
        config=cfg,
    )
    assert isinstance(kb_msg, ToolMessage)
    assert kb_msg.tool_call_id == "call_kb_1"
    assert isinstance(kb_msg.content, str)
    kb_payload = json.loads(kb_msg.content)
    assert kb_payload["status"] == "ok"
    assert kb_payload["sources"] == ["shipping_policy.md"]

    # Happy path: create_support_ticket
    ticket_msg = tools["create_support_ticket"].invoke(
        {
            "name": "create_support_ticket",
            "args": {
                "category": "Delivery",
                "summary": "Order missing after delivery scan.",
                "order_number": "SR-2026-2002",
            },
            "id": "call_ticket_1",
            "type": "tool_call",
        },
        config=cfg,
    )
    assert isinstance(ticket_msg, ToolMessage)
    assert ticket_msg.tool_call_id == "call_ticket_1"
    assert isinstance(ticket_msg.content, str)
    ticket_payload = json.loads(ticket_msg.content)
    assert ticket_payload["status"] == "ok"
    assert ticket_payload["ticket_code"] == "TCK-0042"

    # Missing record path: get_order_status
    missing_order_msg = tools["get_order_status"].invoke(
        {
            "name": "get_order_status",
            "args": {"order_number": "SR-2026-UNKNOWN"},
            "id": "call_order_1",
            "type": "tool_call",
        },
        config=cfg,
    )
    assert isinstance(missing_order_msg, ToolMessage)
    assert missing_order_msg.tool_call_id == "call_order_1"
    assert isinstance(missing_order_msg.content, str)
    order_payload = json.loads(missing_order_msg.content)
    assert order_payload["status"] == "not_found"
    assert order_payload["order_number"] == "SR-2026-UNKNOWN"

    # Validation error path: search_products
    bad_products_msg = tools["search_products"].invoke(
        {
            "name": "search_products",
            "args": {"max_price": -5},
            "id": "call_prod_1",
            "type": "tool_call",
        },
        config=cfg,
    )
    assert isinstance(bad_products_msg, ToolMessage)
    assert bad_products_msg.tool_call_id == "call_prod_1"
    assert isinstance(bad_products_msg.content, str)
    prod_payload = json.loads(bad_products_msg.content)
    assert prod_payload["status"] == "error"
    assert prod_payload["error_type"] == "validation_error"


# ---------------------------------------------------------------------------
# 7. Layer Boundary Assertions (AST)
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


def test_tools_module_preserves_strict_layer_boundaries() -> None:
    tools_path = REPO_ROOT / "app" / "ai" / "tools.py"
    imported = _collect_resolved_imports(tools_path, package_parts=("app", "ai"))

    forbidden_prefixes = (
        "sqlalchemy",
        "app.db",
        "app.repositories",
        "fastapi",
        "starlette",
    )
    violations = sorted(
        module
        for module in imported
        if any(module == prefix or module.startswith(f"{prefix}.") for prefix in forbidden_prefixes)
    )
    assert violations == []
