import json
import logging
import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any, Protocol

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.schemas.order import OrderResponse
from app.schemas.product import ProductResponse
from app.schemas.ticket import TicketCategory, TicketResponse
from app.services.rag import DEFAULT_RAG_TOP_K, RAGError, format_source_citation
from app.services.ticket import TicketStorageError

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_ORDERS_TOOL_LIMIT",
    "DEFAULT_PRODUCT_TOOL_LIMIT",
    "MAX_KB_TOOL_TOP_K",
    "MAX_ORDERS_TOOL_LIMIT",
    "MAX_PRODUCT_TOOL_LIMIT",
    "TOOL_NAMES",
    "CreateSupportTicketInput",
    "GetCustomerOrdersInput",
    "GetOrderStatusInput",
    "OrderServiceProtocol",
    "ProductServiceProtocol",
    "RAGServiceProtocol",
    "RetrievedChunkProtocol",
    "SearchKnowledgeBaseInput",
    "SearchProductsInput",
    "TicketServiceProtocol",
    "build_agent_tools",
]

MAX_KB_TOOL_TOP_K = 10
DEFAULT_PRODUCT_TOOL_LIMIT = 10
MAX_PRODUCT_TOOL_LIMIT = 20
DEFAULT_ORDERS_TOOL_LIMIT = 10
MAX_ORDERS_TOOL_LIMIT = 20

TOOL_NAMES: tuple[str, ...] = (
    "search_knowledge_base",
    "search_products",
    "get_order_status",
    "get_customer_orders",
    "create_support_ticket",
)


class RetrievedChunkProtocol(Protocol):
    """Minimal chunk contract required by ``search_knowledge_base``."""

    @property
    def content(self) -> str: ...

    @property
    def chunk_metadata(self) -> Mapping[str, Any]: ...

    @property
    def similarity(self) -> float: ...


class RAGServiceProtocol(Protocol):
    """Service contract required by ``search_knowledge_base``."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> Sequence[RetrievedChunkProtocol]: ...


class ProductServiceProtocol(Protocol):
    """Service contract required by ``search_products``."""

    def search_products(
        self,
        query: str | None = None,
        *,
        category: str | None = None,
        max_price: Decimal | float | int | None = None,
        in_stock_only: bool = False,
        limit: int = DEFAULT_PRODUCT_TOOL_LIMIT,
    ) -> list[ProductResponse]: ...


class OrderServiceProtocol(Protocol):
    """Service contract required by customer order inspection tools."""

    def get_order_status(
        self,
        *,
        order_number: str,
        customer_id: str,
        reference_time: datetime | None = None,
    ) -> OrderResponse | None: ...

    def get_customer_orders(
        self,
        customer_id: str,
        *,
        limit: int = DEFAULT_ORDERS_TOOL_LIMIT,
        reference_time: datetime | None = None,
    ) -> list[OrderResponse]: ...


class TicketServiceProtocol(Protocol):
    """Service contract required by ``create_support_ticket``."""

    def create_ticket(
        self,
        *,
        thread_id: str,
        customer_id: str,
        category: TicketCategory | str,
        summary: str,
        order_number: str | None = None,
    ) -> TicketResponse: ...


def _reject_bool_int(value: object, *, field_name: str) -> object:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, not a boolean.")
    return value


def _normalize_required_str(value: str, *, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank.")
    return stripped


def _normalize_optional_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


class SearchKnowledgeBaseInput(BaseModel):
    """Input arguments for searching the store policies and product manuals knowledge base."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(
        min_length=1,
        description=(
            "Question or keywords to search across store policies (returns, shipping, "
            "warranty, payments, FAQ) and product manuals."
        ),
    )
    top_k: int = Field(
        default=DEFAULT_RAG_TOP_K,
        ge=1,
        le=MAX_KB_TOOL_TOP_K,
        description="Maximum number of knowledge-base passages to return (1-10).",
    )

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        return _normalize_required_str(value, field_name="query")

    @field_validator("top_k", mode="before")
    @classmethod
    def _validate_top_k(cls, value: object) -> object:
        return _reject_bool_int(value, field_name="top_k")


class SearchProductsInput(BaseModel):
    """Input arguments for searching the electronics storefront product catalog."""

    model_config = ConfigDict(frozen=True)

    query: str | None = Field(
        default=None,
        description="Optional keywords matching product name, SKU, category, or technical specs.",
    )
    category: str | None = Field(
        default=None,
        description=(
            "Optional product category filter (audio, laptops, monitors, peripherals, accessories)."
        ),
    )
    max_price: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional maximum unit price budget in USD.",
    )
    in_stock_only: bool = Field(
        default=False,
        description="Set to true to return only products currently in stock (stock_qty > 0).",
    )
    limit: int = Field(
        default=DEFAULT_PRODUCT_TOOL_LIMIT,
        ge=1,
        le=MAX_PRODUCT_TOOL_LIMIT,
        description="Maximum number of catalog items to return (1-20).",
    )

    @field_validator("query", "category")
    @classmethod
    def _validate_optional_filters(cls, value: str | None) -> str | None:
        return _normalize_optional_str(value)

    @field_validator("max_price", mode="before")
    @classmethod
    def _reject_invalid_max_price(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("max_price must be a finite non-negative number.")
        if isinstance(value, int | float):
            try:
                numeric = float(value)
            except OverflowError as exc:
                raise ValueError("max_price must be a finite non-negative number.") from exc
            if not math.isfinite(numeric):
                raise ValueError("max_price must be a finite non-negative number.")
        if isinstance(value, Decimal) and not value.is_finite():
            raise ValueError("max_price must be a finite non-negative number.")
        return value

    @field_validator("max_price")
    @classmethod
    def _validate_finite_max_price(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("max_price must be a finite non-negative number.")
        return value

    @field_validator("limit", mode="before")
    @classmethod
    def _validate_limit(cls, value: object) -> object:
        return _reject_bool_int(value, field_name="limit")


class GetOrderStatusInput(BaseModel):
    """Input arguments for retrieving a customer's order status and return eligibility."""

    model_config = ConfigDict(frozen=True)

    order_number: str = Field(
        min_length=1,
        description="Order number to inspect (for example, SR-2026-1001).",
    )
    customer_id: str | None = Field(
        default=None,
        description=(
            "Ignored at runtime; order lookups are always scoped to the active session customer."
        ),
    )

    @field_validator("order_number")
    @classmethod
    def _validate_order_number(cls, value: str) -> str:
        return _normalize_required_str(value, field_name="order_number")

    @field_validator("customer_id")
    @classmethod
    def _validate_customer_id(cls, value: str | None) -> str | None:
        return _normalize_optional_str(value)


class GetCustomerOrdersInput(BaseModel):
    """Input arguments for listing a customer's recent orders."""

    model_config = ConfigDict(frozen=True)

    customer_id: str | None = Field(
        default=None,
        description=(
            "Ignored at runtime; order listings are always scoped to the active session customer."
        ),
    )
    limit: int = Field(
        default=DEFAULT_ORDERS_TOOL_LIMIT,
        ge=1,
        le=MAX_ORDERS_TOOL_LIMIT,
        description="Maximum number of recent orders to return (1-20).",
    )

    @field_validator("customer_id")
    @classmethod
    def _validate_customer_id(cls, value: str | None) -> str | None:
        return _normalize_optional_str(value)

    @field_validator("limit", mode="before")
    @classmethod
    def _validate_limit(cls, value: object) -> object:
        return _reject_bool_int(value, field_name="limit")


class CreateSupportTicketInput(BaseModel):
    """Input arguments for creating a customer support escalation ticket."""

    model_config = ConfigDict(frozen=True)

    customer_id: str | None = Field(
        default=None,
        description=(
            "Ignored at runtime; support tickets are always scoped to the active session customer."
        ),
    )
    category: TicketCategory = Field(
        description="Ticket category: 'return', 'warranty', 'delivery', or 'other'.",
    )
    summary: str = Field(
        min_length=1,
        description=(
            "Concise summary of the customer's issue, return request, or escalation reason."
        ),
    )
    order_number: str | None = Field(
        default=None,
        description="Optional related order number (for example, SR-2026-1001).",
    )

    @field_validator("category", mode="before")
    @classmethod
    def _normalize_category(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("summary")
    @classmethod
    def _validate_summary(cls, value: str) -> str:
        return _normalize_required_str(value, field_name="summary")

    @field_validator("customer_id", "order_number")
    @classmethod
    def _validate_optional_fields(cls, value: str | None) -> str | None:
        return _normalize_optional_str(value)


def _serialize_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _error_response(error_type: str, message: str) -> str:
    return _serialize_json(
        {
            "status": "error",
            "error_type": error_type,
            "message": message,
        }
    )


def _format_validation_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ())) or "input"
            msg = str(err.get("msg", "Invalid value."))
            parts.append(f"{loc}: {msg}")
        message = "; ".join(parts) if parts else "Invalid tool arguments."
    else:
        message = "Invalid tool arguments."
    return _error_response("validation_error", message)


def _extract_configurable_str(config: RunnableConfig | None, key: str) -> str | None:
    if not isinstance(config, Mapping):
        return None
    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping):
        return None
    raw = configurable.get(key)
    if isinstance(raw, str):
        stripped = raw.strip()
        return stripped or None
    return None


def _normalize_default_context(value: str | None, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-blank string when provided.")
    return value.strip()


def _resolve_customer_id(
    config: RunnableConfig | None,
    *,
    default_customer_id: str | None,
) -> str:
    from_config = _extract_configurable_str(config, "customer_id")
    if from_config is not None:
        return from_config
    if default_customer_id is not None:
        return default_customer_id
    raise ValueError("customer_id is required in runtime config.")


def _resolve_thread_id(
    config: RunnableConfig | None,
    *,
    default_thread_id: str | None,
) -> str:
    from_config = _extract_configurable_str(config, "thread_id")
    if from_config is not None:
        return from_config
    if default_thread_id is not None:
        return default_thread_id
    raise ValueError("thread_id is required in runtime config to create a support ticket.")


def _extract_chunk_category(chunk_metadata: Mapping[str, Any]) -> str | None:
    if not isinstance(chunk_metadata, Mapping):
        return None
    raw_category = chunk_metadata.get("category")
    if isinstance(raw_category, str):
        stripped = raw_category.strip()
        return stripped or None
    return None


def build_agent_tools(
    *,
    rag_service: RAGServiceProtocol,
    product_service: ProductServiceProtocol,
    order_service: OrderServiceProtocol,
    ticket_service: TicketServiceProtocol,
    default_customer_id: str | None = None,
    default_thread_id: str | None = None,
) -> list[StructuredTool]:
    """Build the 5 LangChain tools for the customer support agent with injected services."""
    bound_customer_id = _normalize_default_context(
        default_customer_id,
        field_name="default_customer_id",
    )
    bound_thread_id = _normalize_default_context(
        default_thread_id,
        field_name="default_thread_id",
    )

    def _search_knowledge_base(
        query: str,
        top_k: int = DEFAULT_RAG_TOP_K,
        *,
        config: RunnableConfig,
    ) -> str:
        """Search store policies and product manuals in the knowledge base."""
        _ = config
        tool_name = "search_knowledge_base"
        try:
            chunks = rag_service.retrieve(query, top_k=top_k)
        except ValidationError as exc:
            return _format_validation_error(exc)
        except ValueError as exc:
            return _error_response("validation_error", str(exc))
        except RAGError as exc:
            logger.warning("Tool %s failed (%s)", tool_name, type(exc).__name__)
            return _error_response(
                "retrieval_error",
                "Knowledge base search is temporarily unavailable.",
            )
        except Exception as exc:
            logger.warning("Tool %s failed (%s)", tool_name, type(exc).__name__)
            return _error_response(
                "tool_error",
                f"Unable to complete {tool_name} right now. Please try again later.",
            )

        if not chunks:
            return _serialize_json(
                {
                    "status": "empty",
                    "query": query,
                    "sources": [],
                    "chunks": [],
                    "message": "No relevant store policy or manual passages matched the query.",
                }
            )

        seen_sources: set[str] = set()
        sources: list[str] = []
        chunk_items: list[dict[str, Any]] = []
        for chunk in chunks:
            citation = format_source_citation(chunk.chunk_metadata)
            if citation not in seen_sources:
                seen_sources.add(citation)
                sources.append(citation)
            chunk_items.append(
                {
                    "source": citation,
                    "category": _extract_chunk_category(chunk.chunk_metadata),
                    "similarity": round(float(chunk.similarity), 4),
                    "content": chunk.content.strip(),
                }
            )

        return _serialize_json(
            {
                "status": "ok",
                "query": query,
                "sources": sources,
                "chunks": chunk_items,
            }
        )

    def _search_products(
        query: str | None = None,
        category: str | None = None,
        max_price: float | None = None,
        in_stock_only: bool = False,
        limit: int = DEFAULT_PRODUCT_TOOL_LIMIT,
        *,
        config: RunnableConfig,
    ) -> str:
        """Search the electronics storefront product catalog."""
        _ = config
        tool_name = "search_products"
        try:
            products = product_service.search_products(
                query=query,
                category=category,
                max_price=max_price,
                in_stock_only=in_stock_only,
                limit=limit,
            )
        except ValidationError as exc:
            return _format_validation_error(exc)
        except ValueError as exc:
            return _error_response("validation_error", str(exc))
        except Exception as exc:
            logger.warning("Tool %s failed (%s)", tool_name, type(exc).__name__)
            return _error_response(
                "tool_error",
                f"Unable to complete {tool_name} right now. Please try again later.",
            )

        if not products:
            return _serialize_json(
                {
                    "status": "empty",
                    "count": 0,
                    "products": [],
                    "message": "No matching products were found.",
                }
            )

        return _serialize_json(
            {
                "status": "ok",
                "count": len(products),
                "products": [product.model_dump(mode="json") for product in products],
            }
        )

    def _get_order_status(
        order_number: str,
        customer_id: str | None = None,
        *,
        config: RunnableConfig,
    ) -> str:
        """Look up a single customer order's status, tracking, and return eligibility."""
        _ = customer_id
        tool_name = "get_order_status"
        try:
            resolved_customer_id = _resolve_customer_id(
                config,
                default_customer_id=bound_customer_id,
            )
            order = order_service.get_order_status(
                order_number=order_number,
                customer_id=resolved_customer_id,
            )
        except ValidationError as exc:
            return _format_validation_error(exc)
        except ValueError as exc:
            return _error_response("validation_error", str(exc))
        except Exception as exc:
            logger.warning("Tool %s failed (%s)", tool_name, type(exc).__name__)
            return _error_response(
                "tool_error",
                f"Unable to complete {tool_name} right now. Please try again later.",
            )

        if order is None:
            return _serialize_json(
                {
                    "status": "not_found",
                    "order_number": order_number,
                    "message": f"No order '{order_number}' was found for this customer.",
                }
            )

        return _serialize_json(
            {
                "status": "ok",
                "order": order.model_dump(mode="json"),
            }
        )

    def _get_customer_orders(
        customer_id: str | None = None,
        limit: int = DEFAULT_ORDERS_TOOL_LIMIT,
        *,
        config: RunnableConfig,
    ) -> str:
        """List recent orders belonging to the customer."""
        _ = customer_id
        tool_name = "get_customer_orders"
        try:
            resolved_customer_id = _resolve_customer_id(
                config,
                default_customer_id=bound_customer_id,
            )
            orders = order_service.get_customer_orders(
                resolved_customer_id,
                limit=limit,
            )
        except ValidationError as exc:
            return _format_validation_error(exc)
        except ValueError as exc:
            return _error_response("validation_error", str(exc))
        except Exception as exc:
            logger.warning("Tool %s failed (%s)", tool_name, type(exc).__name__)
            return _error_response(
                "tool_error",
                f"Unable to complete {tool_name} right now. Please try again later.",
            )

        if not orders:
            return _serialize_json(
                {
                    "status": "empty",
                    "count": 0,
                    "orders": [],
                    "message": "No orders were found for this customer.",
                }
            )

        return _serialize_json(
            {
                "status": "ok",
                "count": len(orders),
                "orders": [order.model_dump(mode="json") for order in orders],
            }
        )

    def _create_support_ticket(
        category: TicketCategory,
        summary: str,
        customer_id: str | None = None,
        order_number: str | None = None,
        *,
        config: RunnableConfig,
    ) -> str:
        """Create a support ticket for a return, warranty claim, delivery issue, or escalation."""
        _ = customer_id
        tool_name = "create_support_ticket"
        try:
            resolved_customer_id = _resolve_customer_id(
                config,
                default_customer_id=bound_customer_id,
            )
            resolved_thread_id = _resolve_thread_id(
                config,
                default_thread_id=bound_thread_id,
            )
            ticket = ticket_service.create_ticket(
                thread_id=resolved_thread_id,
                customer_id=resolved_customer_id,
                category=category,
                summary=summary,
                order_number=order_number,
            )
        except ValidationError as exc:
            return _format_validation_error(exc)
        except ValueError as exc:
            return _error_response("validation_error", str(exc))
        except TicketStorageError as exc:
            logger.warning("Tool %s failed (%s)", tool_name, type(exc).__name__)
            return _error_response(
                "storage_error",
                "Support ticket service is temporarily unavailable.",
            )
        except Exception as exc:
            logger.warning("Tool %s failed (%s)", tool_name, type(exc).__name__)
            return _error_response(
                "tool_error",
                f"Unable to complete {tool_name} right now. Please try again later.",
            )

        return _serialize_json(
            {
                "status": "ok",
                "ticket_code": ticket.ticket_code,
                "ticket": ticket.model_dump(mode="json"),
                "message": f"Support ticket {ticket.ticket_code} has been created.",
            }
        )

    return [
        StructuredTool.from_function(
            func=_search_knowledge_base,
            name="search_knowledge_base",
            description=(
                "Search Shop Resolver Electronics' knowledge base for store policies "
                "(returns, shipping, warranty, payments, FAQ) and product manuals. "
                "Use this before answering policy or troubleshooting questions and cite "
                "the returned sources."
            ),
            args_schema=SearchKnowledgeBaseInput,
            response_format="content",
            handle_validation_error=_format_validation_error,
        ),
        StructuredTool.from_function(
            func=_search_products,
            name="search_products",
            description=(
                "Search the Shop Resolver Electronics product catalog by keywords, "
                "category, maximum price budget, or stock availability. Returns matching "
                "products with SKU, price, stock status, warranty months, and specs."
            ),
            args_schema=SearchProductsInput,
            response_format="content",
            handle_validation_error=_format_validation_error,
        ),
        StructuredTool.from_function(
            func=_get_order_status,
            name="get_order_status",
            description=(
                "Look up a specific customer order by order number to inspect its "
                "fulfillment status, tracking number, purchased items, delivery date, "
                "and evaluated return eligibility."
            ),
            args_schema=GetOrderStatusInput,
            response_format="content",
            handle_validation_error=_format_validation_error,
        ),
        StructuredTool.from_function(
            func=_get_customer_orders,
            name="get_customer_orders",
            description=(
                "List the customer's recent orders newest-first, including order numbers, "
                "statuses, items, tracking numbers, and return eligibility."
            ),
            args_schema=GetCustomerOrdersInput,
            response_format="content",
            handle_validation_error=_format_validation_error,
        ),
        StructuredTool.from_function(
            func=_create_support_ticket,
            name="create_support_ticket",
            description=(
                "Create a customer support ticket for a return request, warranty claim, "
                "delivery issue, or human escalation. Returns the generated ticket_code "
                "and full ticket record."
            ),
            args_schema=CreateSupportTicketInput,
            response_format="content",
            handle_validation_error=_format_validation_error,
        ),
    ]
