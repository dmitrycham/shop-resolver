import ast
import json
import logging
import sys
import tomllib
import types
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from threading import Barrier
from typing import Any
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import BaseCallbackHandler, CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

import app.ai as ai_package
from app.ai import observability as observability_module
from app.ai.checkpointer import close_checkpointer
from app.ai.graph import build_chat_graph
from app.ai.observability import (
    DEFAULT_LANGFUSE_HOST,
    LANGFUSE_APP_TAG,
    build_langfuse_runnable_config,
    create_langfuse_callback_handler,
    flush_langfuse,
    get_langfuse_client,
    initialize_langfuse,
    is_langfuse_configured,
    normalize_langfuse_host,
    shutdown_langfuse,
)
from app.api.dependencies import get_chat_service, get_health_service
from app.api.v1 import chat as chat_api
from app.core.config import Settings
from app.db.session import dispose_engine
from app.main import create_app
from app.repositories.knowledge import RetrievedChunk
from app.schemas.chat import ChatRequest, IntentClassification, IntentType
from app.schemas.health import HealthResponse
from app.schemas.order import OrderItemResponse, OrderResponse, ReturnEligibility
from app.schemas.product import ProductResponse
from app.schemas.ticket import TicketCategory, TicketResponse
from app.services import chat as chat_service_module
from app.services.chat import ChatService
from app.services.rag import RAGService

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _reset_runtime_state(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Reset observability singleton, logger flags, and chat runtime state between tests."""
    # Earlier Alembic tests call fileConfig() with disable_existing_loggers=True.
    monkeypatch.setattr(observability_module.logger, "disabled", False)
    monkeypatch.setattr(chat_service_module.logger, "disabled", False)
    monkeypatch.setattr(chat_api.logger, "disabled", False)
    monkeypatch.setattr(chat_api, "_stream_admission_gate", chat_api._StreamAdmissionGate())
    chat_service_module._thread_claim_coordinator._claimed_owners.clear()
    chat_service_module._thread_claim_coordinator._slots.clear()
    shutdown_langfuse()
    close_checkpointer()
    dispose_engine()
    yield
    shutdown_langfuse()
    chat_service_module._thread_claim_coordinator._claimed_owners.clear()
    chat_service_module._thread_claim_coordinator._slots.clear()
    close_checkpointer()
    dispose_engine()


# ---------------------------------------------------------------------------
# Offline Fakes & Helpers
# ---------------------------------------------------------------------------


def _make_settings(**overrides: Any) -> Settings:
    """Create an isolated Settings instance without reading any local .env file."""
    defaults: dict[str, Any] = {
        "app_env": "test",
        "langfuse_public_key": None,
        "langfuse_secret_key": None,
        "langfuse_host": None,
        "embedding_dim": 1536,
        "similarity_threshold": 0.5,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _install_fake_langfuse_sdk(
    monkeypatch: pytest.MonkeyPatch,
    *,
    langfuse_cls: type[Any],
    callback_handler_cls: type[Any],
) -> None:
    """Install fake ``langfuse`` and ``langfuse.langchain`` modules into ``sys.modules``."""
    langfuse_mod = types.ModuleType("langfuse")
    langfuse_mod.Langfuse = langfuse_cls  # type: ignore[attr-defined]
    langchain_mod = types.ModuleType("langfuse.langchain")
    langchain_mod.CallbackHandler = callback_handler_cls  # type: ignore[attr-defined]
    langfuse_mod.langchain = langchain_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langfuse", langfuse_mod)
    monkeypatch.setitem(sys.modules, "langfuse.langchain", langchain_mod)


class _RecordingCallbackHandler(BaseCallbackHandler):
    """Offline BaseCallbackHandler capturing chain, LLM, and tool events with metadata."""

    def __init__(self, *, public_key: str | None = None) -> None:
        super().__init__()
        self.public_key = public_key
        self.chain_starts: list[dict[str, Any]] = []
        self.llm_starts: list[dict[str, Any]] = []
        self.tool_starts: list[dict[str, Any]] = []

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        _ = (inputs, run_id, parent_run_id)
        name = kwargs.get("name") or (serialized or {}).get("name")
        self.chain_starts.append(
            {
                "name": name,
                "tags": list(tags or []),
                "metadata": dict(metadata or {}),
            }
        )

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        _ = (messages, run_id, parent_run_id)
        name = kwargs.get("name") or serialized.get("name")
        self.llm_starts.append(
            {
                "name": name,
                "tags": list(tags or []),
                "metadata": dict(metadata or {}),
            }
        )

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        _ = (input_str, run_id, parent_run_id, inputs, kwargs)
        self.tool_starts.append(
            {
                "name": serialized.get("name"),
                "tags": list(tags or []),
                "metadata": dict(metadata or {}),
            }
        )


def _parse_sse_frames(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse SSE text into (event_name, json_payload) pairs."""
    normalized = raw_text.replace("\r\n", "\n")
    if normalized:
        assert normalized.endswith("\n\n")
    parsed: list[tuple[str, dict[str, Any]]] = []
    for frame in [f for f in normalized.split("\n\n") if f]:
        lines = frame.split("\n")
        assert len(lines) == 2
        assert lines[0].startswith("event: ")
        assert lines[1].startswith("data: ")
        parsed.append((lines[0][len("event: ") :], json.loads(lines[1][len("data: ") :])))
    return parsed


class _FakeEmbeddings(Embeddings):
    def __init__(self, dim: int = 1536) -> None:
        self._dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        _ = text
        return [0.2] + [0.0] * (self._dim - 1)


class _FakeKnowledgeRepository:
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
        _ = (query_embedding, top_k, similarity_threshold, expected_space)
        return list(self._chunks)


class _FakeProductService:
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
        return []


class _FakeOrderService:
    def __init__(self, order: OrderResponse) -> None:
        self._order = order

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
        return [self._order]


class _FakeTicketService:
    def create_ticket(
        self,
        *,
        thread_id: str,
        customer_id: str,
        category: TicketCategory | str,
        summary: str,
        order_number: str | None = None,
    ) -> TicketResponse:
        return TicketResponse(
            id=1,
            ticket_code="TCK-9001",
            thread_id=thread_id,
            customer_id=customer_id,
            order_number=order_number,
            category=str(category),
            summary=summary,
            status="open",
            created_at=datetime(2026, 12, 20, 12, 0, tzinfo=UTC),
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
    """Offline BaseChatModel that emits real AIMessageChunks and fires LangChain callbacks."""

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


# ---------------------------------------------------------------------------
# 1. No-Op Behavior When Langfuse Keys Are Omitted
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("public_key", "secret_key"),
    [
        (None, None),
        ("", ""),
        ("   ", "   "),
        ("pk-lf-only-public", None),
        ("pk-lf-only-public", "   "),
        (None, "sk-lf-only-secret"),
        ("   ", "sk-lf-only-secret"),
    ],
)
def test_noop_when_langfuse_keys_omitted_or_blank(
    monkeypatch: pytest.MonkeyPatch,
    public_key: str | None,
    secret_key: str | None,
) -> None:
    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Langfuse SDK must not be invoked when keys are missing: {args}")

    monkeypatch.setattr(observability_module, "_build_langfuse_client", _fail_if_called)
    monkeypatch.setattr(observability_module, "_build_callback_handler", _fail_if_called)

    cfg = _make_settings(
        langfuse_public_key=public_key,
        langfuse_secret_key=secret_key,
        langfuse_host="https://cloud.langfuse.com",
    )

    assert is_langfuse_configured(cfg) is False
    assert initialize_langfuse(app_settings=cfg) is None
    assert get_langfuse_client(app_settings=cfg) is None
    assert create_langfuse_callback_handler(app_settings=cfg) is None
    assert (
        build_langfuse_runnable_config(
            thread_id="thread-1",
            customer_id="cust-1",
            app_settings=cfg,
        )
        == {}
    )
    # Flush and shutdown must succeed as strict no-ops.
    flush_langfuse()
    shutdown_langfuse()


# ---------------------------------------------------------------------------
# 2. Host Validation & Security (normalize_langfuse_host)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_host", "expected"),
    [
        (None, DEFAULT_LANGFUSE_HOST),
        ("", DEFAULT_LANGFUSE_HOST),
        ("   ", DEFAULT_LANGFUSE_HOST),
        ("https://us.cloud.langfuse.com", "https://us.cloud.langfuse.com"),
        ("  https://us.cloud.langfuse.com  ", "https://us.cloud.langfuse.com"),
        ("https://langfuse.internal:8443", "https://langfuse.internal:8443"),
        ("http://localhost:3000", "http://localhost:3000"),
        ("http://127.0.0.1:3000", "http://127.0.0.1:3000"),
        ("http://[::1]:3000", "http://[::1]:3000"),
        ("http://host.docker.internal:3000", "http://host.docker.internal:3000"),
    ],
)
def test_normalize_langfuse_host_accepts_valid_urls(
    raw_host: str | None,
    expected: str,
) -> None:
    assert normalize_langfuse_host(raw_host) == expected


@pytest.mark.parametrize(
    ("invalid_host", "sensitive_token"),
    [
        ("http://langfuse.example.com", "langfuse.example.com"),
        ("http://cloud.langfuse.com:3000", "cloud.langfuse.com"),
        ("https://alice:super-secret-pass@cloud.langfuse.com", "super-secret-pass"),
        ("https://token-only-secret@cloud.langfuse.com", "token-only-secret"),
        ("https://cloud.langfuse.com?api_key=sk-query-secret", "sk-query-secret"),
        ("https://cloud.langfuse.com?", "cloud.langfuse.com"),
        ("https://cloud.langfuse.com#frag-secret", "frag-secret"),
        ("https://cloud.langfuse.com#", "cloud.langfuse.com"),
        ("ftp://files.example.com", "files.example.com"),
        ("javascript:alert(1)", "javascript"),
        ("https://cloud.langfuse.com:notaport", "notaport"),
        ("https://cloud.langfuse.com:99999", "99999"),
        ("https://cloud.langfuse.com\r\nX-Injected: secret", "X-Injected"),
        ("https://cloud.langfuse.com /extra", "/extra"),
        ("https:///missing-host", "missing-host"),
    ],
)
def test_normalize_langfuse_host_rejects_invalid_urls_without_echoing_input(
    invalid_host: str,
    sensitive_token: str,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        normalize_langfuse_host(invalid_host)

    error_text = str(exc_info.value)
    assert "LANGFUSE_HOST" in error_text
    assert sensitive_token not in error_text
    assert invalid_host not in error_text


def test_initialize_langfuse_invalid_host_fails_open_with_sanitized_log(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Langfuse client must not be built for invalid host")

    monkeypatch.setattr(observability_module, "_build_langfuse_client", _fail_if_called)

    bad_host = "https://user:top-secret-password@evil.example.com?key=sk-leaked"
    cfg = _make_settings(
        langfuse_public_key="pk-lf-valid",
        langfuse_secret_key="sk-lf-valid",
        langfuse_host=bad_host,
    )

    with caplog.at_level(logging.WARNING, logger=observability_module.logger.name):
        assert initialize_langfuse(app_settings=cfg) is None
        assert (
            build_langfuse_runnable_config(
                thread_id="t-1",
                customer_id="c-1",
                app_settings=cfg,
            )
            == {}
        )

    log_output = caplog.text
    assert "invalid LANGFUSE_HOST" in log_output
    assert "top-secret-password" not in log_output
    assert "evil.example.com" not in log_output
    assert "sk-leaked" not in log_output
    assert "sk-lf-valid" not in log_output


# ---------------------------------------------------------------------------
# 3. Client Singleton Lifecycle, SDK Compatibility & FastAPI Lifespan
# ---------------------------------------------------------------------------


def test_langfuse_client_lifecycle_sdk_v4_base_url_and_caching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_clients: list[Any] = []

    class _FakeLangfuseV4:
        def __init__(self, *, public_key: str, secret_key: str, base_url: str) -> None:
            self.public_key = public_key
            self.secret_key = secret_key
            self.base_url = base_url
            self.flush_calls = 0
            self.shutdown_calls = 0
            created_clients.append(self)

        def flush(self) -> None:
            self.flush_calls += 1

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FakeLangfuseV4,
        callback_handler_cls=_RecordingCallbackHandler,
    )

    cfg1 = _make_settings(
        langfuse_public_key="  pk-lf-1  ",
        langfuse_secret_key="  sk-lf-1  ",
        langfuse_host="https://us.cloud.langfuse.com",
    )
    client1 = initialize_langfuse(app_settings=cfg1)
    assert isinstance(client1, _FakeLangfuseV4)
    assert client1.public_key == "pk-lf-1"
    assert client1.secret_key == "sk-lf-1"
    assert client1.base_url == "https://us.cloud.langfuse.com"

    # Repeated calls with identical settings reuse the cached singleton.
    assert initialize_langfuse(app_settings=cfg1) is client1
    assert get_langfuse_client(app_settings=cfg1) is client1
    assert len(created_clients) == 1

    flush_langfuse()
    assert client1.flush_calls == 1

    # Changing settings cleanly shuts down the old client and creates a new one.
    cfg2 = _make_settings(
        langfuse_public_key="pk-lf-2",
        langfuse_secret_key="sk-lf-2",
        langfuse_host="http://localhost:3000",
    )
    client2 = initialize_langfuse(app_settings=cfg2)
    assert isinstance(client2, _FakeLangfuseV4)
    assert client2 is not client1
    assert client1.shutdown_calls == 1
    assert client2.base_url == "http://localhost:3000"
    assert len(created_clients) == 2

    # Shutdown closes active client and clears singleton.
    shutdown_langfuse()
    assert client2.shutdown_calls == 1
    # Calling shutdown again is a no-op.
    shutdown_langfuse()
    assert client2.shutdown_calls == 1


def test_langfuse_client_sdk_v3_host_param_and_flush_fallback_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeLangfuseV3:
        def __init__(self, *, public_key: str, secret_key: str, host: str) -> None:
            self.public_key = public_key
            self.secret_key = secret_key
            self.host = host
            self.flush_calls = 0

        def flush(self) -> None:
            self.flush_calls += 1

    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FakeLangfuseV3,
        callback_handler_cls=_RecordingCallbackHandler,
    )

    cfg = _make_settings(
        langfuse_public_key="pk-lf-v3",
        langfuse_secret_key="sk-lf-v3",
        langfuse_host=None,
    )
    client = initialize_langfuse(app_settings=cfg)
    assert isinstance(client, _FakeLangfuseV3)
    assert client.host == DEFAULT_LANGFUSE_HOST

    # Without a shutdown() method, shutdown_langfuse() falls back to flush().
    shutdown_langfuse()
    assert client.flush_calls == 1


def test_create_callback_handler_supports_public_key_and_zero_arg_signatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeLangfuse:
        def __init__(self, *, public_key: str, secret_key: str, base_url: str) -> None:
            _ = (public_key, secret_key, base_url)

        def shutdown(self) -> None:
            pass

    class _HandlerWithPublicKey(BaseCallbackHandler):
        def __init__(self, *, public_key: str) -> None:
            super().__init__()
            self.public_key = public_key

    class _ZeroArgHandler(BaseCallbackHandler):
        def __init__(self) -> None:
            super().__init__()

    cfg = _make_settings(
        app_env="production",
        langfuse_public_key="pk-lf-cb",
        langfuse_secret_key="sk-lf-cb",
    )

    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FakeLangfuse,
        callback_handler_cls=_HandlerWithPublicKey,
    )
    handler_with_key = create_langfuse_callback_handler(app_settings=cfg)
    assert isinstance(handler_with_key, _HandlerWithPublicKey)
    assert handler_with_key.public_key == "pk-lf-cb"

    runnable_cfg = build_langfuse_runnable_config(
        thread_id="  thread-42  ",
        customer_id="  cust-42  ",
        app_settings=cfg,
    )
    assert len(runnable_cfg["callbacks"]) == 1
    assert isinstance(runnable_cfg["callbacks"][0], _HandlerWithPublicKey)
    assert runnable_cfg["metadata"] == {
        "langfuse_session_id": "thread-42",
        "langfuse_user_id": "cust-42",
        "langfuse_tags": [LANGFUSE_APP_TAG, "production"],
    }

    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FakeLangfuse,
        callback_handler_cls=_ZeroArgHandler,
    )
    zero_arg_handler = create_langfuse_callback_handler(app_settings=cfg)
    assert isinstance(zero_arg_handler, _ZeroArgHandler)


def test_build_langfuse_runnable_config_deduplicates_and_strips_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeLangfuse:
        def __init__(self, *, public_key: str, secret_key: str, base_url: str) -> None:
            _ = (public_key, secret_key, base_url)

        def shutdown(self) -> None:
            pass

    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FakeLangfuse,
        callback_handler_cls=_RecordingCallbackHandler,
    )

    same_tag_cfg = _make_settings(
        app_env=LANGFUSE_APP_TAG,
        langfuse_public_key="pk-lf-tag",
        langfuse_secret_key="sk-lf-tag",
    )
    result_same = build_langfuse_runnable_config(
        thread_id="t-1",
        customer_id="c-1",
        app_settings=same_tag_cfg,
    )
    assert result_same["metadata"]["langfuse_tags"] == [LANGFUSE_APP_TAG]

    blank_env_cfg = _make_settings(
        app_env="   ",
        langfuse_public_key="pk-lf-tag",
        langfuse_secret_key="sk-lf-tag",
    )
    result_blank = build_langfuse_runnable_config(
        thread_id="t-1",
        customer_id="c-1",
        app_settings=blank_env_cfg,
    )
    assert result_blank["metadata"]["langfuse_tags"] == [LANGFUSE_APP_TAG]


def test_initialize_langfuse_is_thread_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    init_count = 0

    class _FakeLangfuse:
        def __init__(self, *, public_key: str, secret_key: str, base_url: str) -> None:
            nonlocal init_count
            _ = (public_key, secret_key, base_url)
            init_count += 1

        def shutdown(self) -> None:
            pass

    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FakeLangfuse,
        callback_handler_cls=_RecordingCallbackHandler,
    )
    cfg = _make_settings(
        langfuse_public_key="pk-lf-thread",
        langfuse_secret_key="sk-lf-thread",
    )
    workers = 6
    barrier = Barrier(workers)

    def _worker() -> Any:
        barrier.wait()
        return initialize_langfuse(app_settings=cfg)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(lambda _: _worker(), range(workers)))

    assert init_count == 1
    assert all(client is results[0] for client in results)


def test_langfuse_runtime_errors_fail_open_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_url = "https://user:sk-lf-leaked-secret@internal.langfuse.local"
    cfg = _make_settings(
        langfuse_public_key="pk-lf-err",
        langfuse_secret_key="sk-lf-err",
    )

    # 1) Initialization failure
    class _FailingInitLangfuse:
        def __init__(self, *, public_key: str, secret_key: str, base_url: str) -> None:
            _ = (public_key, secret_key, base_url)
            raise ConnectionError(f"auth failed for {secret_url}")

    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FailingInitLangfuse,
        callback_handler_cls=_RecordingCallbackHandler,
    )
    with caplog.at_level(logging.WARNING, logger=observability_module.logger.name):
        assert initialize_langfuse(app_settings=cfg) is None
        assert create_langfuse_callback_handler(app_settings=cfg) is None
    assert "ConnectionError" in caplog.text
    assert "sk-lf-leaked-secret" not in caplog.text
    assert "internal.langfuse.local" not in caplog.text
    caplog.clear()

    # 2) Callback handler creation failure + flush failure + shutdown failure
    class _FailingOpsLangfuse:
        def __init__(self, *, public_key: str, secret_key: str, base_url: str) -> None:
            _ = (public_key, secret_key, base_url)

        def flush(self) -> None:
            raise TimeoutError(f"flush failed against {secret_url}")

        def shutdown(self) -> None:
            raise OSError(f"shutdown failed against {secret_url}")

    class _FailingCallbackHandler(BaseCallbackHandler):
        def __init__(self, *, public_key: str) -> None:
            _ = public_key
            raise RuntimeError(f"handler error with {secret_url}")

    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FailingOpsLangfuse,
        callback_handler_cls=_FailingCallbackHandler,
    )
    with caplog.at_level(logging.WARNING, logger=observability_module.logger.name):
        client = initialize_langfuse(app_settings=cfg)
        assert isinstance(client, _FailingOpsLangfuse)
        assert create_langfuse_callback_handler(app_settings=cfg) is None
        assert (
            build_langfuse_runnable_config(
                thread_id="t-err",
                customer_id="c-err",
                app_settings=cfg,
            )
            == {}
        )
        flush_langfuse()
        shutdown_langfuse()

    assert "RuntimeError" in caplog.text
    assert "TimeoutError" in caplog.text
    assert "OSError" in caplog.text
    assert "sk-lf-leaked-secret" not in caplog.text
    assert "internal.langfuse.local" not in caplog.text


def test_fastapi_lifespan_wires_langfuse_startup_and_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    monkeypatch.setattr("app.main.initialize_checkpointer", lambda: events.append("init_cp"))
    monkeypatch.setattr("app.main.initialize_langfuse", lambda: events.append("init_lf"))
    monkeypatch.setattr("app.main.shutdown_langfuse", lambda: events.append("shutdown_lf"))
    monkeypatch.setattr("app.main.close_checkpointer", lambda: events.append("close_cp"))
    monkeypatch.setattr("app.main.dispose_engine", lambda: events.append("dispose_engine"))

    class _FakeHealthService:
        def check_health(self) -> HealthResponse:
            return HealthResponse(status="ok", db="connected")

    app = create_app()
    app.dependency_overrides[get_health_service] = lambda: _FakeHealthService()

    with TestClient(app) as client:
        assert events == ["init_cp", "init_lf"]
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    assert events == ["init_cp", "init_lf", "shutdown_lf", "close_cp", "dispose_engine"]


def test_fastapi_lifespan_still_closes_checkpointer_and_engine_if_langfuse_shutdown_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    def _boom_shutdown() -> None:
        events.append("shutdown_lf")
        raise RuntimeError("unexpected langfuse shutdown crash")

    monkeypatch.setattr("app.main.initialize_checkpointer", lambda: events.append("init_cp"))
    monkeypatch.setattr("app.main.initialize_langfuse", lambda: events.append("init_lf"))
    monkeypatch.setattr("app.main.shutdown_langfuse", _boom_shutdown)
    monkeypatch.setattr("app.main.close_checkpointer", lambda: events.append("close_cp"))
    monkeypatch.setattr("app.main.dispose_engine", lambda: events.append("dispose_engine"))

    app = create_app()
    with pytest.raises(RuntimeError, match="unexpected langfuse shutdown crash"):
        with TestClient(app):
            pass

    assert events == ["init_cp", "init_lf", "shutdown_lf", "close_cp", "dispose_engine"]


def test_ai_package_reexports_observability_helpers() -> None:
    expected_exports = {
        "DEFAULT_LANGFUSE_HOST",
        "build_langfuse_runnable_config",
        "create_langfuse_callback_handler",
        "flush_langfuse",
        "get_langfuse_client",
        "initialize_langfuse",
        "is_langfuse_configured",
        "normalize_langfuse_host",
        "shutdown_langfuse",
    }
    assert expected_exports.issubset(set(ai_package.__all__))
    for name in expected_exports:
        assert getattr(ai_package, name) is getattr(observability_module, name)


# ---------------------------------------------------------------------------
# 4. End-to-End Trace Callback & Metadata Propagation
# ---------------------------------------------------------------------------


def _build_configured_langfuse_recorder(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Settings, list[_RecordingCallbackHandler]]:
    handlers: list[_RecordingCallbackHandler] = []

    class _FakeLangfuse:
        def __init__(self, *, public_key: str, secret_key: str, base_url: str) -> None:
            _ = (public_key, secret_key, base_url)

        def shutdown(self) -> None:
            pass

    class _CapturingHandler(_RecordingCallbackHandler):
        def __init__(self, *, public_key: str) -> None:
            super().__init__(public_key=public_key)
            handlers.append(self)

    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FakeLangfuse,
        callback_handler_cls=_CapturingHandler,
    )
    cfg = _make_settings(
        app_env="staging",
        langfuse_public_key="pk-lf-e2e",
        langfuse_secret_key="sk-lf-e2e",
        langfuse_host="https://cloud.langfuse.com",
    )
    return cfg, handlers


def _assert_handler_metadata(
    events: list[dict[str, Any]],
    *,
    thread_id: str,
    customer_id: str,
    expected_env: str,
) -> None:
    assert events, "Expected at least one recorded callback event"
    for event in events:
        metadata = event["metadata"]
        assert metadata.get("langfuse_session_id") == thread_id
        assert metadata.get("langfuse_user_id") == customer_id
        assert metadata.get("langfuse_tags") == [LANGFUSE_APP_TAG, expected_env]


@pytest.mark.parametrize("mode", ["sync", "stream"])
def test_e2e_policy_faq_propagates_callbacks_and_metadata_to_classifier_and_rag(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    cfg, handlers = _build_configured_langfuse_recorder(monkeypatch)
    rag_chunk = RetrievedChunk(
        chunk_id=1,
        content_hash="hash-return-policy-1",
        content="Unopened items can be returned within 30 days of delivery.",
        chunk_metadata={"source": "return_policy.md", "page": 1},
        distance=0.08,
        similarity=0.92,
    )
    rag_model = _StreamingFakeChatModel(
        model_label="rag-e2e",
        stream_handler=lambda _msgs: _chunks_from_strings(
            ["You can return ", "unopened items within 30 days."]
        ),
    )
    rag_service = RAGService(
        repository=_FakeKnowledgeRepository([rag_chunk]),  # type: ignore[arg-type]
        embeddings_model=_FakeEmbeddings(),
        chat_model=rag_model,
        app_settings=cfg,
    )
    router_model = _StreamingFakeChatModel(
        model_label="router-e2e",
        stream_handler=lambda _msgs: _chunks_from_strings(["unused"]),
        structured_handler=lambda _msgs: IntentClassification(intent=IntentType.POLICY_FAQ),
    )
    saver = InMemorySaver()
    graph = build_chat_graph(
        rag_service=rag_service,
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(_make_order()),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        chat_model=router_model,
        fallback_chat_model=None,
    )
    chat_service = ChatService(
        graph=graph,
        checkpointer=saver,
        trace_config_factory=lambda *, thread_id, customer_id: build_langfuse_runnable_config(
            thread_id=thread_id,
            customer_id=customer_id,
            app_settings=cfg,
        ),
    )

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: chat_service
    monkeypatch.setattr("app.main.initialize_checkpointer", lambda: None)
    monkeypatch.setattr("app.main.close_checkpointer", lambda: None)
    monkeypatch.setattr("app.main.dispose_engine", lambda: None)

    thread_id = f"thread-faq-{mode}"
    customer_id = f"cust-faq-{mode}"
    payload = {
        "thread_id": thread_id,
        "customer_id": customer_id,
        "message": "What is your return policy?",
    }

    with TestClient(app) as client:
        if mode == "sync":
            resp = client.post("/api/v1/chat", json=payload)
            assert resp.status_code == 200
            body = resp.json()
            assert body["intent"] == "policy_faq"
            assert "30 days" in body["answer"]
            assert "return_policy.md (page 1)" in body["sources"]
        else:
            resp = client.post("/api/v1/chat/stream", json=payload)
            assert resp.status_code == 200
            frames = _parse_sse_frames(resp.text)
            event_names = [name for name, _ in frames]
            assert "token" in event_names
            assert "meta" in event_names
            assert event_names[-1] == "done"
            meta_payload = next(data for name, data in frames if name == "meta")
            assert meta_payload["intent"] == "policy_faq"

    assert len(handlers) == 1
    handler = handlers[0]
    chain_names = {entry["name"] for entry in handler.chain_starts}
    assert "classify_intent" in chain_names
    assert "rag_answer" in chain_names

    # Verify RAGService's LLM call received the callback + Langfuse metadata.
    rag_llm_events = [
        event
        for event in handler.llm_starts
        if event["metadata"].get("langgraph_node") == "rag_answer"
    ]
    assert len(rag_llm_events) >= 1
    _assert_handler_metadata(
        handler.chain_starts,
        thread_id=thread_id,
        customer_id=customer_id,
        expected_env="staging",
    )
    _assert_handler_metadata(
        rag_llm_events,
        thread_id=thread_id,
        customer_id=customer_id,
        expected_env="staging",
    )


@pytest.mark.parametrize("mode", ["sync", "stream"])
def test_e2e_order_support_propagates_callbacks_and_metadata_to_agent_and_tools(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    cfg, handlers = _build_configured_langfuse_recorder(monkeypatch)
    call_counter = {"agent": 0}

    def _agent_stream(messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        _ = messages
        call_counter["agent"] += 1
        if call_counter["agent"] == 1:
            yield AIMessageChunk(
                content="",
                tool_calls=[
                    {
                        "id": "call_order_1",
                        "name": "get_order_status",
                        "args": {"order_number": "SR-2026-1001"},
                    }
                ],
            )
            return
        yield from _chunks_from_strings(["Order SR-2026-1001 ", "was delivered."])

    agent_model = _StreamingFakeChatModel(
        model_label="support-agent-e2e",
        stream_handler=_agent_stream,
        structured_handler=lambda _msgs: IntentClassification(intent=IntentType.ORDER_SUPPORT),
    )
    rag_service = RAGService(
        repository=_FakeKnowledgeRepository([]),  # type: ignore[arg-type]
        embeddings_model=_FakeEmbeddings(),
        chat_model=agent_model,
        app_settings=cfg,
    )
    saver = InMemorySaver()
    graph = build_chat_graph(
        rag_service=rag_service,
        product_service=_FakeProductService(),
        order_service=_FakeOrderService(_make_order(customer_id=f"cust-ord-{mode}")),
        ticket_service=_FakeTicketService(),
        checkpointer=saver,
        chat_model=agent_model,
        fallback_chat_model=None,
    )
    chat_service = ChatService(
        graph=graph,
        checkpointer=saver,
        trace_config_factory=lambda *, thread_id, customer_id: build_langfuse_runnable_config(
            thread_id=thread_id,
            customer_id=customer_id,
            app_settings=cfg,
        ),
    )

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: chat_service
    monkeypatch.setattr("app.main.initialize_checkpointer", lambda: None)
    monkeypatch.setattr("app.main.close_checkpointer", lambda: None)
    monkeypatch.setattr("app.main.dispose_engine", lambda: None)

    thread_id = f"thread-ord-{mode}"
    customer_id = f"cust-ord-{mode}"
    payload = {
        "thread_id": thread_id,
        "customer_id": customer_id,
        "message": "Where is my order SR-2026-1001?",
    }

    with TestClient(app) as client:
        if mode == "sync":
            resp = client.post("/api/v1/chat", json=payload)
            assert resp.status_code == 200
            body = resp.json()
            assert body["intent"] == "order_support"
            assert "SR-2026-1001" in body["answer"]
        else:
            resp = client.post("/api/v1/chat/stream", json=payload)
            assert resp.status_code == 200
            frames = _parse_sse_frames(resp.text)
            event_names = [name for name, _ in frames]
            assert "token" in event_names
            assert "meta" in event_names
            assert event_names[-1] == "done"

    assert len(handlers) == 1
    handler = handlers[0]
    chain_names = {entry["name"] for entry in handler.chain_starts}
    assert "classify_intent" in chain_names
    assert "support_agent" in chain_names
    assert "tools" in chain_names

    tool_names = [entry["name"] for entry in handler.tool_starts]
    assert "get_order_status" in tool_names

    _assert_handler_metadata(
        handler.chain_starts,
        thread_id=thread_id,
        customer_id=customer_id,
        expected_env="staging",
    )
    _assert_handler_metadata(
        handler.llm_starts,
        thread_id=thread_id,
        customer_id=customer_id,
        expected_env="staging",
    )
    _assert_handler_metadata(
        handler.tool_starts,
        thread_id=thread_id,
        customer_id=customer_id,
        expected_env="staging",
    )


def test_chat_endpoints_without_langfuse_keys_omit_callbacks_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unconfigured = _make_settings(langfuse_public_key=None, langfuse_secret_key=None)
    monkeypatch.setattr(observability_module, "settings", unconfigured)

    observed_configs: list[RunnableConfig | None] = []

    class _RecordingGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            _ = (input, kwargs)
            observed_configs.append(config)
            return {
                "intent": IntentType.POLICY_FAQ.value,
                "final_response": "Policy answer.",
                "ticket_code": None,
                "sources": [],
            }

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            _ = (input, kwargs)
            observed_configs.append(config)
            yield (
                "updates",
                {
                    "format_response": {
                        "intent": IntentType.POLICY_FAQ.value,
                        "final_response": "Policy answer.",
                        "ticket_code": None,
                        "sources": [],
                    }
                },
            )

    service = get_chat_service()
    assert service._trace_config_factory is build_langfuse_runnable_config
    # Swap only the graph/checkpointer so we exercise the real get_chat_service() wiring.
    service._graph = _RecordingGraph()
    service._graph_factory = None
    service._checkpointer = InMemorySaver()
    service._checkpointer_factory = None

    app = create_app()
    app.dependency_overrides[get_chat_service] = lambda: service
    monkeypatch.setattr("app.main.initialize_checkpointer", lambda: None)
    monkeypatch.setattr("app.main.close_checkpointer", lambda: None)
    monkeypatch.setattr("app.main.dispose_engine", lambda: None)

    with TestClient(app) as client:
        sync_resp = client.post(
            "/api/v1/chat",
            json={"thread_id": "t-noop-1", "customer_id": "c-noop-1", "message": "Hello"},
        )
        assert sync_resp.status_code == 200

        stream_resp = client.post(
            "/api/v1/chat/stream",
            json={"thread_id": "t-noop-2", "customer_id": "c-noop-2", "message": "Hello"},
        )
        assert stream_resp.status_code == 200

    assert len(observed_configs) == 2
    for cfg in observed_configs:
        assert cfg is not None
        assert "callbacks" not in cfg
        assert "metadata" not in cfg


def test_chat_service_trace_config_factory_exception_fails_open_without_secret_leak(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_value = "sk-lf-secret-chat-42"

    def _exploding_factory(*, thread_id: str, customer_id: str) -> Mapping[str, Any]:
        _ = (thread_id, customer_id)
        raise RuntimeError(f"langfuse boom with {secret_value}")

    class _StubGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            _ = (input, config, kwargs)
            return {
                "intent": IntentType.POLICY_FAQ.value,
                "final_response": "Fallback still works.",
                "ticket_code": None,
                "sources": [],
            }

        def stream(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Iterator[tuple[str, Any]]:
            _ = (input, config, kwargs)
            yield (
                "updates",
                {
                    "format_response": {
                        "intent": IntentType.POLICY_FAQ.value,
                        "final_response": "Fallback still works.",
                        "ticket_code": None,
                        "sources": [],
                    }
                },
            )

    service = ChatService(
        graph=_StubGraph(),
        trace_config_factory=_exploding_factory,
    )
    request = ChatRequest(
        thread_id="t-fail-open",
        customer_id="c-fail-open",
        message="Do you ship internationally?",
    )

    with caplog.at_level(logging.WARNING, logger=chat_service_module.logger.name):
        sync_response = service.chat(request)
        stream_events = list(service.stream_chat(request))

    assert sync_response.answer == "Fallback still works."
    assert any(event.event.value == "done" for event in stream_events)
    assert "RuntimeError" in caplog.text
    assert secret_value not in caplog.text


@pytest.mark.parametrize(
    ("raw_trace_config", "expect_callbacks", "expect_metadata"),
    [
        (None, False, False),
        ("not-a-mapping", False, False),
        ({"callbacks": "not-a-list", "metadata": "not-a-dict"}, False, False),
        ({"callbacks": [None], "metadata": {}}, False, False),
        ({"callbacks": [None, "valid-cb"], "metadata": {"k": "v"}}, True, True),
    ],
)
def test_chat_service_handles_malformed_trace_config_gracefully(
    raw_trace_config: Any,
    expect_callbacks: bool,
    expect_metadata: bool,
) -> None:
    captured: list[RunnableConfig | None] = []

    class _StubGraph:
        def invoke(
            self,
            input: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            _ = (input, kwargs)
            captured.append(config)
            return {
                "intent": IntentType.POLICY_FAQ.value,
                "final_response": "OK",
                "ticket_code": None,
                "sources": [],
            }

    service = ChatService(
        graph=_StubGraph(),
        trace_config_factory=lambda *, thread_id, customer_id: raw_trace_config,
    )
    response = service.chat(
        ChatRequest(thread_id="t-malformed", customer_id="c-malformed", message="Hi")
    )
    assert response.answer == "OK"
    assert len(captured) == 1
    cfg = captured[0]
    assert cfg is not None
    assert ("callbacks" in cfg) is expect_callbacks
    assert ("metadata" in cfg) is expect_metadata
    if expect_callbacks:
        assert cfg["callbacks"] == ["valid-cb"]
    if expect_metadata:
        assert cfg["metadata"] == {"k": "v"}


def test_get_chat_service_wires_build_langfuse_runnable_config() -> None:
    service = get_chat_service()
    assert service._trace_config_factory is build_langfuse_runnable_config


# ---------------------------------------------------------------------------
# 5. Layer Boundary Assertions (AST) & Dependency Check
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


def test_pyproject_declares_langfuse_dependency() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = pyproject["project"]["dependencies"]
    assert "langfuse>=3.0" in dependencies


def test_observability_module_preserves_strict_layer_boundaries() -> None:
    imported = _collect_resolved_imports(
        REPO_ROOT / "app" / "ai" / "observability.py",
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
        "app.services",
    )
    assert _find_forbidden_imports(imported, forbidden) == []


def test_chat_service_excludes_ai_and_langfuse_imports() -> None:
    imported = _collect_resolved_imports(
        REPO_ROOT / "app" / "services" / "chat.py",
        package_parts=("app", "services"),
    )
    forbidden = (
        "app.ai",
        "langfuse",
        "fastapi",
        "starlette",
        "psycopg",
        "psycopg_pool",
        "sqlalchemy",
        "app.db",
        "app.repositories",
    )
    assert _find_forbidden_imports(imported, forbidden) == []
