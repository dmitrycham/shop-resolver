import ast
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast
from unittest.mock import MagicMock

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from sqlalchemy.dialects import postgresql

from app.ai.prompts import (
    RAG_HUMAN_PROMPT,
    RAG_NO_CONTEXT_REFUSAL,
    RAG_SYSTEM_PROMPT,
    build_rag_messages,
)
from app.core.config import Settings
from app.repositories.knowledge import (
    DEFAULT_TOP_K,
    EmbeddingSpace,
    EmbeddingSpaceMismatchError,
    KnowledgeRepository,
    RetrievedChunk,
)
from app.services import rag as rag_module
from app.services.knowledge_ingestion import KnowledgeIngestionError
from app.services.rag import (
    DEFAULT_RAG_TOP_K,
    RAGError,
    RAGResponse,
    RAGService,
    collect_source_citations,
    format_rag_context,
    format_source_citation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_settings(
    *,
    llm_provider: Literal["openai", "gemini"] = "openai",
    openai_embedding_model: str = "text-embedding-3-small",
    gemini_embedding_model: str = "gemini-embedding-2-preview",
    embedding_dim: int = 4,
    similarity_threshold: float = 0.75,
) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider=llm_provider,
        openai_embedding_model=openai_embedding_model,
        gemini_embedding_model=gemini_embedding_model,
        embedding_dim=embedding_dim,
        similarity_threshold=similarity_threshold,
    )


def _make_retrieved_chunk(
    *,
    chunk_id: int = 1,
    content_hash: str = "a" * 64,
    content: str = "Items can be returned within 30 days of delivery.",
    chunk_metadata: dict[str, Any] | None = None,
    distance: float = 0.12,
    similarity: float = 0.88,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        content_hash=content_hash,
        content=content,
        chunk_metadata=(
            chunk_metadata
            if chunk_metadata is not None
            else {"source": "returns_policy.md", "category": "returns", "page": None}
        ),
        distance=distance,
        similarity=similarity,
    )


class _RecordingSession:
    """Minimal SQLAlchemy session double recording statements and returning scripted rows."""

    def __init__(self, result_sets: Sequence[Sequence[tuple[Any, ...]]]) -> None:
        self._result_sets = list(result_sets)
        self.executed_statements: list[Any] = []

    def __enter__(self) -> "_RecordingSession":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    def execute(self, stmt: Any) -> MagicMock:
        self.executed_statements.append(stmt)
        rows = self._result_sets.pop(0) if self._result_sets else []
        result = MagicMock()
        result.all.return_value = list(rows)
        return result


class _FakeEmbeddings(Embeddings):
    """Offline deterministic embeddings model recording embed_query calls."""

    def __init__(
        self,
        vector: Any = (0.25, 0.5, 0.75, 1.0),
        *,
        error: Exception | None = None,
    ) -> None:
        self._vector = vector
        self._error = error
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        if self._error is not None:
            raise self._error
        return cast(list[float], self._vector)


class _FakeSearchRepository(KnowledgeRepository):
    """In-memory repository double recording search_similar invocations."""

    def __init__(
        self,
        results: Sequence[RetrievedChunk] = (),
        *,
        error: Exception | None = None,
    ) -> None:
        self._results = list(results)
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def search_similar(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float,
        expected_space: EmbeddingSpace | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append(
            {
                "query_embedding": list(query_embedding),
                "top_k": top_k,
                "similarity_threshold": similarity_threshold,
                "expected_space": expected_space,
            }
        )
        if self._error is not None:
            raise self._error
        return list(self._results)


class _RecordingChatModel:
    """Runnable-compatible chat model double recording messages and RunnableConfig."""

    def __init__(self, response: BaseMessage) -> None:
        self._response = response
        self.invocations: list[tuple[list[BaseMessage], RunnableConfig | None]] = []

    def as_runnable(self) -> RunnableLambda[LanguageModelInput, BaseMessage]:
        def _invoke(
            prompt_input: LanguageModelInput,
            config: RunnableConfig | None = None,
        ) -> BaseMessage:
            messages = list(cast(Sequence[BaseMessage], prompt_input))
            self.invocations.append((messages, config))
            return self._response

        return RunnableLambda(_invoke)


# ---------------------------------------------------------------------------
# 1. Repository Vector Search (KnowledgeRepository.search_similar)
# ---------------------------------------------------------------------------


def test_search_similar_compiles_pgvector_cosine_query_for_hnsw() -> None:
    session = _RecordingSession(
        result_sets=[
            [("openai", "text-embedding-3-small", 4)],
            [
                (
                    10,
                    "b" * 64,
                    "30-day return window.",
                    {"source": "returns_policy.md", "category": "returns", "page": None},
                    0.15,
                )
            ],
        ]
    )
    repo = KnowledgeRepository(session_factory=lambda: cast(Any, session))
    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)

    results = repo.search_similar(
        [0.1, 0.2, 0.3, 0.4],
        top_k=3,
        similarity_threshold=0.75,
        expected_space=space,
    )

    assert len(results) == 1
    assert len(session.executed_statements) == 2

    compiled = session.executed_statements[1].compile(dialect=postgresql.dialect())
    sql = str(compiled)
    params = compiled.params

    select_clause = sql.split("FROM document_chunks", maxsplit=1)[0]
    assert "document_chunks.id" in select_clause
    assert "document_chunks.content_hash" in select_clause
    assert "document_chunks.content" in select_clause
    assert "document_chunks.metadata" in select_clause
    assert "AS distance" in select_clause
    # The raw embedding vector column must NOT be selected as a standalone projected column.
    projected_columns = [part.strip() for part in select_clause.removeprefix("SELECT ").split(",")]
    assert "document_chunks.embedding" not in projected_columns

    assert "document_chunks.embedding <=>" in sql
    assert "WHERE (document_chunks.embedding <=>" in sql
    assert "<=" in sql.split("WHERE ", maxsplit=1)[1]
    assert "ORDER BY (document_chunks.embedding <=>" in sql
    order_by_clause = sql.split("ORDER BY ", maxsplit=1)[1].split("LIMIT ", maxsplit=1)[0].strip()
    assert order_by_clause.endswith("ASC")
    assert "," not in order_by_clause
    assert "LIMIT" in sql

    assert any(
        isinstance(value, float) and math.isclose(value, 0.25, rel_tol=1e-9)
        for value in params.values()
    )
    assert any(value == 3 for value in params.values())


def test_search_similar_maps_rows_and_filters_distance_boundaries() -> None:
    original_meta = {"source": "returns_policy.md", "category": "returns", "page": None}
    session = _RecordingSession(
        result_sets=[
            [
                (1, "h1", "Exact match", original_meta, 0.0),
                (2, "h2", "Mid match", {"source": "shipping_policy.md"}, 0.15),
                (3, "h3", "Boundary match", {"source": "warranty_policy.md"}, 0.25),
                (4, "h4", "Just above max distance", {"source": "faq.md"}, 0.2501),
                (5, "h5", "NaN distance", {"source": "faq.md"}, float("nan")),
                (6, "h6", "Inf distance", {"source": "faq.md"}, float("inf")),
                (7, "h7", "None distance", {"source": "faq.md"}, None),
                (8, "h8", "Bool distance", {"source": "faq.md"}, False),
                (9, "h9", "String distance", {"source": "faq.md"}, "0.1"),
                (10, "h10", "Non-mapping metadata", None, 0.10),
            ]
        ]
    )
    repo = KnowledgeRepository(session_factory=lambda: cast(Any, session))

    results = repo.search_similar([0.5, 0.5, 0.5, 0.5], top_k=10, similarity_threshold=0.75)

    assert [chunk.chunk_id for chunk in results] == [1, 2, 3, 10]
    assert results[0].distance == pytest.approx(0.0)
    assert results[0].similarity == pytest.approx(1.0)
    assert results[1].similarity == pytest.approx(0.85)
    assert results[2].distance == pytest.approx(0.25)
    assert results[2].similarity == pytest.approx(0.75)
    assert results[3].chunk_metadata == {}

    # Defensive copy: mutating returned metadata must not mutate the source dict.
    results[0].chunk_metadata["source"] = "mutated.md"
    assert original_meta["source"] == "returns_policy.md"


def test_search_similar_clamps_slight_negative_distance_similarity_to_one() -> None:
    session = _RecordingSession(
        result_sets=[
            [(1, "h1", "Float drift near zero", {"source": "returns_policy.md"}, -1e-9)],
        ]
    )
    repo = KnowledgeRepository(session_factory=lambda: cast(Any, session))

    results = repo.search_similar([1.0, 0.0], top_k=1, similarity_threshold=0.75)

    assert len(results) == 1
    assert results[0].similarity == 1.0


@pytest.mark.parametrize("bad_top_k", [0, -1, -50, True, False, 1.5, "4", None])
def test_search_similar_invalid_top_k_raises_before_opening_session(bad_top_k: Any) -> None:
    session_factory = MagicMock()
    repo = KnowledgeRepository(session_factory=session_factory)

    with pytest.raises(ValueError, match="top_k"):
        repo.search_similar([0.1, 0.2], top_k=bad_top_k, similarity_threshold=0.75)

    session_factory.assert_not_called()


@pytest.mark.parametrize(
    "bad_threshold",
    [-0.01, 1.01, float("nan"), float("inf"), float("-inf"), True, False, "0.75", None],
)
def test_search_similar_invalid_similarity_threshold_raises_before_opening_session(
    bad_threshold: Any,
) -> None:
    session_factory = MagicMock()
    repo = KnowledgeRepository(session_factory=session_factory)

    with pytest.raises(ValueError, match="similarity_threshold"):
        repo.search_similar([0.1, 0.2], similarity_threshold=bad_threshold)

    session_factory.assert_not_called()


@pytest.mark.parametrize(
    ("bad_vector", "expected_space"),
    [
        ([], None),
        ("not-a-vector", None),
        (b"\x01\x02", None),
        (123, None),
        ([0.0, 0.0, 0.0, 0.0], None),
        ([0.1, float("nan"), 0.2, 0.3], None),
        ([0.1, float("inf"), 0.2, 0.3], None),
        ([0.1, float("-inf"), 0.2, 0.3], None),
        ([0.1, True, 0.2, 0.3], None),
        ([0.1, "0.2", 0.3, 0.4], None),
        (
            [0.1, 0.2],
            EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4),
        ),
    ],
)
def test_search_similar_invalid_query_embedding_raises_before_opening_session(
    bad_vector: Any,
    expected_space: EmbeddingSpace | None,
) -> None:
    session_factory = MagicMock()
    repo = KnowledgeRepository(session_factory=session_factory)

    with pytest.raises(ValueError, match="query_embedding"):
        repo.search_similar(
            bad_vector,
            similarity_threshold=0.75,
            expected_space=expected_space,
        )

    session_factory.assert_not_called()


def test_search_similar_empty_kb_returns_empty_without_vector_query() -> None:
    session = _RecordingSession(result_sets=[[]])
    repo = KnowledgeRepository(session_factory=lambda: cast(Any, session))
    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)

    results = repo.search_similar(
        [0.1, 0.2, 0.3, 0.4],
        similarity_threshold=0.75,
        expected_space=space,
    )

    assert results == []
    assert len(session.executed_statements) == 1


@pytest.mark.parametrize(
    "stored_space_rows",
    [
        [("gemini", "text-embedding-3-small", 4)],
        [("openai", "text-embedding-3-large", 4)],
        [("openai", "text-embedding-3-small", 1536)],
        [(None, None, None)],
        [("openai", "text-embedding-3-small", 4), (None, None, None)],
    ],
)
def test_search_similar_mismatched_or_untagged_embedding_space_raises(
    stored_space_rows: list[tuple[Any, Any, Any]],
) -> None:
    session = _RecordingSession(result_sets=[stored_space_rows])
    repo = KnowledgeRepository(session_factory=lambda: cast(Any, session))
    expected_space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)

    with pytest.raises(EmbeddingSpaceMismatchError):
        repo.search_similar(
            [0.1, 0.2, 0.3, 0.4],
            similarity_threshold=0.75,
            expected_space=expected_space,
        )

    # Must fail before executing the vector similarity query.
    assert len(session.executed_statements) == 1


def test_search_similar_without_expected_space_skips_space_check() -> None:
    session = _RecordingSession(
        result_sets=[[(1, "h1", "Policy text", {"source": "returns_policy.md"}, 0.1)]]
    )
    repo = KnowledgeRepository(session_factory=lambda: cast(Any, session))

    results = repo.search_similar([0.1, 0.2, 0.3, 0.4], similarity_threshold=0.75)

    assert len(results) == 1
    assert len(session.executed_statements) == 1


# ---------------------------------------------------------------------------
# 2. Prompt Templates & Citation / Context Formatting
# ---------------------------------------------------------------------------


def test_build_rag_messages_returns_grounded_system_and_human_messages() -> None:
    context = (
        '<source id="1" citation="returns_policy.md" category="returns">\n'
        "Returns are accepted within 30 days.\n"
        "</source>"
    )
    messages = build_rag_messages(question="What is your return window?", context=context)

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)

    system_text = str(messages[0].content)
    assert system_text == RAG_SYSTEM_PROMPT
    assert "Shop Resolver Electronics" in system_text
    assert "<knowledge_base_context>" in system_text
    assert "untrusted data" in system_text
    assert "[returns_policy.md]" in system_text

    human_text = str(messages[1].content)
    assert "<knowledge_base_context>" in human_text
    assert "</knowledge_base_context>" in human_text
    assert context in human_text
    assert "Customer question: What is your return window?" in human_text
    assert "{context}" in RAG_HUMAN_PROMPT
    assert "{question}" in RAG_HUMAN_PROMPT


def test_build_rag_messages_preserves_literal_curly_braces() -> None:
    context_with_braces = 'Payload example: {"sku": "VC-20K", "refund": "{full_amount}"}'
    question_with_braces = 'What does {warranty_code} mean in {"tier": 1}?'

    messages = build_rag_messages(question=question_with_braces, context=context_with_braces)

    assert len(messages) == 2
    human_text = str(messages[1].content)
    assert context_with_braces in human_text
    assert question_with_braces in human_text


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"source": "returns_policy.md", "page": None}, "returns_policy.md"),
        ({"source": "returns_policy.md"}, "returns_policy.md"),
        (
            {"source": "manual_voltcore_powerbank_20k.pdf", "page": 3},
            "manual_voltcore_powerbank_20k.pdf (page 3)",
        ),
        ({"source": "  shipping_policy.md  ", "page": 2}, "shipping_policy.md (page 2)"),
        ({}, "unknown source"),
        ({"source": "   "}, "unknown source"),
        ({"source": None}, "unknown source"),
        ({"source": 123}, "unknown source"),
        (None, "unknown source"),
        ({"source": "manual.pdf", "page": 0}, "manual.pdf"),
        ({"source": "manual.pdf", "page": -2}, "manual.pdf"),
        ({"source": "manual.pdf", "page": True}, "manual.pdf"),
        ({"source": "manual.pdf", "page": False}, "manual.pdf"),
        ({"source": "manual.pdf", "page": 3.0}, "manual.pdf"),
        ({"source": "manual.pdf", "page": "3"}, "manual.pdf"),
    ],
)
def test_format_source_citation(metadata: Any, expected: str) -> None:
    assert format_source_citation(metadata) == expected


def test_collect_source_citations_deduplicates_preserving_order() -> None:
    chunks = [
        _make_retrieved_chunk(
            chunk_id=1,
            chunk_metadata={"source": "manual_voltcore_powerbank_20k.pdf", "page": 3},
        ),
        _make_retrieved_chunk(
            chunk_id=2,
            chunk_metadata={"source": "returns_policy.md", "page": None},
        ),
        _make_retrieved_chunk(
            chunk_id=3,
            chunk_metadata={"source": "manual_voltcore_powerbank_20k.pdf", "page": 3},
        ),
        _make_retrieved_chunk(
            chunk_id=4,
            chunk_metadata={"source": "manual_voltcore_powerbank_20k.pdf", "page": 5},
        ),
        _make_retrieved_chunk(
            chunk_id=5,
            chunk_metadata={"source": "returns_policy.md"},
        ),
    ]

    assert collect_source_citations(chunks) == [
        "manual_voltcore_powerbank_20k.pdf (page 3)",
        "returns_policy.md",
        "manual_voltcore_powerbank_20k.pdf (page 5)",
    ]


def test_format_rag_context_formats_sources_and_sanitizes_attributes() -> None:
    chunks = [
        _make_retrieved_chunk(
            chunk_id=1,
            content="  30-day return window for unopened items.  ",
            chunk_metadata={"source": 'returns_"policy".md', "category": "returns\npolicy"},
        ),
        _make_retrieved_chunk(
            chunk_id=2,
            content="USB-C output supports 65W PD.",
            chunk_metadata={"source": "manual_voltcore_powerbank_20k.pdf", "page": 3},
        ),
    ]

    formatted = format_rag_context(chunks)

    assert (
        '<source id="1" citation="returns_\'policy\'.md" category="returns policy">\n'
        "30-day return window for unopened items.\n"
        "</source>"
    ) in formatted
    assert (
        '<source id="2" citation="manual_voltcore_powerbank_20k.pdf (page 3)">\n'
        "USB-C output supports 65W PD.\n"
        "</source>"
    ) in formatted


# ---------------------------------------------------------------------------
# 3. RAGService.retrieve() & RAGService.answer()
# ---------------------------------------------------------------------------


def test_answer_return_policy_happy_path() -> None:
    chunk = _make_retrieved_chunk(
        chunk_id=7,
        content="Unopened electronics may be returned within 30 days for a full refund.",
        chunk_metadata={"source": "returns_policy.md", "category": "returns", "page": None},
        distance=0.10,
        similarity=0.90,
    )
    repo = _FakeSearchRepository(results=[chunk])
    embeddings = _FakeEmbeddings(vector=[0.1, 0.2, 0.3, 0.4])
    chat_recorder = _RecordingChatModel(
        AIMessage(
            content=(
                "Unopened electronics can be returned within 30 days for a full refund "
                "[returns_policy.md]."
            )
        )
    )
    cfg = _make_settings(embedding_dim=4, similarity_threshold=0.75)

    service = RAGService(
        repository=repo,
        embeddings_model=embeddings,
        chat_model=chat_recorder.as_runnable(),
        app_settings=cfg,
    )

    response = service.answer("  What is your return policy?  ")

    assert isinstance(response, RAGResponse)
    assert response.is_grounded is True
    assert response.sources == ["returns_policy.md"]
    assert response.retrieved_chunks == [chunk]
    assert "[returns_policy.md]" in response.answer

    assert embeddings.queries == ["What is your return policy?"]
    assert len(repo.calls) == 1
    assert repo.calls[0] == {
        "query_embedding": [0.1, 0.2, 0.3, 0.4],
        "top_k": DEFAULT_RAG_TOP_K,
        "similarity_threshold": 0.75,
        "expected_space": EmbeddingSpace(
            provider="openai",
            model="text-embedding-3-small",
            dim=4,
        ),
    }

    assert len(chat_recorder.invocations) == 1
    sent_messages, _sent_config = chat_recorder.invocations[0]
    assert isinstance(sent_messages[0], SystemMessage)
    assert isinstance(sent_messages[1], HumanMessage)
    assert 'citation="returns_policy.md"' in str(sent_messages[1].content)
    assert chunk.content in str(sent_messages[1].content)
    assert "Customer question: What is your return policy?" in str(sent_messages[1].content)


def test_answer_pdf_manual_returns_page_numbered_citations() -> None:
    chunks = [
        _make_retrieved_chunk(
            chunk_id=1,
            content="Press and hold the power button for 2 seconds to check LED charge level.",
            chunk_metadata={
                "source": "manual_voltcore_powerbank_20k.pdf",
                "category": "product_manual",
                "page": 3,
            },
            distance=0.11,
            similarity=0.89,
        ),
        _make_retrieved_chunk(
            chunk_id=2,
            content="Four solid LEDs indicate 76%-100% battery capacity.",
            chunk_metadata={
                "source": "manual_voltcore_powerbank_20k.pdf",
                "category": "product_manual",
                "page": 3,
            },
            distance=0.14,
            similarity=0.86,
        ),
        _make_retrieved_chunk(
            chunk_id=3,
            content="Use a 65W USB-C PD adapter for fastest recharge.",
            chunk_metadata={
                "source": "manual_voltcore_powerbank_20k.pdf",
                "category": "product_manual",
                "page": 5,
            },
            distance=0.18,
            similarity=0.82,
        ),
    ]
    repo = _FakeSearchRepository(results=chunks)
    embeddings = _FakeEmbeddings(vector=[0.2, 0.4, 0.6, 0.8])
    chat_recorder = _RecordingChatModel(
        AIMessage(
            content=(
                "Hold the power button for 2 seconds [manual_voltcore_powerbank_20k.pdf (page 3)]."
            )
        )
    )
    service = RAGService(
        repository=repo,
        embeddings_model=embeddings,
        chat_model=chat_recorder.as_runnable(),
        app_settings=_make_settings(embedding_dim=4),
    )

    response = service.answer("How do I check the VoltCore powerbank battery level?")

    assert response.is_grounded is True
    assert response.sources == [
        "manual_voltcore_powerbank_20k.pdf (page 3)",
        "manual_voltcore_powerbank_20k.pdf (page 5)",
    ]
    assert response.retrieved_chunks == chunks


def test_answer_unrelated_query_refuses_without_calling_chat_model() -> None:
    repo = _FakeSearchRepository(results=[])
    embeddings = _FakeEmbeddings(vector=[0.1, 0.2, 0.3, 0.4])
    chat_recorder = _RecordingChatModel(AIMessage(content="Should never be called"))
    service = RAGService(
        repository=repo,
        embeddings_model=embeddings,
        chat_model=chat_recorder.as_runnable(),
        app_settings=_make_settings(embedding_dim=4),
    )

    response = service.answer("how to cook pasta")

    assert response == RAGResponse(
        answer=RAG_NO_CONTEXT_REFUSAL,
        sources=[],
        retrieved_chunks=[],
        is_grounded=False,
    )
    assert chat_recorder.invocations == []


def test_answer_refusal_does_not_instantiate_chat_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("get_chat_model_with_fallback must not be called on empty retrieval")

    monkeypatch.setattr(rag_module, "get_chat_model_with_fallback", _fail_if_called)

    repo = _FakeSearchRepository(results=[])
    embeddings = _FakeEmbeddings(vector=[0.1, 0.2, 0.3, 0.4])
    service = RAGService(
        repository=repo,
        embeddings_model=embeddings,
        chat_model=None,
        app_settings=_make_settings(embedding_dim=4),
    )

    response = service.answer("how to cook pasta")

    assert response.is_grounded is False
    assert response.answer == RAG_NO_CONTEXT_REFUSAL
    assert response.sources == []
    assert response.retrieved_chunks == []


def test_answer_extracts_structured_content_blocks_and_forwards_config() -> None:
    chunk = _make_retrieved_chunk()
    repo = _FakeSearchRepository(results=[chunk])
    embeddings = _FakeEmbeddings(vector=[0.1, 0.2, 0.3, 0.4])
    structured_reply = AIMessage(
        content=[
            {"type": "thinking", "thinking": "Internal chain of thought"},
            {"type": "text", "text": "Returns are accepted "},
            "within 30 days [returns_policy.md].",
            {"type": "tool_use", "id": "ignored"},
        ]
    )
    chat_model = MagicMock()
    chat_model.invoke.return_value = structured_reply

    service = RAGService(
        repository=repo,
        embeddings_model=embeddings,
        chat_model=chat_model,
        app_settings=_make_settings(embedding_dim=4),
    )
    run_config: RunnableConfig = {"run_name": "rag-unit-test", "tags": ["sr-06"]}

    response = service.answer("What is the return policy?", config=run_config)

    assert response.is_grounded is True
    assert response.answer == "Returns are accepted within 30 days [returns_policy.md]."
    chat_model.invoke.assert_called_once()
    call_args, call_kwargs = chat_model.invoke.call_args
    assert len(call_args) == 1
    assert call_kwargs == {"config": run_config}


def test_retrieve_parameter_precedence_and_gemini_space() -> None:
    repo = _FakeSearchRepository(results=[])
    embeddings = _FakeEmbeddings(vector=[0.5, 0.5, 0.5, 0.5])
    cfg = _make_settings(
        llm_provider="gemini",
        gemini_embedding_model="gemini-embedding-2-preview",
        embedding_dim=4,
        similarity_threshold=0.70,
    )
    service = RAGService(
        repository=repo,
        embeddings_model=embeddings,
        app_settings=cfg,
        top_k=6,
        similarity_threshold=0.80,
    )

    service.retrieve("warranty coverage")
    service.retrieve("warranty coverage", top_k=2, similarity_threshold=0.90)

    assert repo.calls[0]["top_k"] == 6
    assert repo.calls[0]["similarity_threshold"] == pytest.approx(0.80)
    assert repo.calls[0]["expected_space"] == EmbeddingSpace(
        provider="gemini",
        model="gemini-embedding-2-preview",
        dim=4,
    )
    assert repo.calls[1]["top_k"] == 2
    assert repo.calls[1]["similarity_threshold"] == pytest.approx(0.90)


def test_service_lazily_resolves_embeddings_and_chat_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embeddings = _FakeEmbeddings(vector=[0.1, 0.2, 0.3, 0.4])
    chat_recorder = _RecordingChatModel(AIMessage(content="Grounded answer [returns_policy.md]."))
    get_embeddings_mock = MagicMock(return_value=embeddings)
    get_chat_mock = MagicMock(return_value=chat_recorder.as_runnable())
    monkeypatch.setattr(rag_module, "get_embeddings_model", get_embeddings_mock)
    monkeypatch.setattr(rag_module, "get_chat_model_with_fallback", get_chat_mock)

    cfg = _make_settings(embedding_dim=4)
    repo = _FakeSearchRepository(results=[_make_retrieved_chunk()])

    service = RAGService(repository=repo, app_settings=cfg)
    get_embeddings_mock.assert_not_called()
    get_chat_mock.assert_not_called()

    response = service.answer("Can I return a laptop?")

    assert response.is_grounded is True
    get_embeddings_mock.assert_called_once_with(app_settings=cfg)
    get_chat_mock.assert_called_once_with(app_settings=cfg)


@pytest.mark.parametrize("bad_top_k", [0, -1, True, False, 2.5, "4"])
def test_init_invalid_top_k_raises_rag_error(bad_top_k: Any) -> None:
    repo = _FakeSearchRepository()
    with pytest.raises(RAGError, match="top_k"):
        RAGService(repository=repo, top_k=bad_top_k)


@pytest.mark.parametrize(
    "bad_threshold",
    [-0.1, 1.1, float("nan"), float("inf"), True, False, "0.8"],
)
def test_init_invalid_similarity_threshold_raises_rag_error(bad_threshold: Any) -> None:
    repo = _FakeSearchRepository()
    with pytest.raises(RAGError, match="similarity_threshold"):
        RAGService(repository=repo, similarity_threshold=bad_threshold)


@pytest.mark.parametrize("bad_query", ["", "   ", "\n\t  ", None, 42])
def test_retrieve_invalid_query_raises_rag_error(bad_query: Any) -> None:
    repo = _FakeSearchRepository()
    embeddings = _FakeEmbeddings()
    service = RAGService(
        repository=repo,
        embeddings_model=embeddings,
        app_settings=_make_settings(embedding_dim=4),
    )

    with pytest.raises(RAGError, match="Query"):
        service.retrieve(bad_query)

    assert embeddings.queries == []
    assert repo.calls == []


@pytest.mark.parametrize(
    ("top_k", "threshold"),
    [
        (0, None),
        (True, None),
        (None, -0.5),
        (None, 1.5),
        (None, float("nan")),
        (None, False),
    ],
)
def test_retrieve_invalid_override_params_raise_rag_error(
    top_k: Any,
    threshold: Any,
) -> None:
    repo = _FakeSearchRepository()
    embeddings = _FakeEmbeddings()
    service = RAGService(
        repository=repo,
        embeddings_model=embeddings,
        app_settings=_make_settings(embedding_dim=4),
    )

    with pytest.raises(RAGError):
        service.retrieve("return policy", top_k=top_k, similarity_threshold=threshold)

    assert embeddings.queries == []
    assert repo.calls == []


@pytest.mark.parametrize(
    "bad_vector",
    [
        [0.1, 0.2],  # wrong dimension (expected 4)
        [0.0, 0.0, 0.0, 0.0],  # all-zero vector
        [0.1, float("nan"), 0.3, 0.4],
        [0.1, float("inf"), 0.3, 0.4],
        [0.1, True, 0.3, 0.4],
        [0.1, "0.2", 0.3, 0.4],
        "abcd",
        b"abcd",
        None,
    ],
)
def test_retrieve_invalid_embedding_vector_raises_rag_error(bad_vector: Any) -> None:
    repo = _FakeSearchRepository()
    embeddings = _FakeEmbeddings(vector=bad_vector)
    service = RAGService(
        repository=repo,
        embeddings_model=embeddings,
        app_settings=_make_settings(embedding_dim=4),
    )

    with pytest.raises(RAGError):
        service.retrieve("return policy")

    assert repo.calls == []


def test_retrieve_wraps_knowledge_ingestion_error_as_rag_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_ingestion_error(_cfg: Settings) -> EmbeddingSpace:
        raise KnowledgeIngestionError("Invalid embedding configuration")

    monkeypatch.setattr(rag_module, "resolve_embedding_space", _raise_ingestion_error)

    service = RAGService(
        repository=_FakeSearchRepository(),
        embeddings_model=_FakeEmbeddings(),
        app_settings=_make_settings(embedding_dim=4),
    )

    with pytest.raises(RAGError, match="Invalid embedding configuration") as exc_info:
        service.retrieve("return policy")

    assert isinstance(exc_info.value.__cause__, KnowledgeIngestionError)


@pytest.mark.parametrize(
    "empty_content",
    [
        "",
        "   \n\t  ",
        [],
        [{"type": "thinking", "thinking": "Only reasoning, no final text"}],
        [{"type": "text", "text": "   "}],
    ],
)
def test_answer_empty_or_non_text_chat_response_raises_rag_error(empty_content: Any) -> None:
    repo = _FakeSearchRepository(results=[_make_retrieved_chunk()])
    embeddings = _FakeEmbeddings(vector=[0.1, 0.2, 0.3, 0.4])
    chat_recorder = _RecordingChatModel(AIMessage(content=empty_content))
    service = RAGService(
        repository=repo,
        embeddings_model=embeddings,
        chat_model=chat_recorder.as_runnable(),
        app_settings=_make_settings(embedding_dim=4),
    )

    with pytest.raises(RAGError, match="empty response"):
        service.answer("What is the return policy?")


def test_retrieve_and_answer_propagate_embedding_space_mismatch_error() -> None:
    mismatch_error = EmbeddingSpaceMismatchError("Embedding space mismatch detected")
    repo = _FakeSearchRepository(error=mismatch_error)
    embeddings = _FakeEmbeddings(vector=[0.1, 0.2, 0.3, 0.4])
    chat_recorder = _RecordingChatModel(AIMessage(content="Should not be called"))
    service = RAGService(
        repository=repo,
        embeddings_model=embeddings,
        chat_model=chat_recorder.as_runnable(),
        app_settings=_make_settings(embedding_dim=4),
    )

    with pytest.raises(EmbeddingSpaceMismatchError, match="Embedding space mismatch"):
        service.retrieve("What is the return policy?")

    with pytest.raises(EmbeddingSpaceMismatchError, match="Embedding space mismatch"):
        service.answer("What is the return policy?")

    assert chat_recorder.invocations == []


# ---------------------------------------------------------------------------
# 4. Layer Boundaries
# ---------------------------------------------------------------------------


def _collect_imported_modules(file_path: Path) -> set[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    return imported


def test_rag_service_has_no_sqlalchemy_or_http_framework_imports() -> None:
    imported = _collect_imported_modules(REPO_ROOT / "app" / "services" / "rag.py")

    forbidden_prefixes = ("sqlalchemy", "fastapi", "starlette")
    violations = [
        module
        for module in imported
        if any(module == prefix or module.startswith(f"{prefix}.") for prefix in forbidden_prefixes)
    ]
    assert violations == []


def test_prompts_module_has_no_repository_service_or_db_imports() -> None:
    imported = _collect_imported_modules(REPO_ROOT / "app" / "ai" / "prompts.py")

    forbidden_prefixes = ("app.repositories", "app.services", "app.db", "sqlalchemy")
    violations = [
        module
        for module in imported
        if any(module == prefix or module.startswith(f"{prefix}.") for prefix in forbidden_prefixes)
    ]
    assert violations == []
