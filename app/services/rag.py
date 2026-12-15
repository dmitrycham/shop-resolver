import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableConfig

from app.ai.llm import get_chat_model_with_fallback, get_embeddings_model
from app.ai.prompts import RAG_NO_CONTEXT_REFUSAL, build_rag_messages
from app.core.config import Settings, settings
from app.repositories.knowledge import DEFAULT_TOP_K, KnowledgeRepository, RetrievedChunk
from app.services.knowledge_ingestion import KnowledgeIngestionError, resolve_embedding_space

__all__ = [
    "DEFAULT_RAG_TOP_K",
    "RAGError",
    "RAGResponse",
    "RAGService",
    "collect_source_citations",
    "format_rag_context",
    "format_source_citation",
]

DEFAULT_RAG_TOP_K = DEFAULT_TOP_K


class RAGError(RuntimeError):
    """Raised when RAG query validation, embedding validation, or answer extraction fails."""


@dataclass(frozen=True)
class RAGResponse:
    """Grounded answer or safe refusal produced by ``RAGService``."""

    answer: str
    sources: list[str]
    retrieved_chunks: list[RetrievedChunk]
    is_grounded: bool


def _sanitize_xml_attribute(value: str) -> str:
    return value.replace('"', "'").replace("\n", " ").replace("\r", " ").strip()


def format_source_citation(chunk_metadata: Mapping[str, Any]) -> str:
    """Format a human-readable citation label from chunk metadata."""
    if not isinstance(chunk_metadata, Mapping):
        return "unknown source"

    raw_source = chunk_metadata.get("source")
    source = (
        raw_source.strip()
        if isinstance(raw_source, str) and raw_source.strip()
        else "unknown source"
    )

    raw_page = chunk_metadata.get("page")
    if isinstance(raw_page, int) and not isinstance(raw_page, bool) and raw_page > 0:
        return f"{source} (page {raw_page})"
    return source


def collect_source_citations(chunks: Sequence[RetrievedChunk]) -> list[str]:
    """Return deduplicated citation labels preserving chunk relevance order."""
    seen: set[str] = set()
    citations: list[str] = []
    for chunk in chunks:
        citation = format_source_citation(chunk.chunk_metadata)
        if citation not in seen:
            seen.add(citation)
            citations.append(citation)
    return citations


def format_rag_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks into structured source blocks for prompt injection."""
    sections: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        citation = _sanitize_xml_attribute(format_source_citation(chunk.chunk_metadata))
        attrs = f'id="{index}" citation="{citation}"'
        raw_category = (
            chunk.chunk_metadata.get("category")
            if isinstance(chunk.chunk_metadata, Mapping)
            else None
        )
        if isinstance(raw_category, str) and raw_category.strip():
            category = _sanitize_xml_attribute(raw_category)
            attrs += f' category="{category}"'
        sections.append(f"<source {attrs}>\n{chunk.content.strip()}\n</source>")
    return "\n\n".join(sections)


def _validate_top_k(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RAGError("top_k must be a positive integer.")
    return value


def _validate_similarity_threshold(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise RAGError("similarity_threshold must be a finite number between 0.0 and 1.0.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
        raise RAGError("similarity_threshold must be a finite number between 0.0 and 1.0.")
    return numeric


def _validate_query_embedding(vector: object, *, expected_dim: int) -> list[float]:
    if isinstance(vector, str | bytes | bytearray) or not isinstance(vector, Sequence):
        raise RAGError("Embeddings model returned a non-sequence query embedding.")
    if len(vector) != expected_dim:
        raise RAGError(
            f"Embeddings model returned a {len(vector)}-dimensional query embedding; "
            f"expected {expected_dim}."
        )

    coords: list[float] = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise RAGError("Embeddings model returned a non-numeric query embedding coordinate.")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise RAGError("Embeddings model returned a non-finite query embedding coordinate.")
        coords.append(numeric)

    if not any(coord != 0.0 for coord in coords):
        raise RAGError("Embeddings model returned an all-zero query embedding.")
    return coords


def _extract_message_text(message: BaseMessage) -> str:
    content: object = message.content
    if isinstance(content, str):
        text = content.strip()
    elif isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                if block:
                    parts.append(block)
            elif isinstance(block, Mapping):
                if block.get("type") == "text":
                    block_text = block.get("text")
                    if isinstance(block_text, str) and block_text:
                        parts.append(block_text)
        text = "".join(parts).strip()
    else:
        text = ""

    if not text:
        raise RAGError("Chat model returned an empty response.")
    return text


class RAGService:
    """HTTP-agnostic retrieval-augmented generation service for the knowledge base."""

    def __init__(
        self,
        repository: KnowledgeRepository,
        embeddings_model: Embeddings | None = None,
        chat_model: Runnable[LanguageModelInput, BaseMessage] | None = None,
        app_settings: Settings | None = None,
        *,
        top_k: int = DEFAULT_RAG_TOP_K,
        similarity_threshold: float | None = None,
    ) -> None:
        self._repository = repository
        self._embeddings_model = embeddings_model
        self._chat_model = chat_model
        self._settings = app_settings
        self._top_k = _validate_top_k(top_k)
        self._similarity_threshold = (
            _validate_similarity_threshold(similarity_threshold)
            if similarity_threshold is not None
            else None
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Embed ``query`` and return matching chunks that meet ``similarity_threshold``."""
        if not isinstance(query, str) or not query.strip():
            raise RAGError("Query must be a non-empty string.")
        normalized_query = query.strip()

        cfg = self._settings if self._settings is not None else settings
        resolved_top_k = _validate_top_k(top_k) if top_k is not None else self._top_k
        raw_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else (
                self._similarity_threshold
                if self._similarity_threshold is not None
                else cfg.similarity_threshold
            )
        )
        resolved_threshold = _validate_similarity_threshold(raw_threshold)

        try:
            active_space = resolve_embedding_space(cfg)
        except KnowledgeIngestionError as exc:
            raise RAGError(str(exc)) from exc

        embeddings = (
            self._embeddings_model
            if self._embeddings_model is not None
            else get_embeddings_model(app_settings=cfg)
        )
        raw_vector = embeddings.embed_query(normalized_query)
        vector = _validate_query_embedding(raw_vector, expected_dim=active_space.dim)

        return self._repository.search_similar(
            vector,
            top_k=resolved_top_k,
            similarity_threshold=resolved_threshold,
            expected_space=active_space,
        )

    def answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        config: RunnableConfig | None = None,
    ) -> RAGResponse:
        """Retrieve relevant knowledge-base chunks and generate a grounded answer or refusal."""
        chunks = self.retrieve(
            query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )
        if not chunks:
            return RAGResponse(
                answer=RAG_NO_CONTEXT_REFUSAL,
                sources=[],
                retrieved_chunks=[],
                is_grounded=False,
            )

        context = format_rag_context(chunks)
        messages = build_rag_messages(question=query.strip(), context=context)

        cfg = self._settings if self._settings is not None else settings
        model = (
            self._chat_model
            if self._chat_model is not None
            else get_chat_model_with_fallback(app_settings=cfg)
        )
        response_message = (
            model.invoke(messages, config=config) if config is not None else model.invoke(messages)
        )
        answer_text = _extract_message_text(response_message)
        return RAGResponse(
            answer=answer_text,
            sources=collect_source_citations(chunks),
            retrieved_chunks=chunks,
            is_grounded=True,
        )
