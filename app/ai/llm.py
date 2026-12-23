import asyncio
import contextlib
import inspect
import logging
import math
import re
from collections.abc import Callable
from enum import StrEnum
from typing import Any
from urllib.parse import urlparse

import openai
from google.genai import Client as GenAIClient
from google.genai.errors import ClientError
from google.genai.types import EmbedContentConfig, HttpOptions
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langchain_core.utils._gateway import _resolve_gateway_config
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError, get_user_agent
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field, SecretStr

from app.core.config import Settings, _is_allowed_http_host, settings

logger = logging.getLogger(__name__)

__all__ = [
    "LLMConfigurationError",
    "LLMProvider",
    "get_chat_model",
    "get_chat_model_with_fallback",
    "get_embeddings_model",
    "get_fallback_chat_model",
    "with_provider_structured_output",
]

_DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
_DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/"
_LOCAL_HTTP_OPENAI_API_KEY = SecretStr("local-http-no-auth")
_DEFAULT_GEMINI_EMBEDDING_BATCH_SIZE = 100
_GEMINI_EMBEDDING_2_MIN_DIM = 128
_GEMINI_EMBEDDING_2_MAX_DIM = 3072

_OPENAI_CANONICAL_VARIABLE_DIM_NATIVE_DIMS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}

_OPENAI_FIXED_DIM_EMBEDDING_MODELS: dict[str, int] = {
    "text-embedding-ada-002": 1536,
    "text-similarity-ada-001": 1024,
    "text-search-ada-doc-001": 1024,
    "text-search-ada-query-001": 1024,
    "code-search-ada-code-001": 1024,
    "code-search-ada-text-001": 1024,
    "text-similarity-babbage-001": 2048,
    "text-search-babbage-doc-001": 2048,
    "text-search-babbage-query-001": 2048,
    "code-search-babbage-code-001": 2048,
    "code-search-babbage-text-001": 2048,
    "text-similarity-curie-001": 4096,
    "text-search-curie-doc-001": 4096,
    "text-search-curie-query-001": 4096,
    "text-similarity-davinci-001": 12288,
    "text-search-davinci-doc-001": 12288,
    "text-search-davinci-query-001": 12288,
}

_OPENAI_DIMENSIONS_SUPPORTED_RE = re.compile(r"^text-embedding-(?:[3-9]|\d{2,})(?:[-.]|$)")
_OPENAI_GPT5_RE = re.compile(r"^gpt-5(?:[-.]|$)")
_OPENAI_GPT5_CHAT_RE = re.compile(r"^gpt-5(?:\.\d+)?-chat(?:[-.]|$)")
_OPENAI_GPT6_RE = re.compile(r"^gpt-6(?:[-.]|$)")
_OPENAI_REASONING_RE = re.compile(r"^o[134](?:[-.]|$)")

_GEMINI_FIXED_SAMPLING_MODELS = frozenset(
    {
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-4-carbon",
        "gemini-4-hydrogen",
        "gemini-4-neon",
    }
)
_GEMINI_SERVING_MODEL_ALIASES: dict[str, str] = {
    "gemini-3.5-flash": "gemini-3.6-flash",
}
_GEMINI_EMBEDDING_2_RE = re.compile(r"^gemini-embedding-2(?:[-.]|$)")


class LLMProvider(StrEnum):
    """Supported LLM and embeddings providers."""

    OPENAI = "openai"
    GEMINI = "gemini"


class LLMConfigurationError(RuntimeError):
    """Raised when LLM or embeddings configuration is missing or invalid."""


def _coerce_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _extract_gemini_vectors(
    result: Any,
    *,
    expected_count: int,
    expected_dim: int | None = None,
) -> list[list[float]]:
    raw_embeddings = getattr(result, "embeddings", None)
    if not raw_embeddings or len(raw_embeddings) != expected_count:
        actual_count = 0 if not raw_embeddings else len(raw_embeddings)
        raise GoogleGenerativeAIError(
            f"Error embedding content: expected {expected_count} embeddings, got {actual_count}."
        )
    vectors: list[list[float]] = []
    for embedding in raw_embeddings:
        values = getattr(embedding, "values", None)
        if values is None or isinstance(values, str | bytes | bytearray):
            raise GoogleGenerativeAIError(
                "Error embedding content: response contained an embedding without values."
            )
        vector: list[float] = []
        for value in values:
            numeric = _coerce_finite_float(value)
            if numeric is None:
                raise GoogleGenerativeAIError(
                    "Error embedding content: response contained a non-finite or "
                    "non-numeric embedding coordinate."
                )
            vector.append(numeric)
        if expected_dim is not None and len(vector) != expected_dim:
            raise GoogleGenerativeAIError(
                "Error embedding content: "
                f"expected {expected_dim}-dimensional embedding, got {len(vector)}."
            )
        vectors.append(vector)
    return vectors


class _GeminiEmbedding2Adapter(Embeddings):
    """Embeddings adapter adding Gemini Embedding 2 retrieval prompt prefixes without taskType."""

    def __init__(self, embeddings: GoogleGenerativeAIEmbeddings) -> None:
        self._embeddings = embeddings

    @property
    def embeddings(self) -> GoogleGenerativeAIEmbeddings:
        """Return the wrapped GoogleGenerativeAIEmbeddings instance."""
        return self._embeddings

    @staticmethod
    def _format_query(text: str) -> str:
        return f"task: search result | query: {text}"

    @staticmethod
    def _format_document(text: str) -> str:
        return f"title: none | text: {text}"

    def _build_config(self) -> EmbedContentConfig:
        # Gemini Embedding 2 does not support taskType; omit it and rely on text prefixes.
        return EmbedContentConfig(
            output_dimensionality=self._embeddings.output_dimensionality,
        )

    @staticmethod
    def _extract_vectors(
        result: Any,
        *,
        expected_count: int,
        expected_dim: int | None = None,
    ) -> list[list[float]]:
        return _extract_gemini_vectors(
            result,
            expected_count=expected_count,
            expected_dim=expected_dim,
        )

    def embed_documents(
        self,
        texts: list[str],
        *,
        batch_size: int = _DEFAULT_GEMINI_EMBEDDING_BATCH_SIZE,
    ) -> list[list[float]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        formatted_texts = [self._format_document(text) for text in texts]
        config = self._build_config()
        embeddings: list[list[float]] = []

        for batch in GoogleGenerativeAIEmbeddings._prepare_batches(formatted_texts, batch_size):
            try:
                result = self._embeddings.client.models.embed_content(
                    model=self._embeddings.model,
                    contents=[{"parts": [{"text": text}]} for text in batch],
                    config=config,
                )
            except ClientError as exc:
                msg = f"Error embedding content ({exc.status}): {exc}"
                raise GoogleGenerativeAIError(msg) from exc
            except Exception as exc:
                msg = f"Error embedding content: {exc}"
                raise GoogleGenerativeAIError(msg) from exc

            embeddings.extend(
                self._extract_vectors(
                    result,
                    expected_count=len(batch),
                    expected_dim=self._embeddings.output_dimensionality,
                )
            )
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        config = self._build_config()
        try:
            result = self._embeddings.client.models.embed_content(
                model=self._embeddings.model,
                contents=self._format_query(text),
                config=config,
            )
        except ClientError as exc:
            msg = f"Error embedding content ({exc.status}): {exc}"
            raise GoogleGenerativeAIError(msg) from exc
        except Exception as exc:
            msg = f"Error embedding content: {exc}"
            raise GoogleGenerativeAIError(msg) from exc

        return self._extract_vectors(
            result,
            expected_count=1,
            expected_dim=self._embeddings.output_dimensionality,
        )[0]

    async def aembed_documents(
        self,
        texts: list[str],
        *,
        batch_size: int = _DEFAULT_GEMINI_EMBEDDING_BATCH_SIZE,
    ) -> list[list[float]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        formatted_texts = [self._format_document(text) for text in texts]
        config = self._build_config()
        embeddings: list[list[float]] = []

        for batch in GoogleGenerativeAIEmbeddings._prepare_batches(formatted_texts, batch_size):
            try:
                result = await self._embeddings.client.aio.models.embed_content(
                    model=self._embeddings.model,
                    contents=[{"parts": [{"text": text}]} for text in batch],
                    config=config,
                )
            except ClientError as exc:
                msg = f"Error embedding content ({exc.status}): {exc}"
                raise GoogleGenerativeAIError(msg) from exc
            except Exception as exc:
                msg = f"Error embedding content: {exc}"
                raise GoogleGenerativeAIError(msg) from exc

            embeddings.extend(
                self._extract_vectors(
                    result,
                    expected_count=len(batch),
                    expected_dim=self._embeddings.output_dimensionality,
                )
            )
        return embeddings

    async def aembed_query(self, text: str) -> list[float]:
        config = self._build_config()
        try:
            result = await self._embeddings.client.aio.models.embed_content(
                model=self._embeddings.model,
                contents=self._format_query(text),
                config=config,
            )
        except ClientError as exc:
            msg = f"Error embedding content ({exc.status}): {exc}"
            raise GoogleGenerativeAIError(msg) from exc
        except Exception as exc:
            msg = f"Error embedding content: {exc}"
            raise GoogleGenerativeAIError(msg) from exc

        return self._extract_vectors(
            result,
            expected_count=1,
            expected_dim=self._embeddings.output_dimensionality,
        )[0]


def _expected_openai_batch_count(batch_input: Any) -> int:
    if isinstance(batch_input, str):
        return 1
    if isinstance(batch_input, list | tuple):
        if batch_input and all(
            isinstance(item, int) and not isinstance(item, bool) for item in batch_input
        ):
            return 1
        return len(batch_input)
    return 1


class _ValidatingSyncOpenAIEmbeddingClient:
    """Thin proxy validating each OpenAI sync embeddings batch response before concatenation."""

    def __init__(
        self,
        client: Any,
        validator: Callable[[Any, int], dict[str, Any]],
    ) -> None:
        self._client = client
        self._validator = validator

    def create(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        batch_input = kwargs["input"] if "input" in kwargs else (args[0] if args else [])
        expected_count = _expected_openai_batch_count(batch_input)
        response = self._client.create(*args, **kwargs)
        return self._validator(response, expected_count)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


class _ValidatingAsyncOpenAIEmbeddingClient:
    """Thin proxy validating each OpenAI async embeddings batch response before concatenation."""

    def __init__(
        self,
        client: Any,
        validator: Callable[[Any, int], dict[str, Any]],
    ) -> None:
        self._client = client
        self._validator = validator

    async def create(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        batch_input = kwargs["input"] if "input" in kwargs else (args[0] if args else [])
        expected_count = _expected_openai_batch_count(batch_input)
        response = await self._client.create(*args, **kwargs)
        return self._validator(response, expected_count)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


class _DimensionValidatingOpenAIEmbeddings(OpenAIEmbeddings):
    """OpenAIEmbeddings subclass verifying returned vector dimensions match EMBEDDING_DIM."""

    expected_dim: int = Field(exclude=True, gt=0)

    def _validate_vector(self, vector: list[Any]) -> list[float]:
        if len(vector) != self.expected_dim:
            raise LLMConfigurationError(
                f"Embedding model {self.model!r} returned {len(vector)}-dimensional vectors, "
                f"which does not match EMBEDDING_DIM={self.expected_dim}. "
                "Update EMBEDDING_DIM, enable OPENAI_EMBEDDING_SEND_DIMENSIONS=true if supported, "
                "or choose a matching embedding model."
            )
        validated: list[float] = []
        for value in vector:
            numeric = _coerce_finite_float(value)
            if numeric is None:
                raise LLMConfigurationError(
                    f"Embedding model {self.model!r} returned a non-finite or non-numeric "
                    f"embedding coordinate for EMBEDDING_DIM={self.expected_dim}."
                )
            validated.append(numeric)
        return validated

    def _validate_vectors(
        self,
        vectors: list[list[Any]],
        *,
        expected_count: int,
    ) -> list[list[float]]:
        if len(vectors) != expected_count:
            raise LLMConfigurationError(
                f"Embedding model {self.model!r} returned {len(vectors)} vectors, "
                f"expected {expected_count}."
            )
        return [self._validate_vector(vector) for vector in vectors]

    def _validate_batch_response(
        self,
        response: Any,
        expected_count: int,
    ) -> dict[str, Any]:
        payload: Any = response if isinstance(response, dict) else response.model_dump()
        if not isinstance(payload, dict):
            raise LLMConfigurationError(
                f"Embedding model {self.model!r} returned an invalid embedding response "
                f"for EMBEDDING_DIM={self.expected_dim}."
            )
        data = payload.get("data")
        if not isinstance(data, list) or len(data) != expected_count:
            actual_count = len(data) if isinstance(data, list) else 0
            raise LLMConfigurationError(
                f"Embedding model {self.model!r} returned {actual_count} vectors, "
                f"expected {expected_count}."
            )
        entries: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                raise LLMConfigurationError(
                    f"Embedding model {self.model!r} returned an invalid embedding entry "
                    f"for EMBEDDING_DIM={self.expected_dim}."
                )
            vector = item.get("embedding")
            if not isinstance(vector, list):
                raise LLMConfigurationError(
                    f"Embedding model {self.model!r} returned an invalid embedding entry "
                    f"for EMBEDDING_DIM={self.expected_dim}."
                )
            validated_vector = self._validate_vector(vector)
            entries.append({**item, "embedding": validated_vector})

        if any(item.get("index") is not None for item in entries):
            seen_indices: set[int] = set()
            for item in entries:
                index = item.get("index")
                if isinstance(index, bool) or not isinstance(index, int):
                    raise LLMConfigurationError(
                        f"Embedding model {self.model!r} returned an invalid embedding index "
                        f"{index!r}; expected integer indices covering 0..{expected_count - 1}."
                    )
                if index < 0 or index >= expected_count:
                    raise LLMConfigurationError(
                        f"Embedding model {self.model!r} returned out-of-range embedding index "
                        f"{index}; expected indices covering 0..{expected_count - 1}."
                    )
                if index in seen_indices:
                    raise LLMConfigurationError(
                        f"Embedding model {self.model!r} returned duplicate embedding index "
                        f"{index}; expected unique indices covering 0..{expected_count - 1}."
                    )
                seen_indices.add(index)
            return {**payload, "data": sorted(entries, key=lambda item: item["index"])}

        return {**payload, "data": entries}

    def embed_documents(
        self,
        texts: list[str],
        chunk_size: int | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        if self.client is None:
            vectors = super().embed_documents(texts, chunk_size=chunk_size, **kwargs)
            return self._validate_vectors(vectors, expected_count=len(texts))
        proxy = _ValidatingSyncOpenAIEmbeddingClient(self.client, self._validate_batch_response)
        scoped = self.model_copy(update={"client": proxy})
        vectors = OpenAIEmbeddings.embed_documents(
            scoped,
            texts,
            chunk_size=chunk_size,
            **kwargs,
        )
        return self._validate_vectors(vectors, expected_count=len(texts))

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        vector = super().embed_query(text, **kwargs)
        return self._validate_vector(vector)

    async def aembed_documents(
        self,
        texts: list[str],
        chunk_size: int | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        if self.async_client is None:
            vectors = await super().aembed_documents(texts, chunk_size=chunk_size, **kwargs)
            return self._validate_vectors(vectors, expected_count=len(texts))
        proxy = _ValidatingAsyncOpenAIEmbeddingClient(
            self.async_client,
            self._validate_batch_response,
        )
        scoped = self.model_copy(update={"async_client": proxy})
        vectors = await OpenAIEmbeddings.aembed_documents(
            scoped,
            texts,
            chunk_size=chunk_size,
            **kwargs,
        )
        return self._validate_vectors(vectors, expected_count=len(texts))

    async def aembed_query(self, text: str, **kwargs: Any) -> list[float]:
        vector = await super().aembed_query(text, **kwargs)
        return self._validate_vector(vector)


class _DimensionValidatingGoogleGenerativeAIEmbeddings(GoogleGenerativeAIEmbeddings):
    """GoogleGenerativeAIEmbeddings subclass verifying returned batch counts and dimensions."""

    def embed_documents(
        self,
        texts: list[str],
        *,
        batch_size: int = _DEFAULT_GEMINI_EMBEDDING_BATCH_SIZE,
        task_type: str | None = None,
        titles: list[str] | None = None,
        output_dimensionality: int | None = None,
    ) -> list[list[float]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        embeddings: list[list[float]] = []
        batch_start_index = 0
        effective_task_type = task_type or self.task_type or "RETRIEVAL_DOCUMENT"
        effective_dim = output_dimensionality or self.output_dimensionality

        for batch in GoogleGenerativeAIEmbeddings._prepare_batches(texts, batch_size):
            if titles:
                titles_batch = titles[batch_start_index : batch_start_index + len(batch)]
                batch_start_index += len(batch)
            else:
                titles_batch = None

            title = titles_batch[0] if titles_batch and len(titles_batch) == 1 else None
            config = self._build_config(
                task_type=effective_task_type,
                title=title,
                output_dimensionality=effective_dim,
            )

            try:
                result = self.client.models.embed_content(
                    model=self.model,
                    contents=[{"parts": [{"text": text}]} for text in batch],
                    config=config,
                )
            except ClientError as exc:
                msg = f"Error embedding content ({exc.status}): {exc}"
                raise GoogleGenerativeAIError(msg) from exc
            except Exception as exc:
                msg = f"Error embedding content: {exc}"
                raise GoogleGenerativeAIError(msg) from exc

            embeddings.extend(
                _extract_gemini_vectors(
                    result,
                    expected_count=len(batch),
                    expected_dim=effective_dim,
                )
            )
        return embeddings

    def embed_query(
        self,
        text: str,
        *,
        task_type: str | None = None,
        title: str | None = None,
        output_dimensionality: int | None = None,
    ) -> list[float]:
        effective_task_type = task_type or self.task_type or "RETRIEVAL_QUERY"
        effective_dim = output_dimensionality or self.output_dimensionality
        config = self._build_config(
            task_type=effective_task_type,
            title=title,
            output_dimensionality=effective_dim,
        )

        try:
            result = self.client.models.embed_content(
                model=self.model,
                contents=text,
                config=config,
            )
        except ClientError as exc:
            msg = f"Error embedding content ({exc.status}): {exc}"
            raise GoogleGenerativeAIError(msg) from exc
        except Exception as exc:
            msg = f"Error embedding content: {exc}"
            raise GoogleGenerativeAIError(msg) from exc

        return _extract_gemini_vectors(
            result,
            expected_count=1,
            expected_dim=effective_dim,
        )[0]

    async def aembed_documents(
        self,
        texts: list[str],
        *,
        batch_size: int = _DEFAULT_GEMINI_EMBEDDING_BATCH_SIZE,
        task_type: str | None = None,
        titles: list[str] | None = None,
        output_dimensionality: int | None = None,
    ) -> list[list[float]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        embeddings: list[list[float]] = []
        batch_start_index = 0
        effective_task_type = task_type or self.task_type or "RETRIEVAL_DOCUMENT"
        effective_dim = output_dimensionality or self.output_dimensionality

        for batch in GoogleGenerativeAIEmbeddings._prepare_batches(texts, batch_size):
            if titles:
                titles_batch = titles[batch_start_index : batch_start_index + len(batch)]
                batch_start_index += len(batch)
            else:
                titles_batch = None

            title = titles_batch[0] if titles_batch and len(titles_batch) == 1 else None
            config = self._build_config(
                task_type=effective_task_type,
                title=title,
                output_dimensionality=effective_dim,
            )

            try:
                result = await self.client.aio.models.embed_content(
                    model=self.model,
                    contents=[{"parts": [{"text": text}]} for text in batch],
                    config=config,
                )
            except ClientError as exc:
                msg = f"Error embedding content ({exc.status}): {exc}"
                raise GoogleGenerativeAIError(msg) from exc
            except Exception as exc:
                msg = f"Error embedding content: {exc}"
                raise GoogleGenerativeAIError(msg) from exc

            embeddings.extend(
                _extract_gemini_vectors(
                    result,
                    expected_count=len(batch),
                    expected_dim=effective_dim,
                )
            )
        return embeddings

    async def aembed_query(
        self,
        text: str,
        *,
        task_type: str | None = None,
        title: str | None = None,
        output_dimensionality: int | None = None,
    ) -> list[float]:
        effective_task_type = task_type or self.task_type or "RETRIEVAL_QUERY"
        effective_dim = output_dimensionality or self.output_dimensionality
        config = self._build_config(
            task_type=effective_task_type,
            title=title,
            output_dimensionality=effective_dim,
        )

        try:
            result = await self.client.aio.models.embed_content(
                model=self.model,
                contents=text,
                config=config,
            )
        except ClientError as exc:
            msg = f"Error embedding content ({exc.status}): {exc}"
            raise GoogleGenerativeAIError(msg) from exc
        except Exception as exc:
            msg = f"Error embedding content: {exc}"
            raise GoogleGenerativeAIError(msg) from exc

        return _extract_gemini_vectors(
            result,
            expected_count=1,
            expected_dim=effective_dim,
        )[0]


def _resolve_provider(
    provider: str | LLMProvider | None,
    cfg: Settings,
) -> LLMProvider:
    raw: str = cfg.llm_provider if provider is None else provider
    if isinstance(raw, LLMProvider):
        return raw

    normalized = raw.strip().lower()
    try:
        return LLMProvider(normalized)
    except ValueError as exc:
        raise LLMConfigurationError(
            f"Unsupported LLM provider: {raw!r}. Expected one of: openai, gemini."
        ) from exc


def _get_api_key(provider: LLMProvider, cfg: Settings) -> str | None:
    raw_key = cfg.openai_api_key if provider is LLMProvider.OPENAI else cfg.gemini_api_key
    if raw_key is None:
        return None
    stripped = raw_key.strip()
    return stripped or None


def _require_api_key(provider: LLMProvider, cfg: Settings) -> SecretStr:
    key = _get_api_key(provider, cfg)
    if key is None:
        env_var = "OPENAI_API_KEY" if provider is LLMProvider.OPENAI else "GEMINI_API_KEY"
        raise LLMConfigurationError(
            f"{env_var} is not configured for LLM provider {provider.value!r}."
        )
    return SecretStr(key)


def _secondary_provider(primary: LLMProvider) -> LLMProvider:
    if primary is LLMProvider.OPENAI:
        return LLMProvider.GEMINI
    return LLMProvider.OPENAI


def _is_canonical_openai_base_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme.lower() == "https"
        and (parsed.hostname or "").lower() == "api.openai.com"
        and port in (None, 443)
        and parsed.username is None
        and parsed.password is None
        and parsed.path in {"/v1", "/v1/"}
        and parsed.params == ""
        and parsed.query == ""
        and parsed.fragment == ""
    )


def _get_custom_openai_base_url(cfg: Settings) -> str | None:
    if cfg.openai_base_url is None:
        return None
    stripped = cfg.openai_base_url.strip()
    if not stripped or _is_canonical_openai_base_url(stripped):
        return None
    return stripped


def _is_cleartext_http_url(url: str) -> bool:
    try:
        return urlparse(url.strip()).scheme.lower() == "http"
    except ValueError:
        return False


def _validate_openai_base_url_security(base_url: str) -> None:
    try:
        parsed = urlparse(base_url.strip())
        _ = parsed.port
    except ValueError:
        raise LLMConfigurationError(
            "OPENAI_BASE_URL must be a valid URL with a non-empty host."
        ) from None
    if parsed.username is not None or parsed.password is not None:
        raise LLMConfigurationError(
            "OPENAI_BASE_URL must not contain embedded credentials (username/password); "
            "configure authentication via OPENAI_API_KEY with https:// instead."
        )


def _resolve_openai_api_key(base_url: str, cfg: Settings) -> SecretStr:
    _validate_openai_base_url_security(base_url)
    configured_key = _get_api_key(LLMProvider.OPENAI, cfg)
    if _is_cleartext_http_url(base_url):
        if configured_key is not None:
            raise LLMConfigurationError(
                "Refusing to send OPENAI_API_KEY over cleartext http:// OPENAI_BASE_URL. "
                "Use https:// when authentication is required, or leave OPENAI_API_KEY unset "
                "for unauthenticated local http:// servers."
            )
        return _LOCAL_HTTP_OPENAI_API_KEY
    return _require_api_key(LLMProvider.OPENAI, cfg)


def _is_provider_configured(provider: LLMProvider, cfg: Settings) -> bool:
    if _get_api_key(provider, cfg) is not None:
        return True
    if provider is LLMProvider.OPENAI:
        custom_base_url = _get_custom_openai_base_url(cfg)
        return custom_base_url is not None and _is_cleartext_http_url(custom_base_url)
    return False


def _is_canonical_gemini_base_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme.lower() == "https"
        and (parsed.hostname or "").lower() == "generativelanguage.googleapis.com"
        and port in (None, 443)
        and parsed.username is None
        and parsed.password is None
        and parsed.path in {"", "/"}
        and parsed.params == ""
        and parsed.query == ""
        and parsed.fragment == ""
    )


def _extract_secret_string(value: Any) -> str | None:
    if isinstance(value, SecretStr):
        stripped = value.get_secret_value().strip()
        return stripped or None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return None


_PENDING_CLOSE_TASKS: set[asyncio.Task[Any]] = set()


def _on_close_task_done(task: asyncio.Task[Any]) -> None:
    _PENDING_CLOSE_TASKS.discard(task)
    if not task.cancelled():
        with contextlib.suppress(Exception):
            task.exception()


def _invoke_close_safely(close_fn: Any) -> None:
    if not callable(close_fn):
        return
    result: Any = None
    try:
        result = close_fn()
        if inspect.iscoroutine(result):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(result)
            else:
                task = loop.create_task(result)
                _PENDING_CLOSE_TASKS.add(task)
                task.add_done_callback(_on_close_task_done)
            result = None
    except Exception:
        if inspect.iscoroutine(result):
            result.close()


def _close_client_safely(client: Any) -> None:
    _invoke_close_safely(getattr(client, "close", None))


def _close_gemini_client_safely(client: Any) -> None:
    _close_client_safely(client)
    aio_client = getattr(client, "aio", None)
    _invoke_close_safely(getattr(aio_client, "aclose", None))


def _owns_openai_root_client_transport(
    chat_model: Any,
    root_client: Any,
    *,
    http_client_attr: str,
) -> bool:
    if root_client is None:
        return False
    if isinstance(root_client, openai.OpenAI | openai.AsyncOpenAI):
        explicit_http_client = getattr(chat_model, http_client_attr, None)
        return (
            explicit_http_client is not None
            and getattr(root_client, "_client", None) is explicit_http_client
        )
    return True


def _close_openai_chat_clients(chat_model: Any) -> None:
    root_client = getattr(chat_model, "root_client", None)
    if _owns_openai_root_client_transport(
        chat_model,
        root_client,
        http_client_attr="http_client",
    ):
        _close_client_safely(root_client)
    root_async_client = getattr(chat_model, "root_async_client", None)
    if _owns_openai_root_client_transport(
        chat_model,
        root_async_client,
        http_client_attr="http_async_client",
    ):
        _close_client_safely(root_async_client)


def _validate_openai_chat_endpoint_security(
    base_url: Any,
    *,
    expected_base_url: str,
    is_keyless_local_http: bool,
    effective_api_key: str | None,
    provider_api_key: str | None,
) -> None:
    if not isinstance(base_url, str) or not base_url.strip():
        raise LLMConfigurationError("OpenAI chat endpoint base URL must be a valid https:// URL.")
    stripped_base_url = base_url.strip()
    try:
        parsed = urlparse(stripped_base_url)
        _ = parsed.port
    except ValueError:
        raise LLMConfigurationError(
            "OpenAI chat endpoint base URL must be a valid https:// URL."
        ) from None

    has_forbidden_url_parts = (
        not parsed.netloc
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or bool(parsed.query)
        or bool(parsed.fragment)
        or "?" in stripped_base_url
        or "#" in stripped_base_url
    )

    if (
        is_keyless_local_http
        and stripped_base_url == expected_base_url.strip()
        and parsed.scheme.lower() == "http"
        and not has_forbidden_url_parts
        and parsed.hostname is not None
        and _is_allowed_http_host(parsed.hostname)
        and effective_api_key == _LOCAL_HTTP_OPENAI_API_KEY.get_secret_value()
    ):
        return

    if parsed.scheme.lower() != "https" or has_forbidden_url_parts:
        raise LLMConfigurationError(
            "OpenAI chat endpoint must use https:// without embedded credentials, "
            "query parameters, or fragments."
        )

    normalized_provider_key = _extract_secret_string(provider_api_key)
    if (
        stripped_base_url != expected_base_url.strip()
        and normalized_provider_key is not None
        and effective_api_key == normalized_provider_key
    ):
        raise LLMConfigurationError(
            "Refusing to send OPENAI_API_KEY to a gateway-overridden endpoint. "
            "Use the configured OpenAI endpoint or configure a dedicated gateway credential."
        )


def _prevalidate_openai_chat_gateway_security(
    *,
    expected_base_url: str,
    api_key: SecretStr,
    is_keyless_local_http: bool,
    provider_api_key: str | None,
) -> None:
    resolved_gateway = _resolve_gateway_config(
        base_url=expected_base_url,
        api_key=api_key,
        provider_path="openai/v1",
        base_url_env="OPENAI_API_BASE",
        api_key_env="OPENAI_API_KEY",
    )
    _validate_openai_chat_endpoint_security(
        resolved_gateway.base_url,
        expected_base_url=expected_base_url,
        is_keyless_local_http=is_keyless_local_http,
        effective_api_key=_extract_secret_string(resolved_gateway.api_key),
        provider_api_key=provider_api_key,
    )


def _ensure_openai_chat_endpoint_security(
    chat_model: ChatOpenAI,
    *,
    expected_base_url: str,
    is_keyless_local_http: bool,
    provider_api_key: str | None,
) -> None:
    if not any(
        hasattr(chat_model, attr)
        for attr in ("openai_api_base", "openai_api_key", "root_client", "root_async_client")
    ):
        return

    effective_base_url = getattr(chat_model, "openai_api_base", None)
    effective_api_key = _extract_secret_string(getattr(chat_model, "openai_api_key", None))
    try:
        _validate_openai_chat_endpoint_security(
            effective_base_url,
            expected_base_url=expected_base_url,
            is_keyless_local_http=is_keyless_local_http,
            effective_api_key=effective_api_key,
            provider_api_key=provider_api_key,
        )
    except LLMConfigurationError:
        _close_openai_chat_clients(chat_model)
        raise


def _validate_gemini_endpoint_security(
    base_url: str | None,
    *,
    effective_api_key: str | None,
    provider_api_key: SecretStr,
) -> None:
    if not isinstance(base_url, str) or not base_url.strip():
        raise LLMConfigurationError("Gemini endpoint base URL must be a valid https:// URL.")
    try:
        parsed = urlparse(base_url.strip())
        _ = parsed.port
    except ValueError:
        raise LLMConfigurationError(
            "Gemini endpoint base URL must be a valid https:// URL."
        ) from None
    if (
        parsed.scheme.lower() != "https"
        or not parsed.netloc
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise LLMConfigurationError(
            "Gemini endpoint must use https:// without embedded credentials, query parameters, "
            "or fragments."
        )
    if (
        not _is_canonical_gemini_base_url(base_url)
        and effective_api_key is not None
        and effective_api_key.strip() == provider_api_key.get_secret_value().strip()
    ):
        raise LLMConfigurationError(
            "Refusing to send GEMINI_API_KEY to a non-Google endpoint. "
            "Use the direct Gemini Developer API endpoint or configure an explicit gateway "
            "credential."
        )


def _prevalidate_gemini_chat_gateway_security(*, api_key: SecretStr) -> None:
    resolved_gateway = _resolve_gateway_config(
        base_url=_DEFAULT_GEMINI_BASE_URL,
        api_key=api_key,
        provider_path="gemini",
        api_key_env=["GOOGLE_API_KEY", "GEMINI_API_KEY"],
    )
    _validate_gemini_endpoint_security(
        resolved_gateway.base_url,
        effective_api_key=_extract_secret_string(resolved_gateway.api_key),
        provider_api_key=api_key,
    )


def _ensure_gemini_developer_api_client(
    gemini_model: ChatGoogleGenerativeAI | GoogleGenerativeAIEmbeddings,
    api_key: SecretStr,
) -> None:
    """Enforce Gemini Developer API transport, HTTPS endpoint, and API key scoping.

    ``langchain-google-genai`` 4.6.0 passes ``api_key`` directly on first client init when
    ``vertexai=False`` (avoiding Vertex ADC initialization), but omits ``vertexai=False`` from
    its ``google.genai.Client(...)`` call. When ``GOOGLE_GENAI_USE_VERTEXAI=true`` or
    ``GOOGLE_GENAI_USE_ENTERPRISE=true`` is set in the environment, ``google-genai`` still
    targets Vertex AI (``aiplatform.googleapis.com``) unless ``vertexai=False`` is passed.
    Additionally, active gateway context overrides must always use HTTPS and must never receive
    the direct Gemini provider API key.
    """
    client = getattr(gemini_model, "client", None)
    api_client = getattr(client, "_api_client", None)
    raw_model_base_url = getattr(gemini_model, "base_url", None)
    model_base_url = raw_model_base_url if isinstance(raw_model_base_url, str) else None
    if api_client is None and model_base_url is None:
        return
    model_api_key = _extract_secret_string(getattr(gemini_model, "google_api_key", None))

    if api_client is not None and bool(getattr(api_client, "vertexai", False)):
        target_base_url = model_base_url or _DEFAULT_GEMINI_BASE_URL
        target_api_key = model_api_key or api_key.get_secret_value().strip()
        try:
            _validate_gemini_endpoint_security(
                target_base_url,
                effective_api_key=target_api_key,
                provider_api_key=api_key,
            )
        except LLMConfigurationError:
            _close_gemini_client_safely(client)
            raise

        existing_http_options = getattr(api_client, "_http_options", None)
        api_version = (
            existing_http_options.api_version
            if existing_http_options is not None
            and isinstance(existing_http_options.api_version, str)
            else None
        )
        component_name = (
            "ChatGoogleGenerativeAI"
            if isinstance(gemini_model, ChatGoogleGenerativeAI)
            else "GoogleGenerativeAIEmbeddings"
        )
        _, user_agent = get_user_agent(component_name)
        headers: dict[str, str] = {"user-agent": user_agent}
        additional_headers = getattr(gemini_model, "additional_headers", None)
        if isinstance(additional_headers, dict):
            headers.update(
                {
                    k: v
                    for k, v in additional_headers.items()
                    if k.lower() not in {"x-goog-api-key", "authorization"}
                }
            )
        client_args = getattr(gemini_model, "client_args", None)
        http_options = HttpOptions(
            base_url=target_base_url,
            api_version=api_version,
            headers=headers,
            client_args=client_args,
            async_client_args=client_args,
        )
        try:
            new_client = GenAIClient(
                vertexai=False,
                api_key=target_api_key,
                http_options=http_options,
            )
        except Exception:
            _close_gemini_client_safely(client)
            raise
        _close_gemini_client_safely(client)
        gemini_model.client = new_client
        cleanup = getattr(gemini_model, "_client_cleanup", None)
        if cleanup is not None and hasattr(cleanup, "_client"):
            cleanup._client = new_client
        client = new_client
        api_client = getattr(new_client, "_api_client", None)

    effective_http_options = getattr(api_client, "_http_options", None)
    client_base_url = (
        effective_http_options.base_url
        if effective_http_options is not None and isinstance(effective_http_options.base_url, str)
        else None
    )
    effective_base_url = client_base_url or model_base_url
    effective_api_key = (
        _extract_secret_string(getattr(api_client, "api_key", None)) or model_api_key
    )
    try:
        _validate_gemini_endpoint_security(
            effective_base_url,
            effective_api_key=effective_api_key,
            provider_api_key=api_key,
        )
        if model_base_url is not None and model_base_url != effective_base_url:
            _validate_gemini_endpoint_security(
                model_base_url,
                effective_api_key=effective_api_key,
                provider_api_key=api_key,
            )
    except LLMConfigurationError:
        _close_gemini_client_safely(client)
        raise


def _resolve_gemini_developer_api_model(model: str) -> str:
    """Validate and normalize a Gemini Developer API model identifier.

    Accepts plain model IDs (e.g. ``gemini-3.5-flash``), ``models/<id>``, and
    ``tunedModels/<id>``. Rejects Vertex AI resource paths (such as ``publishers/...`` or
    ``projects/...``) and malformed paths before client construction so they are never
    forwarded to the Gemini Developer API.
    """
    stripped = model.strip()
    if not stripped:
        raise LLMConfigurationError("Gemini model name must not be empty.")
    if any(token in stripped for token in ("..", "?", "&", "#")) or any(
        ch.isspace() for ch in stripped
    ):
        raise LLMConfigurationError(f"Invalid Gemini Developer API model name {model!r}.")
    if "/" not in stripped:
        return stripped
    prefix, sep, model_id = stripped.partition("/")
    if not sep or not model_id or "/" in model_id:
        raise LLMConfigurationError(
            f"Gemini model {model!r} is not a valid Gemini Developer API model name. "
            "Use a plain model ID (e.g. 'gemini-3.5-flash') or 'models/<id>' "
            "(Vertex AI resource paths like 'publishers/...' or 'projects/...' are not "
            "supported with the Gemini Developer API)."
        )
    lower_prefix = prefix.lower()
    if lower_prefix == "models":
        return f"models/{model_id}"
    if lower_prefix == "tunedmodels":
        return f"tunedModels/{model_id}"
    raise LLMConfigurationError(
        f"Gemini model {model!r} is not a valid Gemini Developer API model name. "
        "Use a plain model ID (e.g. 'gemini-3.5-flash') or 'models/<id>' "
        "(Vertex AI resource paths like 'publishers/...' or 'projects/...' are not "
        "supported with the Gemini Developer API)."
    )


def _normalize_gemini_model(model: str) -> str:
    normalized = model.strip().lower()
    for prefix in ("models/", "tunedmodels/"):
        if normalized.startswith(prefix):
            return normalized.removeprefix(prefix)
    return normalized


def _is_gemini_embedding_2(model: str) -> bool:
    return _GEMINI_EMBEDDING_2_RE.match(_normalize_gemini_model(model)) is not None


def _resolve_temperature(temperature: float | None, cfg: Settings) -> float | None:
    resolved = cfg.llm_temperature if temperature is None else temperature
    if resolved is not None and (not math.isfinite(resolved) or not (0.0 <= resolved <= 2.0)):
        raise LLMConfigurationError(
            f"LLM temperature must be a finite number between 0.0 and 2.0, got {resolved}."
        )
    return resolved


def _validate_model_temperature(
    provider: LLMProvider,
    model: str,
    temperature: float | None,
    *,
    uses_custom_base_url: bool = False,
) -> None:
    if temperature is None:
        return

    if provider is LLMProvider.GEMINI:
        normalized = _normalize_gemini_model(model)
        base_model = re.sub(r"-\d{3}$", "", normalized)
        serving_model = _GEMINI_SERVING_MODEL_ALIASES.get(base_model, base_model)
        if serving_model in _GEMINI_FIXED_SAMPLING_MODELS:
            raise LLMConfigurationError(
                f"Gemini model {model!r} uses fixed sampling defaults and does not support "
                f"an explicit temperature override (got {temperature}). "
                "Leave LLM_TEMPERATURE unset or choose a sampling-capable model."
            )
        return

    normalized_openai = model.strip().lower()
    if not uses_custom_base_url and _OPENAI_GPT6_RE.match(normalized_openai) is not None:
        raise LLMConfigurationError(
            f"OpenAI model {model!r} uses reasoning by default and does not support "
            f"an explicit temperature override (got {temperature}). "
            "Leave LLM_TEMPERATURE unset or choose a sampling-capable model."
        )

    is_langchain_stripped_gpt5 = (
        normalized_openai.startswith("gpt-5") and "chat" not in normalized_openai
    )
    if uses_custom_base_url:
        is_fixed_temperature_model = is_langchain_stripped_gpt5
    else:
        is_fixed_gpt5 = (
            _OPENAI_GPT5_RE.match(normalized_openai) is not None
            and _OPENAI_GPT5_CHAT_RE.match(normalized_openai) is None
        )
        is_reasoning_o_series = _OPENAI_REASONING_RE.match(normalized_openai) is not None
        is_fixed_temperature_model = (
            is_fixed_gpt5 or is_langchain_stripped_gpt5 or is_reasoning_o_series
        )
    if is_fixed_temperature_model and temperature != 1.0:
        raise LLMConfigurationError(
            f"OpenAI model {model!r} does not support temperature={temperature} "
            "(only default/unset or 1.0 is supported). "
            "Leave LLM_TEMPERATURE unset or choose a sampling-capable model."
        )


def _resolve_openai_embedding_dimensions(
    model: str,
    embedding_dim: int,
    *,
    uses_custom_base_url: bool = False,
    send_dimensions: bool | None,
) -> int | None:
    normalized_model = model.strip().lower().rsplit("/", maxsplit=1)[-1]
    if not uses_custom_base_url:
        fixed_dim = _OPENAI_FIXED_DIM_EMBEDDING_MODELS.get(normalized_model)
        if fixed_dim is not None:
            if embedding_dim != fixed_dim:
                raise LLMConfigurationError(
                    f"Embedding model {model!r} returns fixed {fixed_dim}-dimensional vectors "
                    f"and does not support EMBEDDING_DIM={embedding_dim}."
                )
            if send_dimensions is True:
                raise LLMConfigurationError(
                    f"Embedding model {model!r} returns fixed {fixed_dim}-dimensional vectors "
                    "and does not support OPENAI_EMBEDDING_SEND_DIMENSIONS=true."
                )
            return None

        native_dim = _OPENAI_CANONICAL_VARIABLE_DIM_NATIVE_DIMS.get(normalized_model)
        if native_dim is not None:
            if send_dimensions is False and embedding_dim != native_dim:
                raise LLMConfigurationError(
                    f"OpenAI embedding model {model!r} returns native {native_dim}-dimensional "
                    "vectors when OPENAI_EMBEDDING_SEND_DIMENSIONS=false, which does not match "
                    f"EMBEDDING_DIM={embedding_dim}. Enable OPENAI_EMBEDDING_SEND_DIMENSIONS "
                    f"(or leave it unset for auto) or set EMBEDDING_DIM={native_dim}."
                )
            if send_dimensions is not False and embedding_dim > native_dim:
                raise LLMConfigurationError(
                    f"OpenAI embedding model {model!r} has a maximum native dimension of "
                    f"{native_dim} and does not support EMBEDDING_DIM={embedding_dim}. "
                    f"Set EMBEDDING_DIM <= {native_dim} or choose a larger embedding model."
                )

    if send_dimensions is False:
        return None
    if send_dimensions is True:
        return embedding_dim

    if _OPENAI_DIMENSIONS_SUPPORTED_RE.match(normalized_model) is not None:
        return embedding_dim

    return None


def get_chat_model(
    *,
    provider: str | LLMProvider | None = None,
    temperature: float | None = None,
    app_settings: Settings | None = None,
) -> BaseChatModel:
    """Build and return the configured LangChain chat model for the selected provider."""
    cfg = app_settings if app_settings is not None else settings
    resolved_provider = _resolve_provider(provider, cfg)

    if resolved_provider is LLMProvider.OPENAI:
        custom_base_url = _get_custom_openai_base_url(cfg)
        openai_base_url = custom_base_url or _DEFAULT_OPENAI_BASE_URL
        api_key = _resolve_openai_api_key(openai_base_url, cfg)
        resolved_temperature = _resolve_temperature(temperature, cfg)
        _validate_model_temperature(
            resolved_provider,
            cfg.openai_chat_model,
            resolved_temperature,
            uses_custom_base_url=custom_base_url is not None,
        )
        _prevalidate_openai_chat_gateway_security(
            expected_base_url=openai_base_url,
            api_key=api_key,
            is_keyless_local_http=api_key is _LOCAL_HTTP_OPENAI_API_KEY,
            provider_api_key=cfg.openai_api_key,
        )
        chat_kwargs: dict[str, Any] = {
            "model": cfg.openai_chat_model,
            "api_key": api_key,
            "base_url": openai_base_url,
        }
        if resolved_temperature is not None:
            chat_kwargs["temperature"] = resolved_temperature
        if cfg.openai_reasoning_effort is not None:
            chat_kwargs["reasoning_effort"] = cfg.openai_reasoning_effort
        chat_model = ChatOpenAI(**chat_kwargs)
        _ensure_openai_chat_endpoint_security(
            chat_model,
            expected_base_url=openai_base_url,
            is_keyless_local_http=api_key is _LOCAL_HTTP_OPENAI_API_KEY,
            provider_api_key=cfg.openai_api_key,
        )
        return chat_model

    api_key = _require_api_key(resolved_provider, cfg)
    gemini_chat_model = _resolve_gemini_developer_api_model(cfg.gemini_chat_model)
    resolved_temperature = _resolve_temperature(temperature, cfg)
    _validate_model_temperature(
        resolved_provider,
        gemini_chat_model,
        resolved_temperature,
    )
    _prevalidate_gemini_chat_gateway_security(api_key=api_key)
    gemini_model = ChatGoogleGenerativeAI(
        model=gemini_chat_model,
        api_key=api_key,
        base_url=_DEFAULT_GEMINI_BASE_URL,
        temperature=resolved_temperature,
        vertexai=False,
    )
    _ensure_gemini_developer_api_client(gemini_model, api_key)
    return gemini_model


def get_fallback_chat_model(
    *,
    provider: str | LLMProvider | None = None,
    temperature: float | None = None,
    app_settings: Settings | None = None,
) -> BaseChatModel | None:
    """Build the secondary chat model when fallback is enabled and compatible."""
    cfg = app_settings if app_settings is not None else settings
    primary = _resolve_provider(provider, cfg)
    resolved_temperature = _resolve_temperature(temperature, cfg)
    if not cfg.llm_fallback_enabled:
        return None

    secondary = _secondary_provider(primary)
    if not _is_provider_configured(secondary, cfg):
        return None

    secondary_model = (
        cfg.openai_chat_model if secondary is LLMProvider.OPENAI else cfg.gemini_chat_model
    )
    try:
        return get_chat_model(
            provider=secondary,
            temperature=resolved_temperature,
            app_settings=cfg,
        )
    except LLMConfigurationError as exc:
        logger.warning(
            "Skipping optional fallback chat model %r for provider %r: %s",
            secondary_model,
            secondary.value,
            exc,
        )
        return None
    except Exception as exc:
        logger.warning(
            "Skipping optional fallback chat model %r for provider %r due to %s",
            secondary_model,
            secondary.value,
            type(exc).__name__,
        )
        return None


def get_chat_model_with_fallback(
    *,
    provider: str | LLMProvider | None = None,
    temperature: float | None = None,
    app_settings: Settings | None = None,
) -> Runnable[LanguageModelInput, BaseMessage]:
    """Build the primary chat model and attach the fallback model when available.

    Note: LangChain's ``RunnableWithFallbacks`` switches to a fallback only when the primary
    fails before yielding its first streamed chunk; streaming callers must handle mid-stream
    errors explicitly.
    """
    cfg = app_settings if app_settings is not None else settings
    primary_model = get_chat_model(
        provider=provider,
        temperature=temperature,
        app_settings=cfg,
    )
    fallback_model = get_fallback_chat_model(
        provider=provider,
        temperature=temperature,
        app_settings=cfg,
    )
    if fallback_model is not None:
        return primary_model.with_fallbacks([fallback_model])
    return primary_model


def get_embeddings_model(
    *,
    provider: str | LLMProvider | None = None,
    app_settings: Settings | None = None,
) -> Embeddings:
    """Build and return the configured LangChain embeddings model for the selected provider.

    Note: Vectors from different providers or embedding models do not share an embedding space
    even when ``EMBEDDING_DIM`` matches; re-index stored embeddings after changing encoders.
    """
    cfg = app_settings if app_settings is not None else settings
    resolved_provider = _resolve_provider(provider, cfg)

    if resolved_provider is LLMProvider.OPENAI:
        custom_base_url = _get_custom_openai_base_url(cfg)
        openai_base_url = custom_base_url or _DEFAULT_OPENAI_BASE_URL
        api_key = _resolve_openai_api_key(openai_base_url, cfg)
        resolved_dimensions = _resolve_openai_embedding_dimensions(
            cfg.openai_embedding_model,
            cfg.embedding_dim,
            uses_custom_base_url=custom_base_url is not None,
            send_dimensions=cfg.openai_embedding_send_dimensions,
        )
        if custom_base_url is not None:
            return _DimensionValidatingOpenAIEmbeddings(
                model=cfg.openai_embedding_model,
                api_key=api_key,
                dimensions=resolved_dimensions,
                base_url=custom_base_url,
                check_embedding_ctx_length=False,
                expected_dim=cfg.embedding_dim,
            )
        return _DimensionValidatingOpenAIEmbeddings(
            model=cfg.openai_embedding_model,
            api_key=api_key,
            dimensions=resolved_dimensions,
            base_url=_DEFAULT_OPENAI_BASE_URL,
            expected_dim=cfg.embedding_dim,
        )

    api_key = _require_api_key(resolved_provider, cfg)
    gemini_embedding_model = _resolve_gemini_developer_api_model(cfg.gemini_embedding_model)
    if _is_gemini_embedding_2(gemini_embedding_model):
        if not (_GEMINI_EMBEDDING_2_MIN_DIM <= cfg.embedding_dim <= _GEMINI_EMBEDDING_2_MAX_DIM):
            raise LLMConfigurationError(
                f"Gemini embedding model {gemini_embedding_model!r} supports "
                f"{_GEMINI_EMBEDDING_2_MIN_DIM}-{_GEMINI_EMBEDDING_2_MAX_DIM} dimensions and "
                f"does not support EMBEDDING_DIM={cfg.embedding_dim}. "
                f"Set EMBEDDING_DIM between {_GEMINI_EMBEDDING_2_MIN_DIM} and "
                f"{_GEMINI_EMBEDDING_2_MAX_DIM}."
            )
        gemini_embeddings = GoogleGenerativeAIEmbeddings(
            model=gemini_embedding_model,
            api_key=api_key,
            base_url=_DEFAULT_GEMINI_BASE_URL,
            output_dimensionality=cfg.embedding_dim,
            vertexai=False,
        )
        _ensure_gemini_developer_api_client(gemini_embeddings, api_key)
        return _GeminiEmbedding2Adapter(gemini_embeddings)

    gemini_embeddings = _DimensionValidatingGoogleGenerativeAIEmbeddings(
        model=gemini_embedding_model,
        api_key=api_key,
        base_url=_DEFAULT_GEMINI_BASE_URL,
        output_dimensionality=cfg.embedding_dim,
        vertexai=False,
    )
    _ensure_gemini_developer_api_client(gemini_embeddings, api_key)
    return gemini_embeddings


def _uses_custom_openai_endpoint(model: BaseChatModel) -> bool:
    """Return True when ``model`` is a ChatOpenAI targeting a non-OpenAI base URL (e.g., Ollama)."""
    if not isinstance(model, ChatOpenAI):
        return False
    base_url = getattr(model, "openai_api_base", None)
    if not isinstance(base_url, str) or not base_url.strip():
        return False
    return not _is_canonical_openai_base_url(base_url)


def with_provider_structured_output(
    model: BaseChatModel,
    schema: type[BaseModel],
) -> Runnable[LanguageModelInput, Any]:
    """Attach structured output using ``function_calling`` for custom OpenAI-compatible servers."""
    if _uses_custom_openai_endpoint(model):
        return model.with_structured_output(schema, method="function_calling")
    return model.with_structured_output(schema)
