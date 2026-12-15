import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.ai.llm import LLMProvider, get_embeddings_model
from app.core.config import Settings, settings
from app.repositories.knowledge import (
    ChunkRecord,
    EmbeddingSpace,
    KnowledgeRepository,
    StaleIngestionSnapshotError,
    validate_embedding_space,
)

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_EMBED_BATCH_SIZE",
    "DEFAULT_KNOWLEDGE_BASE_DIR",
    "DEFAULT_MAX_CONFLICT_RETRIES",
    "SUPPORTED_EXTENSIONS",
    "IngestionSummary",
    "KnowledgeIngestionError",
    "KnowledgeIngestionService",
    "PreparedChunk",
    "compute_content_hash",
    "infer_category",
    "load_and_split_documents",
    "resolve_embedding_space",
]

DEFAULT_KNOWLEDGE_BASE_DIR = Path("data/knowledge_base")
DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_EMBED_BATCH_SIZE = 64
DEFAULT_MAX_CONFLICT_RETRIES = 3
SUPPORTED_EXTENSIONS = frozenset({".md", ".pdf"})


class KnowledgeIngestionError(RuntimeError):
    """Raised when knowledge-base loading, chunking, or embedding validation fails."""


@dataclass(frozen=True)
class PreparedChunk:
    """Deterministic text chunk and metadata prior to embedding generation."""

    content_hash: str
    content: str
    chunk_metadata: dict[str, Any]


@dataclass(frozen=True)
class IngestionSummary:
    """Result summary produced by a knowledge-base ingestion run."""

    files_scanned: int
    total_chunks: int
    inserted_chunks: int
    skipped_chunks: int
    deleted_chunks: int
    reindexed: bool
    embedding_space: EmbeddingSpace


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise KnowledgeIngestionError(f"{name} must be a positive integer.")


def _validate_non_negative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise KnowledgeIngestionError(f"{name} must be a non-negative integer.")


def _validate_chunking_params(chunk_size: int, chunk_overlap: int) -> None:
    _validate_positive_int("chunk_size", chunk_size)
    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise KnowledgeIngestionError(
            "chunk_overlap must be a non-negative integer strictly less than chunk_size."
        )


def resolve_embedding_space(cfg: Settings) -> EmbeddingSpace:
    """Resolve the active ``(provider, model, dim)`` embedding space from settings."""
    provider = cfg.llm_provider.strip().lower()
    if provider == LLMProvider.OPENAI.value:
        model = cfg.openai_embedding_model.strip()
    elif provider == LLMProvider.GEMINI.value:
        model = cfg.gemini_embedding_model.strip()
    else:
        raise KnowledgeIngestionError(
            f"Unsupported LLM provider {cfg.llm_provider!r} for knowledge ingestion."
        )

    if not model:
        raise KnowledgeIngestionError("Configured embedding model name must not be empty.")

    _validate_positive_int("embedding_dim", cfg.embedding_dim)
    return EmbeddingSpace(provider=provider, model=model, dim=cfg.embedding_dim)


def infer_category(relative_path: Path) -> str:
    """Infer a high-level knowledge-base document category from its filename."""
    stem = relative_path.stem.lower()
    if "return" in stem:
        return "returns"
    if "shipping" in stem:
        return "shipping"
    if "warranty" in stem:
        return "warranty"
    if "payment" in stem or "faq" in stem:
        return "faq"
    if "manual" in stem:
        return "manual"
    return "general"


def compute_content_hash(
    *,
    source: str,
    page: int | None,
    chunk_index: int,
    content: str,
) -> str:
    """Compute a deterministic SHA-256 hex digest for a prepared chunk."""
    payload = json.dumps(
        {
            "source": source,
            "page": page,
            "chunk_index": chunk_index,
            "content": content,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _discover_source_files(knowledge_base_dir: Path) -> list[tuple[Path, str]]:
    if not knowledge_base_dir.exists() or not knowledge_base_dir.is_dir():
        raise KnowledgeIngestionError(
            f"Knowledge base directory does not exist or is not a directory: {knowledge_base_dir}"
        )

    base_resolved = knowledge_base_dir.resolve(strict=True)
    discovered: list[tuple[Path, str]] = []
    visited_dirs: set[Path] = {base_resolved}

    def _walk(current_dir: Path) -> None:
        try:
            entries = sorted(current_dir.iterdir(), key=lambda item: item.name)
        except OSError as exc:
            raise KnowledgeIngestionError(
                f"Failed to scan knowledge base directory {current_dir}: {exc}"
            ) from exc

        for entry in entries:
            if entry.name.startswith("."):
                continue

            relative = entry.relative_to(knowledge_base_dir).as_posix()
            try:
                resolved = entry.resolve(strict=True)
            except OSError as exc:
                raise KnowledgeIngestionError(
                    f"Unreadable path in knowledge base: {relative}"
                ) from exc

            if not resolved.is_relative_to(base_resolved):
                raise KnowledgeIngestionError(
                    f"Symlink or path escapes knowledge base directory: {relative}"
                )

            if resolved.is_dir():
                if resolved not in visited_dirs:
                    visited_dirs.add(resolved)
                    _walk(entry)
                continue

            if resolved.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
                discovered.append((entry, relative))

    _walk(knowledge_base_dir)
    discovered.sort(key=lambda item: item[1])
    return discovered


def _build_chunk_metadata(
    *,
    source: str,
    page: int | None,
    category: str,
    chunk_index: int,
    embedding_space: EmbeddingSpace,
) -> dict[str, Any]:
    return {
        "source": source,
        "page": page,
        "category": category,
        "chunk_index": chunk_index,
        "embedding_provider": embedding_space.provider,
        "embedding_model": embedding_space.model,
        "embedding_dim": embedding_space.dim,
    }


def _split_markdown_file(
    file_path: Path,
    *,
    source: str,
    category: str,
    splitter: RecursiveCharacterTextSplitter,
    embedding_space: EmbeddingSpace,
) -> list[PreparedChunk]:
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise KnowledgeIngestionError(f"Failed to read markdown file {source}: {exc}") from exc

    cleaned = raw_text.strip()
    if not cleaned:
        return []

    chunks: list[PreparedChunk] = []
    chunk_index = 0
    for piece in splitter.split_text(cleaned):
        chunk_text = piece.strip()
        if not chunk_text:
            continue
        content_hash = compute_content_hash(
            source=source,
            page=None,
            chunk_index=chunk_index,
            content=chunk_text,
        )
        chunks.append(
            PreparedChunk(
                content_hash=content_hash,
                content=chunk_text,
                chunk_metadata=_build_chunk_metadata(
                    source=source,
                    page=None,
                    category=category,
                    chunk_index=chunk_index,
                    embedding_space=embedding_space,
                ),
            )
        )
        chunk_index += 1
    return chunks


def _split_pdf_file(
    file_path: Path,
    *,
    source: str,
    category: str,
    splitter: RecursiveCharacterTextSplitter,
    embedding_space: EmbeddingSpace,
) -> list[PreparedChunk]:
    try:
        reader = PdfReader(str(file_path))
        extracted_pages: list[tuple[int, str]] = [
            (page_number, (page.extract_text() or "").strip())
            for page_number, page in enumerate(reader.pages, start=1)
        ]
    except Exception as exc:
        raise KnowledgeIngestionError(f"Failed to read PDF file {source}: {exc}") from exc

    chunks: list[PreparedChunk] = []
    chunk_index = 0
    for page_number, page_text in extracted_pages:
        if not page_text:
            continue
        for piece in splitter.split_text(page_text):
            chunk_text = piece.strip()
            if not chunk_text:
                continue
            content_hash = compute_content_hash(
                source=source,
                page=page_number,
                chunk_index=chunk_index,
                content=chunk_text,
            )
            chunks.append(
                PreparedChunk(
                    content_hash=content_hash,
                    content=chunk_text,
                    chunk_metadata=_build_chunk_metadata(
                        source=source,
                        page=page_number,
                        category=category,
                        chunk_index=chunk_index,
                        embedding_space=embedding_space,
                    ),
                )
            )
            chunk_index += 1
    if not chunks:
        raise KnowledgeIngestionError(
            f"PDF file {source} produced zero extractable text chunks; "
            "scanned or image-only PDFs are not supported."
        )
    return chunks


def load_and_split_documents(
    knowledge_base_dir: Path,
    *,
    embedding_space: EmbeddingSpace,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[int, list[PreparedChunk]]:
    """Load supported ``.md`` and ``.pdf`` documents and split them into deterministic chunks."""
    _validate_chunking_params(chunk_size, chunk_overlap)
    discovered = _discover_source_files(knowledge_base_dir)
    if not discovered:
        raise KnowledgeIngestionError(
            f"No supported knowledge base files (.md, .pdf) found in {knowledge_base_dir}"
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    prepared: list[PreparedChunk] = []
    for file_path, source in discovered:
        category = infer_category(Path(source))
        suffix = file_path.suffix.lower()
        if suffix == ".md":
            prepared.extend(
                _split_markdown_file(
                    file_path,
                    source=source,
                    category=category,
                    splitter=splitter,
                    embedding_space=embedding_space,
                )
            )
        elif suffix == ".pdf":
            prepared.extend(
                _split_pdf_file(
                    file_path,
                    source=source,
                    category=category,
                    splitter=splitter,
                    embedding_space=embedding_space,
                )
            )

    if not prepared:
        raise KnowledgeIngestionError(
            f"Knowledge base in {knowledge_base_dir} produced zero non-empty text chunks."
        )

    return len(discovered), prepared


def _validate_embedding_vectors(
    vectors: object,
    *,
    expected_count: int,
    expected_dim: int,
) -> list[list[float]]:
    if isinstance(vectors, str | bytes | bytearray) or not isinstance(vectors, Sequence):
        raise KnowledgeIngestionError("Embeddings model returned a non-sequence response.")
    if len(vectors) != expected_count:
        raise KnowledgeIngestionError(
            f"Embeddings model returned {len(vectors)} vectors; expected {expected_count}."
        )

    validated: list[list[float]] = []
    for vector in vectors:
        if isinstance(vector, str | bytes | bytearray) or not isinstance(vector, Sequence):
            raise KnowledgeIngestionError("Embeddings model returned a non-sequence vector entry.")
        if len(vector) != expected_dim:
            raise KnowledgeIngestionError(
                f"Embeddings model returned a {len(vector)}-dimensional vector; "
                f"expected {expected_dim}."
            )
        coords: list[float] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise KnowledgeIngestionError(
                    "Embeddings model returned a non-numeric embedding coordinate."
                )
            numeric = float(value)
            if not math.isfinite(numeric):
                raise KnowledgeIngestionError(
                    "Embeddings model returned a non-finite embedding coordinate."
                )
            coords.append(numeric)
        validated.append(coords)
    return validated


class KnowledgeIngestionService:
    """HTTP-agnostic service orchestrating idempotent knowledge-base ingestion."""

    def __init__(
        self,
        repository: KnowledgeRepository,
        embeddings_model: Embeddings | None = None,
        app_settings: Settings | None = None,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
        max_conflict_retries: int = DEFAULT_MAX_CONFLICT_RETRIES,
    ) -> None:
        _validate_chunking_params(chunk_size, chunk_overlap)
        _validate_positive_int("batch_size", batch_size)
        _validate_non_negative_int("max_conflict_retries", max_conflict_retries)
        self._repository = repository
        self._embeddings_model = embeddings_model
        self._settings = app_settings
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._batch_size = batch_size
        self._max_conflict_retries = max_conflict_retries

    def _embed_chunks(
        self,
        chunks: Sequence[PreparedChunk],
        *,
        cfg: Settings,
        active_space: EmbeddingSpace,
        model: Embeddings | None,
    ) -> tuple[list[ChunkRecord], Embeddings | None]:
        if not chunks:
            return [], model

        resolved_model = (
            model
            if model is not None
            else (
                self._embeddings_model
                if self._embeddings_model is not None
                else get_embeddings_model(app_settings=cfg)
            )
        )
        records: list[ChunkRecord] = []
        for start in range(0, len(chunks), self._batch_size):
            batch = chunks[start : start + self._batch_size]
            raw_vectors = resolved_model.embed_documents([chunk.content for chunk in batch])
            vectors = _validate_embedding_vectors(
                raw_vectors,
                expected_count=len(batch),
                expected_dim=active_space.dim,
            )
            for chunk, vector in zip(batch, vectors, strict=True):
                records.append(
                    ChunkRecord(
                        content_hash=chunk.content_hash,
                        content=chunk.content,
                        chunk_metadata=dict(chunk.chunk_metadata),
                        embedding=vector,
                    )
                )
        return records, resolved_model

    def _load_prepared_chunks(
        self,
        knowledge_base_dir: Path,
        *,
        embedding_space: EmbeddingSpace,
    ) -> tuple[int, list[PreparedChunk]]:
        files_scanned, raw_chunks = load_and_split_documents(
            knowledge_base_dir,
            embedding_space=embedding_space,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
        )
        seen_hashes: set[str] = set()
        prepared_chunks: list[PreparedChunk] = []
        for chunk in raw_chunks:
            if chunk.content_hash not in seen_hashes:
                seen_hashes.add(chunk.content_hash)
                prepared_chunks.append(chunk)
        return files_scanned, prepared_chunks

    def ingest(
        self,
        knowledge_base_dir: Path = DEFAULT_KNOWLEDGE_BASE_DIR,
        *,
        reindex: bool = False,
    ) -> IngestionSummary:
        """Load, diff, embed, and atomically synchronize knowledge-base chunks."""
        cfg = self._settings if self._settings is not None else settings
        active_space = resolve_embedding_space(cfg)

        if reindex:
            files_scanned, prepared_chunks = self._load_prepared_chunks(
                knowledge_base_dir,
                embedding_space=active_space,
            )
            records, _ = self._embed_chunks(
                prepared_chunks,
                cfg=cfg,
                active_space=active_space,
                model=None,
            )
            write_stats = self._repository.apply_changes(
                expected_space=active_space,
                new_chunks=records,
                stale_hashes=(),
                reindex=True,
            )
            return IngestionSummary(
                files_scanned=files_scanned,
                total_chunks=len(prepared_chunks),
                inserted_chunks=write_stats.inserted,
                skipped_chunks=0,
                deleted_chunks=write_stats.deleted,
                reindexed=True,
                embedding_space=active_space,
            )

        embedded_by_hash: dict[str, ChunkRecord] = {}
        resolved_model: Embeddings | None = None

        for attempt in range(self._max_conflict_retries + 1):
            files_scanned, prepared_chunks = self._load_prepared_chunks(
                knowledge_base_dir,
                embedding_space=active_space,
            )
            current_hashes = {chunk.content_hash for chunk in prepared_chunks}

            state = self._repository.get_ingestion_state()
            validate_embedding_space(state, active_space)

            missing_chunks = [
                chunk
                for chunk in prepared_chunks
                if chunk.content_hash not in state.existing_hashes
            ]
            chunks_to_embed = [
                chunk for chunk in missing_chunks if chunk.content_hash not in embedded_by_hash
            ]
            new_records, resolved_model = self._embed_chunks(
                chunks_to_embed,
                cfg=cfg,
                active_space=active_space,
                model=resolved_model,
            )
            for record in new_records:
                embedded_by_hash[record.content_hash] = record

            records_to_insert = [embedded_by_hash[chunk.content_hash] for chunk in missing_chunks]
            stale_hashes = set(state.existing_hashes - current_hashes)

            try:
                write_stats = self._repository.apply_changes(
                    expected_space=active_space,
                    new_chunks=records_to_insert,
                    stale_hashes=stale_hashes,
                    reindex=False,
                    expected_existing_hashes=state.existing_hashes,
                )
            except StaleIngestionSnapshotError:
                if attempt >= self._max_conflict_retries:
                    raise
                continue

            return IngestionSummary(
                files_scanned=files_scanned,
                total_chunks=len(prepared_chunks),
                inserted_chunks=write_stats.inserted,
                skipped_chunks=len(prepared_chunks) - len(missing_chunks),
                deleted_chunks=write_stats.deleted,
                reindexed=False,
                embedding_space=active_space,
            )

        raise StaleIngestionSnapshotError(
            "Knowledge ingestion failed after exhausting concurrent snapshot retries."
        )
