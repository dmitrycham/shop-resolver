import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import BigInteger, bindparam, delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.db.models import DocumentChunk
from app.db.session import SessionLocal

__all__ = [
    "DEFAULT_TOP_K",
    "ChunkRecord",
    "EmbeddingSpace",
    "EmbeddingSpaceMismatchError",
    "KnowledgeIngestionState",
    "KnowledgeRepository",
    "KnowledgeWriteStats",
    "RetrievedChunk",
    "StaleIngestionSnapshotError",
    "validate_embedding_space",
]

DEFAULT_TOP_K = 4
_DB_BATCH_SIZE = 500
# Transaction-scoped PostgreSQL advisory lock key serializing document_chunks writes.
_INGESTION_LOCK_KEY = 6_004_555_471_256_422_145


@dataclass(frozen=True)
class EmbeddingSpace:
    """Identity of the embedding vector space stored in ``document_chunks``."""

    provider: str
    model: str
    dim: int

    def format_label(self) -> str:
        """Return a concise human-readable label for diagnostics."""
        return f"provider={self.provider!r}, model={self.model!r}, dim={self.dim}"


@dataclass(frozen=True)
class ChunkRecord:
    """Embedded chunk payload ready to be persisted to ``document_chunks``."""

    content_hash: str
    content: str
    chunk_metadata: dict[str, Any]
    embedding: list[float]


@dataclass(frozen=True)
class KnowledgeIngestionState:
    """Snapshot of currently stored chunk hashes and embedding spaces."""

    existing_hashes: frozenset[str]
    stored_spaces: frozenset[EmbeddingSpace]
    has_untagged_rows: bool
    total_chunks: int


@dataclass(frozen=True)
class KnowledgeWriteStats:
    """Row counts reported after applying a transactional ingestion update."""

    inserted: int
    deleted: int


@dataclass(frozen=True)
class RetrievedChunk:
    """Knowledge-base chunk returned by pgvector cosine similarity search."""

    chunk_id: int
    content_hash: str
    content: str
    chunk_metadata: dict[str, Any]
    distance: float
    similarity: float


class EmbeddingSpaceMismatchError(RuntimeError):
    """Raised when stored embeddings do not match the configured embedding space."""


class StaleIngestionSnapshotError(RuntimeError):
    """Raised when ``document_chunks`` changed concurrently before committing a sync."""


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    return top_k


def _validate_similarity_threshold(similarity_threshold: float) -> float:
    if isinstance(similarity_threshold, bool) or not isinstance(similarity_threshold, int | float):
        raise ValueError("similarity_threshold must be a finite number between 0.0 and 1.0.")
    threshold = float(similarity_threshold)
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError("similarity_threshold must be a finite number between 0.0 and 1.0.")
    return threshold


def _validate_query_embedding(
    query_embedding: Sequence[float],
    *,
    expected_dim: int | None = None,
) -> list[float]:
    if isinstance(query_embedding, str | bytes | bytearray) or not isinstance(
        query_embedding, Sequence
    ):
        raise ValueError("query_embedding must be a non-empty sequence of finite numbers.")
    if len(query_embedding) == 0:
        raise ValueError("query_embedding must not be empty.")
    if expected_dim is not None and len(query_embedding) != expected_dim:
        raise ValueError(
            f"query_embedding has {len(query_embedding)} dimensions; expected {expected_dim}."
        )

    validated: list[float] = []
    for coord in query_embedding:
        if isinstance(coord, bool) or not isinstance(coord, int | float):
            raise ValueError("query_embedding coordinates must be finite numbers.")
        numeric = float(coord)
        if not math.isfinite(numeric):
            raise ValueError("query_embedding coordinates must be finite numbers.")
        validated.append(numeric)

    if not any(coord != 0.0 for coord in validated):
        raise ValueError("query_embedding must not be an all-zero vector.")
    return validated


def _parse_embedding_space(metadata: object) -> EmbeddingSpace | None:
    if not isinstance(metadata, Mapping):
        return None
    provider = metadata.get("embedding_provider")
    model = metadata.get("embedding_model")
    dim = metadata.get("embedding_dim")
    if not isinstance(provider, str) or not provider.strip():
        return None
    if not isinstance(model, str) or not model.strip():
        return None
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        return None
    return EmbeddingSpace(
        provider=provider.strip(),
        model=model.strip(),
        dim=dim,
    )


def validate_embedding_space(
    state: KnowledgeIngestionState,
    expected: EmbeddingSpace,
) -> None:
    """Ensure existing rows in ``document_chunks`` belong to ``expected`` embedding space."""
    if state.total_chunks == 0:
        return

    if not state.has_untagged_rows and state.stored_spaces == {expected}:
        return

    details: list[str] = []
    if state.has_untagged_rows:
        details.append(
            "existing document_chunks rows are missing valid embedding identity metadata "
            "(embedding_provider, embedding_model, embedding_dim)"
        )
    if state.stored_spaces:
        sorted_spaces = sorted(
            state.stored_spaces,
            key=lambda space: (space.provider, space.model, space.dim),
        )
        stored_text = "; ".join(space.format_label() for space in sorted_spaces)
        details.append(f"stored embedding space(s): [{stored_text}]")

    dim_mismatch = any(space.dim != expected.dim for space in state.stored_spaces)
    migration_hint = (
        " Because embedding_dim differs, also ensure EMBEDDING_DIM and an Alembic migration "
        "for document_chunks.embedding match before reindexing."
        if dim_mismatch
        else ""
    )

    raise EmbeddingSpaceMismatchError(
        "Embedding space mismatch detected: "
        + "; ".join(details)
        + f". Configured embedding space: [{expected.format_label()}]. "
        "Re-run with --reindex to rebuild document_chunks cleanly." + migration_hint
    )


class KnowledgeRepository:
    """Data access layer for ``document_chunks`` ingestion, sync, and similarity search."""

    def __init__(self, session_factory: Callable[[], Session] = SessionLocal) -> None:
        self._session_factory = session_factory

    def _read_embedding_space_state(self, session: Session) -> KnowledgeIngestionState:
        rows = session.execute(
            select(
                DocumentChunk.chunk_metadata["embedding_provider"],
                DocumentChunk.chunk_metadata["embedding_model"],
                DocumentChunk.chunk_metadata["embedding_dim"],
            ).distinct()
        ).all()
        stored_spaces: set[EmbeddingSpace] = set()
        has_untagged_rows = False

        for provider, model, dim in rows:
            parsed_space = _parse_embedding_space(
                {
                    "embedding_provider": provider,
                    "embedding_model": model,
                    "embedding_dim": dim,
                }
            )
            if parsed_space is None:
                has_untagged_rows = True
            else:
                stored_spaces.add(parsed_space)

        return KnowledgeIngestionState(
            existing_hashes=frozenset(),
            stored_spaces=frozenset(stored_spaces),
            has_untagged_rows=has_untagged_rows,
            total_chunks=len(rows),
        )

    def _read_ingestion_state(self, session: Session) -> KnowledgeIngestionState:
        rows = session.execute(
            select(DocumentChunk.content_hash, DocumentChunk.chunk_metadata)
        ).all()
        existing_hashes: set[str] = set()
        stored_spaces: set[EmbeddingSpace] = set()
        has_untagged_rows = False

        for content_hash, chunk_metadata in rows:
            existing_hashes.add(str(content_hash))
            parsed_space = _parse_embedding_space(chunk_metadata)
            if parsed_space is None:
                has_untagged_rows = True
            else:
                stored_spaces.add(parsed_space)

        return KnowledgeIngestionState(
            existing_hashes=frozenset(existing_hashes),
            stored_spaces=frozenset(stored_spaces),
            has_untagged_rows=has_untagged_rows,
            total_chunks=len(rows),
        )

    def get_ingestion_state(self) -> KnowledgeIngestionState:
        """Inspect currently stored chunk hashes and embedding-space metadata."""
        with self._session_factory() as session:
            return self._read_ingestion_state(session)

    def _insert_chunks(self, session: Session, chunks: Sequence[ChunkRecord]) -> int:
        if not chunks:
            return 0
        inserted = 0
        for start in range(0, len(chunks), _DB_BATCH_SIZE):
            batch = chunks[start : start + _DB_BATCH_SIZE]
            values = [
                {
                    "content_hash": chunk.content_hash,
                    "content": chunk.content,
                    "chunk_metadata": chunk.chunk_metadata,
                    "embedding": chunk.embedding,
                }
                for chunk in batch
            ]
            stmt = (
                pg_insert(DocumentChunk)
                .values(values)
                .on_conflict_do_nothing(index_elements=["content_hash"])
                .returning(DocumentChunk.id)
            )
            inserted += len(session.execute(stmt).all())
        return inserted

    def _delete_hashes(self, session: Session, stale_hashes: Collection[str]) -> int:
        if not stale_hashes:
            return 0
        ordered_hashes = sorted(set(stale_hashes))
        deleted = 0
        for start in range(0, len(ordered_hashes), _DB_BATCH_SIZE):
            batch = ordered_hashes[start : start + _DB_BATCH_SIZE]
            result = session.execute(
                delete(DocumentChunk).where(DocumentChunk.content_hash.in_(batch))
            )
            rowcount = getattr(result, "rowcount", 0)
            deleted += int(rowcount) if rowcount is not None and rowcount > 0 else 0
        return deleted

    def _acquire_ingestion_lock(self, session: Session) -> None:
        """Serialize concurrent ingestion write transactions in PostgreSQL."""
        session.execute(
            select(
                func.pg_advisory_xact_lock(
                    bindparam("lock_key", _INGESTION_LOCK_KEY, type_=BigInteger)
                )
            )
        )

    def apply_changes(
        self,
        *,
        expected_space: EmbeddingSpace,
        new_chunks: Sequence[ChunkRecord],
        stale_hashes: Collection[str],
        reindex: bool,
        expected_existing_hashes: Collection[str] | None = None,
    ) -> KnowledgeWriteStats:
        """Atomically insert new chunks and prune stale rows (or replace all on reindex)."""
        expected_hashes: frozenset[str] | None = None
        if not reindex:
            if expected_existing_hashes is None:
                raise ValueError("expected_existing_hashes is required when reindex is False.")
            expected_hashes = frozenset(expected_existing_hashes)

        with self._session_factory() as session:
            try:
                self._acquire_ingestion_lock(session)
                if reindex:
                    delete_result = session.execute(delete(DocumentChunk))
                    rowcount = getattr(delete_result, "rowcount", 0)
                    deleted = int(rowcount) if rowcount is not None and rowcount > 0 else 0
                    inserted = self._insert_chunks(session, new_chunks)
                else:
                    current_state = self._read_ingestion_state(session)
                    validate_embedding_space(current_state, expected_space)
                    if current_state.existing_hashes != expected_hashes:
                        raise StaleIngestionSnapshotError(
                            "document_chunks changed concurrently after the ingestion snapshot "
                            "was read; recompute the diff and retry."
                        )
                    inserted = self._insert_chunks(session, new_chunks)
                    deleted = self._delete_hashes(session, stale_hashes)
                session.commit()
            except Exception:
                session.rollback()
                raise
            return KnowledgeWriteStats(inserted=inserted, deleted=deleted)

    def search_similar(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float,
        expected_space: EmbeddingSpace | None = None,
    ) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks whose cosine similarity meets ``similarity_threshold``."""
        validated_top_k = _validate_top_k(top_k)
        threshold = _validate_similarity_threshold(similarity_threshold)
        validated_vector = _validate_query_embedding(
            query_embedding,
            expected_dim=expected_space.dim if expected_space is not None else None,
        )

        with self._session_factory() as session:
            if expected_space is not None:
                space_state = self._read_embedding_space_state(session)
                if space_state.total_chunks == 0:
                    return []
                validate_embedding_space(space_state, expected_space)

            max_distance = 1.0 - threshold
            distance_expr = DocumentChunk.embedding.cosine_distance(validated_vector)
            stmt = (
                select(
                    DocumentChunk.id,
                    DocumentChunk.content_hash,
                    DocumentChunk.content,
                    DocumentChunk.chunk_metadata,
                    distance_expr.label("distance"),
                )
                .where(distance_expr <= max_distance)
                .order_by(distance_expr.asc())
                .limit(validated_top_k)
            )
            rows = session.execute(stmt).all()

        results: list[RetrievedChunk] = []
        for chunk_id, content_hash, content, chunk_metadata, distance in rows:
            if (
                distance is None
                or isinstance(distance, bool)
                or not isinstance(distance, int | float)
            ):
                continue
            distance_value = float(distance)
            if not math.isfinite(distance_value) or distance_value > max_distance:
                continue
            similarity = max(-1.0, min(1.0, 1.0 - distance_value))
            metadata_copy = dict(chunk_metadata) if isinstance(chunk_metadata, Mapping) else {}
            results.append(
                RetrievedChunk(
                    chunk_id=int(chunk_id),
                    content_hash=str(content_hash),
                    content=str(content),
                    chunk_metadata=metadata_copy,
                    distance=distance_value,
                    similarity=similarity,
                )
            )
        return results
