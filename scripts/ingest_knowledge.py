import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if __name__ == "__main__":
    _REPO_ROOT = str(Path(__file__).resolve().parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from app.ai.llm import LLMConfigurationError  # noqa: E402
from app.db.session import DatabaseConfigurationError  # noqa: E402
from app.repositories.knowledge import (  # noqa: E402
    EmbeddingSpaceMismatchError,
    KnowledgeRepository,
    StaleIngestionSnapshotError,
)
from app.services.knowledge_ingestion import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBED_BATCH_SIZE,
    DEFAULT_KNOWLEDGE_BASE_DIR,
    KnowledgeIngestionError,
    KnowledgeIngestionService,
)

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for knowledge-base ingestion."""
    parser = argparse.ArgumentParser(
        description=(
            "Ingest Shop Resolver Electronics knowledge-base documents into pgvector "
            "with deterministic content hashing and stale-chunk pruning."
        )
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_KNOWLEDGE_BASE_DIR,
        help=(
            "Directory containing the complete .md and .pdf knowledge-base corpus "
            "(sync prunes stored chunks absent from this directory, even without --reindex)."
        ),
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        default=False,
        help="Re-embed all chunks and atomically replace all rows in document_chunks.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Maximum characters per chunk (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Character overlap between consecutive chunks (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_EMBED_BATCH_SIZE,
        help=f"Chunks per embedding API batch (default: {DEFAULT_EMBED_BATCH_SIZE}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the knowledge-base ingestion CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        service = KnowledgeIngestionService(
            repository=KnowledgeRepository(),
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            batch_size=args.batch_size,
        )
        summary = service.ingest(args.source_dir, reindex=args.reindex)
    except (
        KnowledgeIngestionError,
        EmbeddingSpaceMismatchError,
        StaleIngestionSnapshotError,
        LLMConfigurationError,
        DatabaseConfigurationError,
    ) as exc:
        print(f"Knowledge ingestion failed: {exc}", file=sys.stderr)
        return 1

    mode = "reindex" if summary.reindexed else "sync"
    space = summary.embedding_space
    print(
        f"Knowledge ingestion complete ({mode}): "
        f"files={summary.files_scanned}, "
        f"total_chunks={summary.total_chunks}, "
        f"inserted={summary.inserted_chunks}, "
        f"skipped={summary.skipped_chunks}, "
        f"deleted={summary.deleted_chunks}, "
        f"embedding={space.provider}/{space.model} (dim={space.dim})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
