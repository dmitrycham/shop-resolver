import ast
import re
import shutil
from collections import deque
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any, Literal, cast
from unittest.mock import MagicMock

import pytest
from langchain_core.embeddings import Embeddings
from pypdf import PdfReader, PdfWriter
from sqlalchemy.dialects import postgresql

from app.ai.llm import LLMConfigurationError
from app.core.config import Settings
from app.db.session import DatabaseConfigurationError
from app.repositories.knowledge import (
    ChunkRecord,
    EmbeddingSpace,
    EmbeddingSpaceMismatchError,
    KnowledgeIngestionState,
    KnowledgeRepository,
    KnowledgeWriteStats,
    StaleIngestionSnapshotError,
    validate_embedding_space,
)
from app.services import knowledge_ingestion as ingestion_module
from app.services.knowledge_ingestion import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBED_BATCH_SIZE,
    DEFAULT_KNOWLEDGE_BASE_DIR,
    IngestionSummary,
    KnowledgeIngestionError,
    KnowledgeIngestionService,
    compute_content_hash,
    infer_category,
    load_and_split_documents,
    resolve_embedding_space,
)
from scripts import ingest_knowledge as cli_module

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_KB_DIR = REPO_ROOT / "data" / "knowledge_base"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

EXPECTED_SAMPLE_FILES = {
    "returns_policy.md",
    "shipping_policy.md",
    "warranty_policy.md",
    "payment_and_faq.md",
    "manual_aerosound_pulse_anc.md",
    "manual_novabook_pro_14.md",
    "manual_voltcore_powerbank_20k.pdf",
}


def _make_settings(
    *,
    llm_provider: Literal["openai", "gemini"] = "openai",
    openai_embedding_model: str = "text-embedding-3-small",
    gemini_embedding_model: str = "gemini-embedding-2-preview",
    embedding_dim: int = 4,
) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider=llm_provider,
        openai_embedding_model=openai_embedding_model,
        gemini_embedding_model=gemini_embedding_model,
        embedding_dim=embedding_dim,
    )


class RecordingFakeEmbeddings(Embeddings):
    """Offline deterministic embeddings model that records batch calls."""

    def __init__(
        self,
        dim: int = 4,
        *,
        error: Exception | None = None,
        override_response: Any = None,
    ) -> None:
        self.dim = dim
        self.error = error
        self.override_response = override_response
        self.batches: list[list[str]] = []

    @property
    def call_count(self) -> int:
        return len(self.batches)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        if self.error is not None:
            raise self.error
        if self.override_response is not None:
            return cast(list[list[float]], self.override_response)
        vectors: list[list[float]] = []
        for idx, text in enumerate(texts):
            seed = float((len(text) + idx) % 97) / 100.0
            vectors.append([seed + (0.01 * d) for d in range(self.dim)])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class FakeKnowledgeRepository(KnowledgeRepository):
    """In-memory repository mirroring KnowledgeRepository semantics for service tests."""

    def __init__(
        self,
        initial_records: Sequence[ChunkRecord] = (),
        *,
        before_apply_hooks: Sequence[Callable[["FakeKnowledgeRepository"], None]] = (),
    ) -> None:
        self.rows: dict[str, ChunkRecord] = {
            record.content_hash: record for record in initial_records
        }
        self.apply_calls: int = 0
        self._before_apply_hooks: deque[Callable[[FakeKnowledgeRepository], None]] = deque(
            before_apply_hooks
        )

    def get_ingestion_state(self) -> KnowledgeIngestionState:
        stored_spaces: set[EmbeddingSpace] = set()
        has_untagged = False
        for record in self.rows.values():
            meta = record.chunk_metadata
            provider = meta.get("embedding_provider")
            model = meta.get("embedding_model")
            dim = meta.get("embedding_dim")
            if (
                isinstance(provider, str)
                and provider.strip()
                and isinstance(model, str)
                and model.strip()
                and not isinstance(dim, bool)
                and isinstance(dim, int)
                and dim > 0
            ):
                stored_spaces.add(
                    EmbeddingSpace(provider=provider.strip(), model=model.strip(), dim=dim)
                )
            else:
                has_untagged = True

        return KnowledgeIngestionState(
            existing_hashes=frozenset(self.rows.keys()),
            stored_spaces=frozenset(stored_spaces),
            has_untagged_rows=has_untagged,
            total_chunks=len(self.rows),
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
        if not reindex and expected_existing_hashes is None:
            raise ValueError("expected_existing_hashes is required when reindex is False.")

        self.apply_calls += 1
        if self._before_apply_hooks:
            hook = self._before_apply_hooks.popleft()
            hook(self)

        if reindex:
            deleted = len(self.rows)
            self.rows.clear()
            inserted = 0
            for chunk in new_chunks:
                if chunk.content_hash not in self.rows:
                    self.rows[chunk.content_hash] = chunk
                    inserted += 1
            return KnowledgeWriteStats(inserted=inserted, deleted=deleted)

        current_state = self.get_ingestion_state()
        validate_embedding_space(current_state, expected_space)
        assert expected_existing_hashes is not None
        if current_state.existing_hashes != frozenset(expected_existing_hashes):
            raise StaleIngestionSnapshotError(
                "document_chunks changed concurrently after the ingestion snapshot was read."
            )

        inserted = 0
        for chunk in new_chunks:
            if chunk.content_hash not in self.rows:
                self.rows[chunk.content_hash] = chunk
                inserted += 1
        deleted = 0
        for stale_hash in set(stale_hashes):
            if stale_hash in self.rows:
                del self.rows[stale_hash]
                deleted += 1
        return KnowledgeWriteStats(inserted=inserted, deleted=deleted)


def _make_mock_session(
    *,
    execute_side_effect: Sequence[Any] | Exception | None = None,
) -> tuple[MagicMock, list[Any]]:
    """Build a context-manager MagicMock SQLAlchemy session that records statements."""
    session = MagicMock()
    session.__enter__.return_value = session
    session.__exit__.return_value = False
    executed_statements: list[Any] = []

    if isinstance(execute_side_effect, Exception):
        err = execute_side_effect

        def _failing_execute(stmt: Any) -> Any:
            executed_statements.append(stmt)
            raise err

        session.execute.side_effect = _failing_execute
    elif execute_side_effect is not None:
        responses = iter(execute_side_effect)

        def _recording_execute(stmt: Any) -> Any:
            executed_statements.append(stmt)
            return next(responses)

        session.execute.side_effect = _recording_execute
    else:

        def _default_execute(stmt: Any) -> Any:
            executed_statements.append(stmt)
            return MagicMock()

        session.execute.side_effect = _default_execute

    return session, executed_statements


# ---------------------------------------------------------------------------
# 1. Sample Knowledge Base Integrity
# ---------------------------------------------------------------------------


def test_sample_knowledge_base_directory_inventory() -> None:
    assert SAMPLE_KB_DIR.is_dir()
    assert not (SAMPLE_KB_DIR / ".gitkeep").exists()

    filenames = {path.name for path in SAMPLE_KB_DIR.iterdir() if path.is_file()}
    assert filenames == EXPECTED_SAMPLE_FILES

    md_files = [name for name in filenames if name.endswith(".md")]
    pdf_files = [name for name in filenames if name.endswith(".pdf")]
    assert len(md_files) == 6
    assert len(pdf_files) == 1

    categories = {infer_category(Path(name)) for name in filenames}
    assert categories == {"returns", "shipping", "warranty", "faq", "manual"}


def test_sample_pdf_extracts_three_pages_with_expected_content() -> None:
    pdf_path = SAMPLE_KB_DIR / "manual_voltcore_powerbank_20k.pdf"
    reader = PdfReader(str(pdf_path))

    assert len(reader.pages) == 3

    page_1 = reader.pages[0].extract_text() or ""
    page_2 = reader.pages[1].extract_text() or ""
    page_3 = reader.pages[2].extract_text() or ""

    assert "VoltCore 20K PD100" in page_1
    assert "SR-ACC-301" in page_1
    assert "74 Wh" in page_1
    assert "100W" in page_1

    assert "Low-Current Mode" in page_2
    assert "Pass-Through Charging" in page_2
    assert "1.8 hours" in page_2

    assert "FAA" in page_3
    assert "TSA" in page_3
    assert "carry-on" in page_3
    assert "18-Month Limited Warranty" in page_3


def test_load_and_split_sample_knowledge_base_produces_valid_chunks() -> None:
    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=1536)
    files_scanned, chunks = load_and_split_documents(SAMPLE_KB_DIR, embedding_space=space)

    assert files_scanned == 7
    assert len(chunks) >= 7

    sources_seen = {chunk.chunk_metadata["source"] for chunk in chunks}
    assert sources_seen == EXPECTED_SAMPLE_FILES

    hashes = [chunk.content_hash for chunk in chunks]
    assert len(hashes) == len(set(hashes)), "All sample KB chunks must have unique hashes"
    assert all(HEX64_RE.match(h) for h in hashes)

    per_source_indices: dict[str, list[int]] = {}
    pdf_pages: set[int] = set()

    for chunk in chunks:
        assert chunk.content.strip() != ""
        meta = chunk.chunk_metadata
        assert meta["embedding_provider"] == "openai"
        assert meta["embedding_model"] == "text-embedding-3-small"
        assert meta["embedding_dim"] == 1536
        assert meta["category"] in {"returns", "shipping", "warranty", "faq", "manual"}

        source = meta["source"]
        per_source_indices.setdefault(source, []).append(meta["chunk_index"])

        if source.endswith(".md"):
            assert meta["page"] is None
        else:
            page = meta["page"]
            assert isinstance(page, int) and not isinstance(page, bool)
            assert 1 <= page <= 3
            pdf_pages.add(page)

    assert pdf_pages == {1, 2, 3}
    for source, indices in per_source_indices.items():
        assert indices == list(range(len(indices))), f"Non-sequential chunk_index for {source}"


def test_sample_aerosound_manual_has_unambiguous_multipoint_pairing_controls() -> None:
    manual_text = (SAMPLE_KB_DIR / "manual_aerosound_pulse_anc.md").read_text(encoding="utf-8")

    assert "Double press: Activate device voice assistant." in manual_text
    assert "Triple press (while powered on): Enter Bluetooth multipoint pairing mode" in manual_text
    assert "Triple-press the Power button" in manual_text
    assert "Double-press the Power button" not in manual_text


# ---------------------------------------------------------------------------
# 2. Hashing, Chunking & Validation
# ---------------------------------------------------------------------------


def test_compute_content_hash_is_deterministic_and_sensitive_to_all_fields() -> None:
    baseline = compute_content_hash(
        source="returns_policy.md",
        page=None,
        chunk_index=0,
        content="30-day return window for unopened items.",
    )
    again = compute_content_hash(
        source="returns_policy.md",
        page=None,
        chunk_index=0,
        content="30-day return window for unopened items.",
    )
    assert baseline == again
    assert HEX64_RE.match(baseline)

    diff_source = compute_content_hash(
        source="shipping_policy.md",
        page=None,
        chunk_index=0,
        content="30-day return window for unopened items.",
    )
    diff_page = compute_content_hash(
        source="returns_policy.md",
        page=1,
        chunk_index=0,
        content="30-day return window for unopened items.",
    )
    diff_chunk_index = compute_content_hash(
        source="returns_policy.md",
        page=None,
        chunk_index=1,
        content="30-day return window for unopened items.",
    )
    diff_content = compute_content_hash(
        source="returns_policy.md",
        page=None,
        chunk_index=0,
        content="14-day return window for opened laptops.",
    )

    assert len({baseline, diff_source, diff_page, diff_chunk_index, diff_content}) == 5


@pytest.mark.parametrize(
    ("relative_path", "expected_category"),
    [
        ("returns_policy.md", "returns"),
        ("shipping_policy.md", "shipping"),
        ("warranty_policy.md", "warranty"),
        ("payment_and_faq.md", "faq"),
        ("store_FAQ_guide.md", "faq"),
        ("manual_voltcore_powerbank_20k.pdf", "manual"),
        ("nested/sub/release_notes.md", "general"),
    ],
)
def test_infer_category_maps_known_and_unknown_filenames(
    relative_path: str,
    expected_category: str,
) -> None:
    assert infer_category(Path(relative_path)) == expected_category


def test_resolve_embedding_space_supports_openai_and_gemini_and_rejects_invalid() -> None:
    openai_space = resolve_embedding_space(
        _make_settings(
            llm_provider="openai",
            openai_embedding_model="text-embedding-3-small",
            embedding_dim=1536,
        )
    )
    assert openai_space == EmbeddingSpace(
        provider="openai",
        model="text-embedding-3-small",
        dim=1536,
    )

    gemini_space = resolve_embedding_space(
        _make_settings(
            llm_provider="gemini",
            gemini_embedding_model="gemini-embedding-2-preview",
            embedding_dim=768,
        )
    )
    assert gemini_space == EmbeddingSpace(
        provider="gemini",
        model="gemini-embedding-2-preview",
        dim=768,
    )

    blank_model_cfg = Settings.model_construct(
        llm_provider="openai",
        openai_embedding_model="   ",
        embedding_dim=4,
    )
    with pytest.raises(KnowledgeIngestionError, match="must not be empty"):
        resolve_embedding_space(blank_model_cfg)

    unsupported_provider_cfg = Settings.model_construct(
        llm_provider="anthropic",
        openai_embedding_model="text-embedding-3-small",
        embedding_dim=4,
    )
    with pytest.raises(KnowledgeIngestionError, match="Unsupported LLM provider"):
        resolve_embedding_space(unsupported_provider_cfg)


def test_load_and_split_skips_hidden_and_unsupported_files_and_scans_subdirs(
    tmp_path: Path,
) -> None:
    (tmp_path / ".hidden.md").write_text("Hidden file content", encoding="utf-8")
    hidden_dir = tmp_path / ".secret_dir"
    hidden_dir.mkdir()
    (hidden_dir / "returns_policy.md").write_text("Hidden dir content", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("Unsupported text file", encoding="utf-8")
    (tmp_path / "diagram.png").write_bytes(b"\x89PNG\r\n")

    (tmp_path / "returns_policy.md").write_text("Returns within 30 days.", encoding="utf-8")
    nested = tmp_path / "manuals"
    nested.mkdir()
    (nested / "manual_speaker.md").write_text("Speaker pairing guide.", encoding="utf-8")

    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)
    files_scanned, chunks = load_and_split_documents(tmp_path, embedding_space=space)

    assert files_scanned == 2
    assert [chunk.chunk_metadata["source"] for chunk in chunks] == [
        "manuals/manual_speaker.md",
        "returns_policy.md",
    ]


def test_load_and_split_rejects_missing_non_dir_empty_and_whitespace_only(
    tmp_path: Path,
) -> None:
    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)

    with pytest.raises(KnowledgeIngestionError, match="does not exist"):
        load_and_split_documents(tmp_path / "does_not_exist", embedding_space=space)

    single_file = tmp_path / "file.md"
    single_file.write_text("hello", encoding="utf-8")
    with pytest.raises(KnowledgeIngestionError, match="not a directory"):
        load_and_split_documents(single_file, embedding_space=space)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(KnowledgeIngestionError, match="No supported knowledge base files"):
        load_and_split_documents(empty_dir, embedding_space=space)

    unsupported_only = tmp_path / "unsupported"
    unsupported_only.mkdir()
    (unsupported_only / "readme.txt").write_text("plain text", encoding="utf-8")
    with pytest.raises(KnowledgeIngestionError, match="No supported knowledge base files"):
        load_and_split_documents(unsupported_only, embedding_space=space)

    blank_md_dir = tmp_path / "blank_md"
    blank_md_dir.mkdir()
    (blank_md_dir / "empty.md").write_text("   \n\t\n  ", encoding="utf-8")
    with pytest.raises(KnowledgeIngestionError, match="zero non-empty text chunks"):
        load_and_split_documents(blank_md_dir, embedding_space=space)


def test_load_and_split_rejects_symlink_escaping_knowledge_base_dir(tmp_path: Path) -> None:
    outside_file = tmp_path / "outside.md"
    outside_file.write_text("Secret outside content", encoding="utf-8")

    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    (kb_dir / "escape.md").symlink_to(outside_file)

    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)
    with pytest.raises(KnowledgeIngestionError, match="escapes knowledge base directory"):
        load_and_split_documents(kb_dir, embedding_space=space)


def _write_blank_pdf(path: Path, *, num_pages: int = 1) -> None:
    """Write a valid PDF file with ``num_pages`` blank (textless) pages."""
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)
    with path.open("wb") as handle:
        writer.write(handle)


def test_load_and_split_raises_on_corrupted_pdf(tmp_path: Path) -> None:
    (tmp_path / "broken_manual.pdf").write_bytes(b"not a real pdf document")
    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)

    with pytest.raises(KnowledgeIngestionError, match="Failed to read PDF file"):
        load_and_split_documents(tmp_path, embedding_space=space)


@pytest.mark.parametrize("num_pages", [0, 1, 2])
def test_load_and_split_raises_on_textless_pdf_even_when_other_files_have_text(
    tmp_path: Path,
    num_pages: int,
) -> None:
    (tmp_path / "returns_policy.md").write_text("Returns within 30 days.", encoding="utf-8")
    _write_blank_pdf(tmp_path / "manual_scanned.pdf", num_pages=num_pages)
    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)

    with pytest.raises(
        KnowledgeIngestionError,
        match=r"manual_scanned\.pdf produced zero extractable text chunks",
    ):
        load_and_split_documents(tmp_path, embedding_space=space)


def test_load_and_split_pdf_skips_blank_pages_and_preserves_page_numbers(tmp_path: Path) -> None:
    sample_reader = PdfReader(str(SAMPLE_KB_DIR / "manual_voltcore_powerbank_20k.pdf"))
    mixed_pdf = tmp_path / "manual_mixed_pages.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_page(sample_reader.pages[0])
    with mixed_pdf.open("wb") as handle:
        writer.write(handle)

    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)
    files_scanned, chunks = load_and_split_documents(tmp_path, embedding_space=space)

    assert files_scanned == 1
    assert len(chunks) >= 1
    assert all(chunk.chunk_metadata["source"] == "manual_mixed_pages.pdf" for chunk in chunks)
    assert all(chunk.chunk_metadata["page"] == 2 for chunk in chunks)
    assert [chunk.chunk_metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-10, 0),
        (100, -1),
        (100, 100),
        (100, 150),
        (True, 0),
        (100, True),
    ],
)
def test_load_and_split_validates_chunk_size_and_overlap(
    tmp_path: Path,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    (tmp_path / "policy.md").write_text("Valid content.", encoding="utf-8")
    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)

    with pytest.raises(KnowledgeIngestionError):
        load_and_split_documents(
            tmp_path,
            embedding_space=space,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


@pytest.mark.parametrize("batch_size", [0, -5, True])
def test_service_constructor_rejects_invalid_batch_size(batch_size: int) -> None:
    repo = FakeKnowledgeRepository()
    with pytest.raises(KnowledgeIngestionError, match="batch_size"):
        KnowledgeIngestionService(repository=repo, batch_size=batch_size)


@pytest.mark.parametrize("max_conflict_retries", [-1, -10, True])
def test_service_constructor_rejects_invalid_max_conflict_retries(
    max_conflict_retries: int,
) -> None:
    repo = FakeKnowledgeRepository()
    with pytest.raises(KnowledgeIngestionError, match="max_conflict_retries"):
        KnowledgeIngestionService(repository=repo, max_conflict_retries=max_conflict_retries)


def test_service_constructor_accepts_zero_max_conflict_retries() -> None:
    repo = FakeKnowledgeRepository()
    service = KnowledgeIngestionService(repository=repo, max_conflict_retries=0)
    assert isinstance(service, KnowledgeIngestionService)


# ---------------------------------------------------------------------------
# 3. Idempotent Sync, Stale Pruning & Embedding-Space Guard
# ---------------------------------------------------------------------------


def test_ingest_first_run_batches_embeddings_and_second_run_makes_zero_api_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "returns_policy.md").write_text(
        "Paragraph one about 30-day returns.\n\n"
        "Paragraph two about defective items.\n\n"
        "Paragraph three about restocking fees.\n\n"
        "Paragraph four about refund timelines.",
        encoding="utf-8",
    )
    (tmp_path / "shipping_policy.md").write_text(
        "Standard shipping takes 3 to 5 business days.\n\n"
        "Express shipping takes 2 business days.\n\n"
        "Next-day shipping arrives in 1 business day.",
        encoding="utf-8",
    )

    cfg = _make_settings(embedding_dim=4)
    repo = FakeKnowledgeRepository()
    fake_embeddings = RecordingFakeEmbeddings(dim=4)

    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=cfg,
        chunk_size=60,
        chunk_overlap=10,
        batch_size=2,
    )

    first = service.ingest(tmp_path)

    assert first.files_scanned == 2
    assert first.total_chunks >= 4
    assert first.inserted_chunks == first.total_chunks
    assert first.skipped_chunks == 0
    assert first.deleted_chunks == 0
    assert first.reindexed is False
    assert first.embedding_space == EmbeddingSpace(
        provider="openai",
        model="text-embedding-3-small",
        dim=4,
    )
    assert len(repo.rows) == first.total_chunks
    assert fake_embeddings.call_count >= 2
    assert all(1 <= len(batch) <= 2 for batch in fake_embeddings.batches)

    # Second run on unchanged files: zero embedding API calls, zero duplicates
    fake_embeddings.batches.clear()
    second = service.ingest(tmp_path)

    assert second.files_scanned == 2
    assert second.total_chunks == first.total_chunks
    assert second.inserted_chunks == 0
    assert second.skipped_chunks == first.total_chunks
    assert second.deleted_chunks == 0
    assert second.reindexed is False
    assert fake_embeddings.call_count == 0
    assert len(repo.rows) == first.total_chunks

    # Also verify get_embeddings_model is not instantiated on an idempotent no-op sync
    factory_spy = MagicMock(side_effect=AssertionError("Should not instantiate embeddings client"))
    monkeypatch.setattr(ingestion_module, "get_embeddings_model", factory_spy)
    noop_service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=None,
        app_settings=cfg,
        chunk_size=60,
        chunk_overlap=10,
        batch_size=2,
    )
    third = noop_service.ingest(tmp_path)
    assert third.inserted_chunks == 0
    assert third.skipped_chunks == first.total_chunks
    assert third.deleted_chunks == 0
    factory_spy.assert_not_called()


def test_ingest_edits_and_deletions_sync_incrementally_and_prune_stale(
    tmp_path: Path,
) -> None:
    untouched = tmp_path / "warranty_policy.md"
    edited = tmp_path / "returns_policy.md"
    deleted = tmp_path / "shipping_policy.md"

    untouched.write_text("Standard warranty lasts 12 months for accessories.", encoding="utf-8")
    edited.write_text("Original returns policy: 30-day window.", encoding="utf-8")
    deleted.write_text("Original shipping policy: free over $75.", encoding="utf-8")

    cfg = _make_settings(embedding_dim=4)
    repo = FakeKnowledgeRepository()
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=cfg,
    )

    initial = service.ingest(tmp_path)
    assert initial.inserted_chunks == 3
    untouched_hashes = {
        h for h, rec in repo.rows.items() if rec.chunk_metadata["source"] == "warranty_policy.md"
    }
    stale_expected = {
        h
        for h, rec in repo.rows.items()
        if rec.chunk_metadata["source"] in {"returns_policy.md", "shipping_policy.md"}
    }
    assert len(untouched_hashes) == 1
    assert len(stale_expected) == 2

    # Edit one document, delete another, keep warranty_policy.md untouched
    edited.write_text("Updated returns policy: 45-day holiday window.", encoding="utf-8")
    deleted.unlink()
    fake_embeddings.batches.clear()

    updated = service.ingest(tmp_path)

    assert updated.files_scanned == 2
    assert updated.total_chunks == 2
    assert updated.inserted_chunks == 1
    assert updated.skipped_chunks == 1
    assert updated.deleted_chunks == 2
    assert fake_embeddings.batches == [["Updated returns policy: 45-day holiday window."]]

    remaining_hashes = set(repo.rows.keys())
    assert untouched_hashes.issubset(remaining_hashes)
    assert remaining_hashes.isdisjoint(stale_expected)
    assert len(remaining_hashes) == 2


def test_ingest_sync_from_different_source_dir_prunes_chunks_outside_that_dir(
    tmp_path: Path,
) -> None:
    full_corpus_dir = tmp_path / "full_corpus"
    partial_dir = tmp_path / "partial_corpus"
    full_corpus_dir.mkdir()
    partial_dir.mkdir()

    (full_corpus_dir / "returns_policy.md").write_text("Returns v1.", encoding="utf-8")
    (full_corpus_dir / "shipping_policy.md").write_text("Shipping v1.", encoding="utf-8")
    (partial_dir / "returns_policy.md").write_text("Returns v2.", encoding="utf-8")

    repo = FakeKnowledgeRepository()
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=_make_settings(embedding_dim=4),
    )

    first = service.ingest(full_corpus_dir, reindex=False)
    assert first.inserted_chunks == 2

    second = service.ingest(partial_dir, reindex=False)
    assert second.files_scanned == 1
    assert second.inserted_chunks == 1
    assert second.deleted_chunks == 2
    assert {rec.chunk_metadata["source"] for rec in repo.rows.values()} == {"returns_policy.md"}
    assert {rec.content for rec in repo.rows.values()} == {"Returns v2."}


def test_ingest_retries_on_concurrent_sync_conflict_and_reuses_cached_embeddings(
    tmp_path: Path,
) -> None:
    """Two concurrent syncs starting from {A} must not merge into {A, B, C}."""
    (tmp_path / "returns_policy.md").write_text("Chunk A content.", encoding="utf-8")
    (tmp_path / "warranty_policy.md").write_text("Chunk C content.", encoding="utf-8")

    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)
    _, prepared = load_and_split_documents(tmp_path, embedding_space=space)
    chunk_a = next(c for c in prepared if c.chunk_metadata["source"] == "returns_policy.md")

    record_a = ChunkRecord(
        content_hash=chunk_a.content_hash,
        content=chunk_a.content,
        chunk_metadata=dict(chunk_a.chunk_metadata),
        embedding=[0.1, 0.2, 0.3, 0.4],
    )
    record_b = ChunkRecord(
        content_hash="b" * 64,
        content="Chunk B added by concurrent sync.",
        chunk_metadata={
            "source": "shipping_policy.md",
            "page": None,
            "category": "shipping",
            "chunk_index": 0,
            "embedding_provider": "openai",
            "embedding_model": "text-embedding-3-small",
            "embedding_dim": 4,
        },
        embedding=[0.2, 0.3, 0.4, 0.5],
    )

    def _concurrent_sync_adds_b(repo_ref: FakeKnowledgeRepository) -> None:
        repo_ref.rows[record_b.content_hash] = record_b

    repo = FakeKnowledgeRepository(
        initial_records=[record_a],
        before_apply_hooks=[_concurrent_sync_adds_b],
    )
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=_make_settings(embedding_dim=4),
    )

    summary = service.ingest(tmp_path, reindex=False)

    assert repo.apply_calls == 2
    assert summary.total_chunks == 2
    assert summary.inserted_chunks == 1
    assert summary.skipped_chunks == 1
    assert summary.deleted_chunks == 1
    # Chunk C was embedded once and reused on retry without extra API calls.
    assert fake_embeddings.batches == [["Chunk C content."]]
    # Final DB state is strictly {A, C}; B was pruned rather than merged into {A, B, C}.
    assert record_b.content_hash not in repo.rows
    assert {rec.content for rec in repo.rows.values()} == {"Chunk A content.", "Chunk C content."}


def test_ingest_retries_after_concurrent_same_space_reindex_and_embeds_only_newly_missing_chunks(
    tmp_path: Path,
) -> None:
    """Sync planning {keep X, insert Y} must not leave {Y, Z} if reindex replaces {X} with {Z}."""
    (tmp_path / "returns_policy.md").write_text("Chunk X content.", encoding="utf-8")
    (tmp_path / "shipping_policy.md").write_text("Chunk Y content.", encoding="utf-8")

    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)
    _, prepared = load_and_split_documents(tmp_path, embedding_space=space)
    chunk_x = next(c for c in prepared if c.chunk_metadata["source"] == "returns_policy.md")

    record_x = ChunkRecord(
        content_hash=chunk_x.content_hash,
        content=chunk_x.content,
        chunk_metadata=dict(chunk_x.chunk_metadata),
        embedding=[0.1, 0.2, 0.3, 0.4],
    )
    record_z = ChunkRecord(
        content_hash="z" * 64,
        content="Chunk Z written by concurrent same-space reindex.",
        chunk_metadata={
            "source": "warranty_policy.md",
            "page": None,
            "category": "warranty",
            "chunk_index": 0,
            "embedding_provider": "openai",
            "embedding_model": "text-embedding-3-small",
            "embedding_dim": 4,
        },
        embedding=[0.9, 0.8, 0.7, 0.6],
    )

    def _concurrent_same_space_reindex(repo_ref: FakeKnowledgeRepository) -> None:
        repo_ref.rows.clear()
        repo_ref.rows[record_z.content_hash] = record_z

    repo = FakeKnowledgeRepository(
        initial_records=[record_x],
        before_apply_hooks=[_concurrent_same_space_reindex],
    )
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=_make_settings(embedding_dim=4),
    )

    summary = service.ingest(tmp_path, reindex=False)

    assert repo.apply_calls == 2
    assert summary.total_chunks == 2
    assert summary.inserted_chunks == 2
    assert summary.skipped_chunks == 0
    assert summary.deleted_chunks == 1
    # Attempt 1 embedded Y; retry reused Y and embedded only newly-missing X.
    assert fake_embeddings.batches == [["Chunk Y content."], ["Chunk X content."]]
    assert record_z.content_hash not in repo.rows
    assert {rec.content for rec in repo.rows.values()} == {"Chunk X content.", "Chunk Y content."}


@pytest.mark.parametrize("max_conflict_retries", [0, 2])
def test_ingest_raises_stale_snapshot_error_when_conflict_retries_exhausted(
    tmp_path: Path,
    max_conflict_retries: int,
) -> None:
    (tmp_path / "returns_policy.md").write_text("Returns policy content.", encoding="utf-8")

    counter = 0

    def _always_mutate(repo_ref: FakeKnowledgeRepository) -> None:
        nonlocal counter
        counter += 1
        h = f"{counter:064x}"
        repo_ref.rows[h] = ChunkRecord(
            content_hash=h,
            content=f"Concurrent chunk {counter}",
            chunk_metadata={
                "source": f"concurrent_{counter}.md",
                "page": None,
                "category": "general",
                "chunk_index": 0,
                "embedding_provider": "openai",
                "embedding_model": "text-embedding-3-small",
                "embedding_dim": 4,
            },
            embedding=[0.1, 0.2, 0.3, 0.4],
        )

    repo = FakeKnowledgeRepository(
        before_apply_hooks=[_always_mutate for _ in range(max_conflict_retries + 2)]
    )
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=_make_settings(embedding_dim=4),
        max_conflict_retries=max_conflict_retries,
    )

    with pytest.raises(StaleIngestionSnapshotError):
        service.ingest(tmp_path, reindex=False)

    assert repo.apply_calls == max_conflict_retries + 1
    # Embedding for the local chunk was computed once and reused on all retries.
    assert fake_embeddings.call_count == 1


def test_ingest_does_not_retry_when_concurrent_write_changes_embedding_space(
    tmp_path: Path,
) -> None:
    (tmp_path / "returns_policy.md").write_text("Returns policy content.", encoding="utf-8")

    def _concurrent_other_model_init(repo_ref: FakeKnowledgeRepository) -> None:
        repo_ref.rows["e" * 64] = ChunkRecord(
            content_hash="e" * 64,
            content="Initialized by another embedding model with same dim.",
            chunk_metadata={
                "source": "other.md",
                "page": None,
                "category": "general",
                "chunk_index": 0,
                "embedding_provider": "openai",
                "embedding_model": "text-embedding-3-large",
                "embedding_dim": 4,
            },
            embedding=[0.1, 0.2, 0.3, 0.4],
        )

    repo = FakeKnowledgeRepository(before_apply_hooks=[_concurrent_other_model_init])
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=_make_settings(
            llm_provider="openai",
            openai_embedding_model="text-embedding-3-small",
            embedding_dim=4,
        ),
        max_conflict_retries=3,
    )

    with pytest.raises(EmbeddingSpaceMismatchError):
        service.ingest(tmp_path, reindex=False)

    assert repo.apply_calls == 1


@pytest.mark.parametrize("reindex", [False, True])
def test_ingest_preserves_existing_chunks_when_pdf_is_replaced_with_textless_scan(
    tmp_path: Path,
    reindex: bool,
) -> None:
    (tmp_path / "returns_policy.md").write_text("Returns within 30 days.", encoding="utf-8")
    pdf_target = tmp_path / "manual_voltcore_powerbank_20k.pdf"
    shutil.copyfile(SAMPLE_KB_DIR / "manual_voltcore_powerbank_20k.pdf", pdf_target)

    repo = FakeKnowledgeRepository()
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=_make_settings(embedding_dim=4),
    )

    initial = service.ingest(tmp_path, reindex=False)
    assert initial.files_scanned == 2
    initial_hashes = set(repo.rows.keys())
    assert any(
        rec.chunk_metadata["source"] == "manual_voltcore_powerbank_20k.pdf"
        for rec in repo.rows.values()
    )

    # Replace the valid PDF with a textless/scanned PDF while Markdown remains valid.
    _write_blank_pdf(pdf_target, num_pages=2)
    fake_embeddings.batches.clear()
    apply_calls_before = repo.apply_calls

    with pytest.raises(
        KnowledgeIngestionError,
        match=r"manual_voltcore_powerbank_20k\.pdf produced zero extractable text chunks",
    ):
        service.ingest(tmp_path, reindex=reindex)

    assert fake_embeddings.call_count == 0
    assert repo.apply_calls == apply_calls_before
    assert set(repo.rows.keys()) == initial_hashes


def test_ingest_conflict_retry_reloads_current_disk_files_and_preserves_concurrent_commit(
    tmp_path: Path,
) -> None:
    """Retry after conflict must reload current disk files so concurrent commits are not pruned."""
    (tmp_path / "returns_policy.md").write_text("Chunk A content.", encoding="utf-8")
    (tmp_path / "warranty_policy.md").write_text("Chunk C content.", encoding="utf-8")

    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)
    _, initial_prepared = load_and_split_documents(tmp_path, embedding_space=space)
    chunk_a = next(c for c in initial_prepared if c.chunk_metadata["source"] == "returns_policy.md")

    record_a = ChunkRecord(
        content_hash=chunk_a.content_hash,
        content=chunk_a.content,
        chunk_metadata=dict(chunk_a.chunk_metadata),
        embedding=[0.1, 0.2, 0.3, 0.4],
    )

    shipping_path = tmp_path / "shipping_policy.md"
    chunk_b_hash = compute_content_hash(
        source="shipping_policy.md",
        page=None,
        chunk_index=0,
        content="Chunk B added by concurrent run.",
    )
    record_b = ChunkRecord(
        content_hash=chunk_b_hash,
        content="Chunk B added by concurrent run.",
        chunk_metadata={
            "source": "shipping_policy.md",
            "page": None,
            "category": "shipping",
            "chunk_index": 0,
            "embedding_provider": "openai",
            "embedding_model": "text-embedding-3-small",
            "embedding_dim": 4,
        },
        embedding=[0.2, 0.3, 0.4, 0.5],
    )

    def _concurrent_run_adds_b_on_disk_and_db(repo_ref: FakeKnowledgeRepository) -> None:
        shipping_path.write_text("Chunk B added by concurrent run.", encoding="utf-8")
        repo_ref.rows[record_b.content_hash] = record_b

    repo = FakeKnowledgeRepository(
        initial_records=[record_a],
        before_apply_hooks=[_concurrent_run_adds_b_on_disk_and_db],
    )
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=_make_settings(embedding_dim=4),
    )

    summary = service.ingest(tmp_path, reindex=False)

    assert repo.apply_calls == 2
    assert summary.files_scanned == 3
    assert summary.total_chunks == 3
    assert summary.inserted_chunks == 1
    assert summary.skipped_chunks == 2
    assert summary.deleted_chunks == 0
    # Chunk C was embedded once on attempt 1 and reused from embedded_by_hash on retry.
    assert fake_embeddings.batches == [["Chunk C content."]]
    # Concurrent run's committed Chunk B is preserved, not treated as stale and deleted.
    assert record_b.content_hash in repo.rows
    assert {rec.content for rec in repo.rows.values()} == {
        "Chunk A content.",
        "Chunk B added by concurrent run.",
        "Chunk C content.",
    }


def test_ingest_conflict_retry_embeds_new_disk_file_and_skips_deleted_disk_file(
    tmp_path: Path,
) -> None:
    """Retry reflects files added and deleted on disk after attempt 1's snapshot."""
    (tmp_path / "returns_policy.md").write_text("Chunk A content.", encoding="utf-8")
    warranty_path = tmp_path / "warranty_policy.md"
    warranty_path.write_text("Chunk C content.", encoding="utf-8")

    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)
    _, initial_prepared = load_and_split_documents(tmp_path, embedding_space=space)
    chunk_a = next(c for c in initial_prepared if c.chunk_metadata["source"] == "returns_policy.md")

    record_a = ChunkRecord(
        content_hash=chunk_a.content_hash,
        content=chunk_a.content,
        chunk_metadata=dict(chunk_a.chunk_metadata),
        embedding=[0.1, 0.2, 0.3, 0.4],
    )
    chunk_b_hash = compute_content_hash(
        source="shipping_policy.md",
        page=None,
        chunk_index=0,
        content="Chunk B committed by Run B.",
    )
    record_b = ChunkRecord(
        content_hash=chunk_b_hash,
        content="Chunk B committed by Run B.",
        chunk_metadata={
            "source": "shipping_policy.md",
            "page": None,
            "category": "shipping",
            "chunk_index": 0,
            "embedding_provider": "openai",
            "embedding_model": "text-embedding-3-small",
            "embedding_dim": 4,
        },
        embedding=[0.2, 0.3, 0.4, 0.5],
    )

    def _concurrent_run_updates_corpus(repo_ref: FakeKnowledgeRepository) -> None:
        (tmp_path / "shipping_policy.md").write_text(
            "Chunk B committed by Run B.", encoding="utf-8"
        )
        repo_ref.rows[record_b.content_hash] = record_b
        warranty_path.unlink()
        (tmp_path / "payment_and_faq.md").write_text(
            "Chunk D added before retry.", encoding="utf-8"
        )

    repo = FakeKnowledgeRepository(
        initial_records=[record_a],
        before_apply_hooks=[_concurrent_run_updates_corpus],
    )
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=_make_settings(embedding_dim=4),
    )

    summary = service.ingest(tmp_path, reindex=False)

    assert repo.apply_calls == 2
    assert summary.files_scanned == 3
    assert summary.total_chunks == 3
    assert summary.inserted_chunks == 1
    assert summary.skipped_chunks == 2
    assert summary.deleted_chunks == 0
    assert fake_embeddings.batches == [["Chunk C content."], ["Chunk D added before retry."]]
    assert {rec.content for rec in repo.rows.values()} == {
        "Chunk A content.",
        "Chunk B committed by Run B.",
        "Chunk D added before retry.",
    }


def test_ingest_conflict_retry_is_noop_when_concurrent_run_already_committed_disk_state(
    tmp_path: Path,
) -> None:
    (tmp_path / "returns_policy.md").write_text("Chunk A content.", encoding="utf-8")
    (tmp_path / "warranty_policy.md").write_text("Chunk C content.", encoding="utf-8")

    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)
    _, prepared = load_and_split_documents(tmp_path, embedding_space=space)
    by_source = {c.chunk_metadata["source"]: c for c in prepared}
    chunk_a = by_source["returns_policy.md"]
    chunk_c = by_source["warranty_policy.md"]

    record_a = ChunkRecord(
        content_hash=chunk_a.content_hash,
        content=chunk_a.content,
        chunk_metadata=dict(chunk_a.chunk_metadata),
        embedding=[0.1, 0.2, 0.3, 0.4],
    )
    record_c = ChunkRecord(
        content_hash=chunk_c.content_hash,
        content=chunk_c.content,
        chunk_metadata=dict(chunk_c.chunk_metadata),
        embedding=[0.3, 0.4, 0.5, 0.6],
    )

    def _concurrent_run_commits_c(repo_ref: FakeKnowledgeRepository) -> None:
        repo_ref.rows[record_c.content_hash] = record_c

    repo = FakeKnowledgeRepository(
        initial_records=[record_a],
        before_apply_hooks=[_concurrent_run_commits_c],
    )
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=_make_settings(embedding_dim=4),
    )

    summary = service.ingest(tmp_path, reindex=False)

    assert repo.apply_calls == 2
    assert summary.total_chunks == 2
    assert summary.inserted_chunks == 0
    assert summary.skipped_chunks == 2
    assert summary.deleted_chunks == 0
    assert fake_embeddings.batches == [["Chunk C content."]]
    assert set(repo.rows.keys()) == {record_a.content_hash, record_c.content_hash}


def test_ingest_conflict_retry_aborts_without_write_when_reloaded_disk_is_invalid(
    tmp_path: Path,
) -> None:
    (tmp_path / "returns_policy.md").write_text("Chunk A content.", encoding="utf-8")
    (tmp_path / "warranty_policy.md").write_text("Chunk C content.", encoding="utf-8")

    space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)
    _, prepared = load_and_split_documents(tmp_path, embedding_space=space)
    chunk_a = next(c for c in prepared if c.chunk_metadata["source"] == "returns_policy.md")

    record_a = ChunkRecord(
        content_hash=chunk_a.content_hash,
        content=chunk_a.content,
        chunk_metadata=dict(chunk_a.chunk_metadata),
        embedding=[0.1, 0.2, 0.3, 0.4],
    )
    record_b = ChunkRecord(
        content_hash="b" * 64,
        content="Chunk B committed concurrently.",
        chunk_metadata={
            "source": "shipping_policy.md",
            "page": None,
            "category": "shipping",
            "chunk_index": 0,
            "embedding_provider": "openai",
            "embedding_model": "text-embedding-3-small",
            "embedding_dim": 4,
        },
        embedding=[0.2, 0.3, 0.4, 0.5],
    )

    def _concurrent_commit_and_bad_pdf_on_disk(repo_ref: FakeKnowledgeRepository) -> None:
        repo_ref.rows[record_b.content_hash] = record_b
        _write_blank_pdf(tmp_path / "manual_scanned.pdf", num_pages=1)

    repo = FakeKnowledgeRepository(
        initial_records=[record_a],
        before_apply_hooks=[_concurrent_commit_and_bad_pdf_on_disk],
    )
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=_make_settings(embedding_dim=4),
    )

    with pytest.raises(
        KnowledgeIngestionError,
        match=r"manual_scanned\.pdf produced zero extractable text chunks",
    ):
        service.ingest(tmp_path, reindex=False)

    assert repo.apply_calls == 1
    assert set(repo.rows.keys()) == {record_a.content_hash, record_b.content_hash}


def test_ingest_conflict_retry_reuses_lazily_instantiated_embeddings_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "returns_policy.md").write_text("Chunk A content.", encoding="utf-8")

    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    factory_spy = MagicMock(return_value=fake_embeddings)
    monkeypatch.setattr(ingestion_module, "get_embeddings_model", factory_spy)

    def _concurrent_mutation_and_new_file(repo_ref: FakeKnowledgeRepository) -> None:
        repo_ref.rows["b" * 64] = ChunkRecord(
            content_hash="b" * 64,
            content="Concurrent chunk B.",
            chunk_metadata={
                "source": "shipping_policy.md",
                "page": None,
                "category": "shipping",
                "chunk_index": 0,
                "embedding_provider": "openai",
                "embedding_model": "text-embedding-3-small",
                "embedding_dim": 4,
            },
            embedding=[0.2, 0.3, 0.4, 0.5],
        )
        (tmp_path / "warranty_policy.md").write_text("Chunk D added on disk.", encoding="utf-8")

    repo = FakeKnowledgeRepository(before_apply_hooks=[_concurrent_mutation_and_new_file])
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=None,
        app_settings=_make_settings(embedding_dim=4),
    )

    summary = service.ingest(tmp_path, reindex=False)

    assert repo.apply_calls == 2
    assert summary.total_chunks == 2
    assert summary.inserted_chunks == 2
    assert summary.deleted_chunks == 1
    factory_spy.assert_called_once()
    assert fake_embeddings.batches == [["Chunk A content."], ["Chunk D added on disk."]]


@pytest.mark.parametrize(
    ("stored_metadata", "expected_error_fragment"),
    [
        (
            {
                "source": "returns_policy.md",
                "page": None,
                "category": "returns",
                "chunk_index": 0,
                "embedding_provider": "gemini",
                "embedding_model": "gemini-embedding-2-preview",
                "embedding_dim": 4,
            },
            "--reindex",
        ),
        (
            {
                "source": "returns_policy.md",
                "page": None,
                "category": "returns",
                "chunk_index": 0,
                "embedding_provider": "openai",
                "embedding_model": "text-embedding-3-large",
                "embedding_dim": 4,
            },
            "--reindex",
        ),
        (
            {
                "source": "returns_policy.md",
                "page": None,
                "category": "returns",
                "chunk_index": 0,
                "embedding_provider": "openai",
                "embedding_model": "text-embedding-3-small",
                "embedding_dim": 8,
            },
            "EMBEDDING_DIM",
        ),
        (
            {
                "source": "returns_policy.md",
                "page": None,
                "category": "returns",
                "chunk_index": 0,
            },
            "missing valid embedding identity metadata",
        ),
    ],
)
def test_ingest_fails_fast_on_embedding_space_mismatch_before_embedding(
    tmp_path: Path,
    stored_metadata: dict[str, Any],
    expected_error_fragment: str,
) -> None:
    (tmp_path / "returns_policy.md").write_text("Returns policy content.", encoding="utf-8")
    existing = ChunkRecord(
        content_hash="a" * 64,
        content="Existing stored chunk",
        chunk_metadata=stored_metadata,
        embedding=[0.1, 0.2, 0.3, 0.4],
    )
    repo = FakeKnowledgeRepository(initial_records=[existing])
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=_make_settings(
            llm_provider="openai",
            openai_embedding_model="text-embedding-3-small",
            embedding_dim=4,
        ),
    )

    with pytest.raises(EmbeddingSpaceMismatchError, match=re.escape(expected_error_fragment)):
        service.ingest(tmp_path, reindex=False)

    assert fake_embeddings.call_count == 0
    assert repo.apply_calls == 0


def test_ingest_reindex_replaces_all_rows_with_new_embedding_space(tmp_path: Path) -> None:
    (tmp_path / "returns_policy.md").write_text("Returns policy v1.", encoding="utf-8")
    old_record = ChunkRecord(
        content_hash="b" * 64,
        content="Legacy Gemini chunk",
        chunk_metadata={
            "source": "legacy.md",
            "page": None,
            "category": "general",
            "chunk_index": 0,
            "embedding_provider": "gemini",
            "embedding_model": "gemini-embedding-2-preview",
            "embedding_dim": 4,
        },
        embedding=[0.1, 0.2, 0.3, 0.4],
    )
    repo = FakeKnowledgeRepository(initial_records=[old_record])
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=fake_embeddings,
        app_settings=_make_settings(
            llm_provider="openai",
            openai_embedding_model="text-embedding-3-small",
            embedding_dim=4,
        ),
    )

    summary = service.ingest(tmp_path, reindex=True)

    assert summary.reindexed is True
    assert summary.total_chunks == 1
    assert summary.inserted_chunks == 1
    assert summary.skipped_chunks == 0
    assert summary.deleted_chunks == 1
    assert "b" * 64 not in repo.rows
    assert len(repo.rows) == 1
    stored = next(iter(repo.rows.values()))
    assert stored.chunk_metadata["embedding_provider"] == "openai"
    assert stored.chunk_metadata["embedding_model"] == "text-embedding-3-small"
    assert stored.chunk_metadata["embedding_dim"] == 4


def test_ingest_reindex_preserves_existing_data_when_embedding_api_fails(
    tmp_path: Path,
) -> None:
    (tmp_path / "returns_policy.md").write_text("Returns policy content.", encoding="utf-8")
    existing = ChunkRecord(
        content_hash="c" * 64,
        content="Important existing chunk",
        chunk_metadata={
            "source": "returns_policy.md",
            "page": None,
            "category": "returns",
            "chunk_index": 0,
            "embedding_provider": "gemini",
            "embedding_model": "gemini-embedding-2-preview",
            "embedding_dim": 4,
        },
        embedding=[0.5, 0.5, 0.5, 0.5],
    )
    repo = FakeKnowledgeRepository(initial_records=[existing])
    failing_embeddings = RecordingFakeEmbeddings(dim=4, error=RuntimeError("API timeout"))
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=failing_embeddings,
        app_settings=_make_settings(embedding_dim=4),
    )

    with pytest.raises(RuntimeError, match="API timeout"):
        service.ingest(tmp_path, reindex=True)

    assert repo.apply_calls == 0
    assert set(repo.rows.keys()) == {"c" * 64}


@pytest.mark.parametrize(
    ("bad_response", "expected_match"),
    [
        ([], "returned 0 vectors; expected 1"),
        ([[0.1, 0.2, 0.3]], "3-dimensional vector; expected 4"),
        ([[0.1, float("nan"), 0.3, 0.4]], "non-finite"),
        ([[0.1, float("inf"), 0.3, 0.4]], "non-finite"),
        ([[True, 0.2, 0.3, 0.4]], "non-numeric"),
        ([["0.1", 0.2, 0.3, 0.4]], "non-numeric"),
        ("not-a-sequence-of-vectors", "non-sequence response"),
        (["not-a-vector"], "non-sequence vector entry"),
    ],
)
def test_ingest_rejects_invalid_embedding_responses_before_writing(
    tmp_path: Path,
    bad_response: Any,
    expected_match: str,
) -> None:
    (tmp_path / "returns_policy.md").write_text("Returns policy content.", encoding="utf-8")
    repo = FakeKnowledgeRepository()
    bad_embeddings = RecordingFakeEmbeddings(dim=4, override_response=bad_response)
    service = KnowledgeIngestionService(
        repository=repo,
        embeddings_model=bad_embeddings,
        app_settings=_make_settings(embedding_dim=4),
    )

    with pytest.raises(KnowledgeIngestionError, match=expected_match):
        service.ingest(tmp_path)

    assert repo.apply_calls == 0
    assert len(repo.rows) == 0


# ---------------------------------------------------------------------------
# 4. Repository Layer & Strict Layer Separation
# ---------------------------------------------------------------------------


def test_repository_get_ingestion_state_parses_spaces_and_detects_untagged_and_mixed() -> None:
    rows = [
        (
            "1" * 64,
            {
                "embedding_provider": "openai",
                "embedding_model": "text-embedding-3-small",
                "embedding_dim": 1536,
            },
        ),
        (
            "2" * 64,
            {
                "embedding_provider": "gemini",
                "embedding_model": "gemini-embedding-2-preview",
                "embedding_dim": 768,
            },
        ),
        ("3" * 64, {"source": "legacy.md"}),
        (
            "4" * 64,
            {
                "embedding_provider": "openai",
                "embedding_model": "text-embedding-3-small",
                "embedding_dim": True,  # bool must not be accepted as int dim
            },
        ),
    ]
    select_result = MagicMock()
    select_result.all.return_value = rows
    session, _ = _make_mock_session(execute_side_effect=[select_result])

    repo = KnowledgeRepository(session_factory=lambda: session)
    state = repo.get_ingestion_state()

    assert state.total_chunks == 4
    assert state.existing_hashes == frozenset({"1" * 64, "2" * 64, "3" * 64, "4" * 64})
    assert state.has_untagged_rows is True
    assert state.stored_spaces == frozenset(
        {
            EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=1536),
            EmbeddingSpace(provider="gemini", model="gemini-embedding-2-preview", dim=768),
        }
    )


def test_repository_apply_changes_uses_on_conflict_do_nothing_revalidates_and_prunes() -> None:
    expected_space = EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4)

    lock_result = MagicMock()
    select_result = MagicMock()
    select_result.all.return_value = [
        (
            "old" + "0" * 61,
            {
                "embedding_provider": "openai",
                "embedding_model": "text-embedding-3-small",
                "embedding_dim": 4,
            },
        )
    ]
    insert_result = MagicMock()
    insert_result.all.return_value = [(101,)]
    delete_result = MagicMock()
    delete_result.rowcount = 1

    session, statements = _make_mock_session(
        execute_side_effect=[lock_result, select_result, insert_result, delete_result]
    )
    repo = KnowledgeRepository(session_factory=lambda: session)

    new_chunk = ChunkRecord(
        content_hash="new" + "1" * 61,
        content="New chunk text",
        chunk_metadata={
            "source": "returns_policy.md",
            "page": None,
            "category": "returns",
            "chunk_index": 0,
            "embedding_provider": "openai",
            "embedding_model": "text-embedding-3-small",
            "embedding_dim": 4,
        },
        embedding=[0.1, 0.2, 0.3, 0.4],
    )

    stats = repo.apply_changes(
        expected_space=expected_space,
        new_chunks=[new_chunk],
        stale_hashes=["old" + "0" * 61],
        reindex=False,
        expected_existing_hashes=["old" + "0" * 61],
    )

    assert stats == KnowledgeWriteStats(inserted=1, deleted=1)
    assert len(statements) == 4

    compiled_lock = statements[0].compile(
        dialect=postgresql.dialect()  # type: ignore[no-untyped-call]
    )
    assert "pg_advisory_xact_lock" in str(compiled_lock)
    assert isinstance(compiled_lock.params.get("lock_key"), int)

    insert_sql = str(
        statements[2].compile(dialect=postgresql.dialect())  # type: ignore[no-untyped-call]
    )
    assert "INSERT INTO document_chunks" in insert_sql
    assert "ON CONFLICT (content_hash) DO NOTHING" in insert_sql
    assert "RETURNING document_chunks.id" in insert_sql
    assert "metadata" in insert_sql

    delete_sql = str(
        statements[3].compile(dialect=postgresql.dialect())  # type: ignore[no-untyped-call]
    )
    assert "DELETE FROM document_chunks" in delete_sql
    assert "content_hash IN" in delete_sql

    session.commit.assert_called_once()
    session.rollback.assert_not_called()


def test_repository_apply_changes_requires_expected_existing_hashes_when_not_reindexing() -> None:
    session_factory = MagicMock(side_effect=AssertionError("Should not open a DB session"))
    repo = KnowledgeRepository(session_factory=session_factory)

    with pytest.raises(ValueError, match="expected_existing_hashes"):
        repo.apply_changes(
            expected_space=EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4),
            new_chunks=[],
            stale_hashes=[],
            reindex=False,
        )

    session_factory.assert_not_called()


def test_repository_apply_changes_revalidates_inside_transaction_and_rolls_back_on_mismatch() -> (
    None
):
    lock_result = MagicMock()
    select_result = MagicMock()
    select_result.all.return_value = [
        (
            "9" * 64,
            {
                "embedding_provider": "gemini",
                "embedding_model": "gemini-embedding-2-preview",
                "embedding_dim": 768,
            },
        )
    ]
    session, statements = _make_mock_session(execute_side_effect=[lock_result, select_result])
    repo = KnowledgeRepository(session_factory=lambda: session)

    with pytest.raises(EmbeddingSpaceMismatchError):
        repo.apply_changes(
            expected_space=EmbeddingSpace(
                provider="openai",
                model="text-embedding-3-small",
                dim=1536,
            ),
            new_chunks=[],
            stale_hashes=[],
            reindex=False,
            expected_existing_hashes=["9" * 64],
        )

    assert len(statements) == 2
    assert "pg_advisory_xact_lock" in str(
        statements[0].compile(dialect=postgresql.dialect())  # type: ignore[no-untyped-call]
    )
    session.rollback.assert_called_once()
    session.commit.assert_not_called()


def test_repository_apply_changes_rejects_concurrent_empty_init_different_model() -> None:
    """Under advisory lock, a second empty-table writer sees the first model and fails fast."""
    lock_result = MagicMock()
    select_result = MagicMock()
    select_result.all.return_value = [
        (
            "a" * 64,
            {
                "embedding_provider": "openai",
                "embedding_model": "text-embedding-3-large",
                "embedding_dim": 1536,
            },
        )
    ]
    session, statements = _make_mock_session(execute_side_effect=[lock_result, select_result])
    repo = KnowledgeRepository(session_factory=lambda: session)

    with pytest.raises(EmbeddingSpaceMismatchError):
        repo.apply_changes(
            expected_space=EmbeddingSpace(
                provider="openai",
                model="text-embedding-3-small",
                dim=1536,
            ),
            new_chunks=[],
            stale_hashes=[],
            reindex=False,
            expected_existing_hashes=(),
        )

    assert len(statements) == 2
    session.rollback.assert_called_once()
    session.commit.assert_not_called()


def test_repository_apply_changes_rejects_stale_snapshot_and_rolls_back() -> None:
    lock_result = MagicMock()
    select_result = MagicMock()
    select_result.all.return_value = [
        (
            "a" * 64,
            {
                "embedding_provider": "openai",
                "embedding_model": "text-embedding-3-small",
                "embedding_dim": 4,
            },
        ),
        (
            "b" * 64,
            {
                "embedding_provider": "openai",
                "embedding_model": "text-embedding-3-small",
                "embedding_dim": 4,
            },
        ),
    ]
    session, statements = _make_mock_session(execute_side_effect=[lock_result, select_result])
    repo = KnowledgeRepository(session_factory=lambda: session)

    with pytest.raises(StaleIngestionSnapshotError):
        repo.apply_changes(
            expected_space=EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4),
            new_chunks=[],
            stale_hashes=[],
            reindex=False,
            expected_existing_hashes=["a" * 64],
        )

    # Only advisory lock + state SELECT ran; no INSERT or DELETE was executed.
    assert len(statements) == 2
    assert "pg_advisory_xact_lock" in str(
        statements[0].compile(dialect=postgresql.dialect())  # type: ignore[no-untyped-call]
    )
    session.rollback.assert_called_once()
    session.commit.assert_not_called()


def test_repository_apply_changes_reindex_deletes_all_and_inserts_new() -> None:
    lock_result = MagicMock()
    delete_result = MagicMock()
    delete_result.rowcount = 5
    insert_result = MagicMock()
    insert_result.all.return_value = [(1,), (2,)]

    session, statements = _make_mock_session(
        execute_side_effect=[lock_result, delete_result, insert_result]
    )
    repo = KnowledgeRepository(session_factory=lambda: session)

    chunks = [
        ChunkRecord(
            content_hash=f"{i}" * 64,
            content=f"Chunk {i}",
            chunk_metadata={
                "source": "returns_policy.md",
                "page": None,
                "category": "returns",
                "chunk_index": i,
                "embedding_provider": "openai",
                "embedding_model": "text-embedding-3-small",
                "embedding_dim": 4,
            },
            embedding=[0.1, 0.2, 0.3, 0.4],
        )
        for i in range(2)
    ]

    stats = repo.apply_changes(
        expected_space=EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4),
        new_chunks=chunks,
        stale_hashes=[],
        reindex=True,
    )

    assert stats == KnowledgeWriteStats(inserted=2, deleted=5)
    assert len(statements) == 3

    lock_sql = str(
        statements[0].compile(dialect=postgresql.dialect())  # type: ignore[no-untyped-call]
    )
    assert "pg_advisory_xact_lock" in lock_sql

    delete_sql = str(
        statements[1].compile(dialect=postgresql.dialect())  # type: ignore[no-untyped-call]
    )
    assert delete_sql.strip() == "DELETE FROM document_chunks"

    insert_sql = str(
        statements[2].compile(dialect=postgresql.dialect())  # type: ignore[no-untyped-call]
    )
    assert "ON CONFLICT (content_hash) DO NOTHING" in insert_sql

    session.commit.assert_called_once()
    session.rollback.assert_not_called()


def test_repository_apply_changes_rolls_back_on_db_error() -> None:
    session, _ = _make_mock_session(execute_side_effect=RuntimeError("connection lost"))
    repo = KnowledgeRepository(session_factory=lambda: session)

    with pytest.raises(RuntimeError, match="connection lost"):
        repo.apply_changes(
            expected_space=EmbeddingSpace(provider="openai", model="text-embedding-3-small", dim=4),
            new_chunks=[],
            stale_hashes=[],
            reindex=True,
        )

    session.rollback.assert_called_once()
    session.commit.assert_not_called()


def test_knowledge_ingestion_service_has_no_sqlalchemy_imports() -> None:
    service_path = REPO_ROOT / "app" / "services" / "knowledge_ingestion.py"
    tree = ast.parse(service_path.read_text(encoding="utf-8"))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("sqlalchemy"), (
                    f"Unexpected SQLAlchemy import in service layer: {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert not module.startswith("sqlalchemy"), (
                f"Unexpected SQLAlchemy import in service layer: from {module}"
            )


# ---------------------------------------------------------------------------
# 5. CLI (scripts/ingest_knowledge.py)
# ---------------------------------------------------------------------------


def test_cli_build_parser_parses_defaults_and_explicit_flags() -> None:
    parser = cli_module.build_parser()

    defaults = parser.parse_args([])
    assert defaults.source_dir == DEFAULT_KNOWLEDGE_BASE_DIR
    assert defaults.reindex is False
    assert defaults.chunk_size == DEFAULT_CHUNK_SIZE
    assert defaults.chunk_overlap == DEFAULT_CHUNK_OVERLAP
    assert defaults.batch_size == DEFAULT_EMBED_BATCH_SIZE

    custom = parser.parse_args(
        [
            "--source-dir",
            "custom/kb",
            "--reindex",
            "--chunk-size",
            "500",
            "--chunk-overlap",
            "50",
            "--batch-size",
            "16",
        ]
    )
    assert custom.source_dir == Path("custom/kb")
    assert custom.reindex is True
    assert custom.chunk_size == 500
    assert custom.chunk_overlap == 50
    assert custom.batch_size == 16


def test_cli_main_returns_zero_and_prints_summary_without_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured_init: dict[str, Any] = {}
    captured_ingest: dict[str, Any] = {}

    class _StubService:
        def __init__(
            self,
            *,
            repository: Any,
            chunk_size: int,
            chunk_overlap: int,
            batch_size: int,
        ) -> None:
            captured_init.update(
                {
                    "repository": repository,
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "batch_size": batch_size,
                }
            )

        def ingest(self, source_dir: Path, *, reindex: bool) -> IngestionSummary:
            captured_ingest.update({"source_dir": source_dir, "reindex": reindex})
            return IngestionSummary(
                files_scanned=7,
                total_chunks=42,
                inserted_chunks=42,
                skipped_chunks=0,
                deleted_chunks=5,
                reindexed=reindex,
                embedding_space=EmbeddingSpace(
                    provider="openai",
                    model="text-embedding-3-small",
                    dim=1536,
                ),
            )

    sentinel_repo = object()
    monkeypatch.setattr(cli_module, "KnowledgeRepository", lambda: sentinel_repo)
    monkeypatch.setattr(cli_module, "KnowledgeIngestionService", _StubService)

    exit_code = cli_module.main(
        [
            "--source-dir",
            str(tmp_path),
            "--reindex",
            "--chunk-size",
            "512",
            "--chunk-overlap",
            "64",
            "--batch-size",
            "32",
        ]
    )

    assert exit_code == 0
    assert captured_init == {
        "repository": sentinel_repo,
        "chunk_size": 512,
        "chunk_overlap": 64,
        "batch_size": 32,
    }
    assert captured_ingest == {"source_dir": tmp_path, "reindex": True}

    out = capsys.readouterr()
    assert out.err == ""
    assert "Knowledge ingestion complete (reindex):" in out.out
    assert "files=7" in out.out
    assert "total_chunks=42" in out.out
    assert "inserted=42" in out.out
    assert "skipped=0" in out.out
    assert "deleted=5" in out.out
    assert "openai/text-embedding-3-small (dim=1536)" in out.out
    for secret_marker in ("postgresql://", "sk-", "AIza"):
        assert secret_marker not in out.out


def test_cli_build_parser_documents_full_corpus_pruning_for_source_dir() -> None:
    help_text = " ".join(cli_module.build_parser().format_help().split())
    assert "complete .md and .pdf knowledge-base corpus" in help_text
    assert "prunes stored chunks absent from this directory" in help_text
    assert "even without --reindex" in help_text


@pytest.mark.parametrize(
    "error",
    [
        EmbeddingSpaceMismatchError("Embedding space mismatch detected"),
        StaleIngestionSnapshotError("document_chunks changed concurrently"),
        KnowledgeIngestionError("No supported knowledge base files found"),
        LLMConfigurationError("OPENAI_API_KEY is required"),
        DatabaseConfigurationError("DATABASE_URL is required"),
    ],
)
def test_cli_main_returns_one_and_writes_stderr_on_expected_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
) -> None:
    class _FailingService:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def ingest(self, _source_dir: Path, *, reindex: bool) -> IngestionSummary:
            raise error

    monkeypatch.setattr(cli_module, "KnowledgeRepository", lambda: object())
    monkeypatch.setattr(cli_module, "KnowledgeIngestionService", _FailingService)

    exit_code = cli_module.main([])

    assert exit_code == 1
    out = capsys.readouterr()
    assert out.out == ""
    assert "Knowledge ingestion failed:" in out.err
    assert str(error) in out.err


def test_cli_main_fails_and_preserves_existing_chunks_when_pdf_is_textless_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "returns_policy.md").write_text("Returns within 30 days.", encoding="utf-8")
    pdf_target = tmp_path / "manual_voltcore_powerbank_20k.pdf"
    shutil.copyfile(SAMPLE_KB_DIR / "manual_voltcore_powerbank_20k.pdf", pdf_target)

    repo = FakeKnowledgeRepository()
    fake_embeddings = RecordingFakeEmbeddings(dim=4)
    cfg = _make_settings(embedding_dim=4)

    monkeypatch.setattr(cli_module, "KnowledgeRepository", lambda: repo)
    monkeypatch.setattr(ingestion_module, "settings", cfg)
    monkeypatch.setattr(
        ingestion_module,
        "get_embeddings_model",
        lambda *, app_settings: fake_embeddings,
    )

    first_exit = cli_module.main(["--source-dir", str(tmp_path)])
    assert first_exit == 0
    initial_hashes = set(repo.rows.keys())
    assert any(
        rec.chunk_metadata["source"] == "manual_voltcore_powerbank_20k.pdf"
        for rec in repo.rows.values()
    )
    capsys.readouterr()

    _write_blank_pdf(pdf_target, num_pages=1)
    fake_embeddings.batches.clear()
    apply_calls_before = repo.apply_calls

    second_exit = cli_module.main(["--source-dir", str(tmp_path)])
    out = capsys.readouterr()

    assert second_exit == 1
    assert out.out == ""
    assert "Knowledge ingestion failed:" in out.err
    assert "manual_voltcore_powerbank_20k.pdf produced zero extractable text chunks" in out.err
    assert fake_embeddings.call_count == 0
    assert repo.apply_calls == apply_calls_before
    assert set(repo.rows.keys()) == initial_hashes
