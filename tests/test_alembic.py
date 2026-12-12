import configparser
import importlib.util
import io
import re
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import pool

from app.core.config import settings
from app.db.models import Base
from app.db.session import DatabaseConfigurationError

REPO_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI_PATH = REPO_ROOT / "alembic.ini"
ALEMBIC_ENV_PATH = REPO_ROOT / "alembic" / "env.py"
ALEMBIC_MAKO_PATH = REPO_ROOT / "alembic" / "script.py.mako"

FORBIDDEN_URL_PREFIXES = ("postgresql://", "postgresql+psycopg://", "sqlite://")


def _load_alembic_env() -> ModuleType:
    """Import alembic/env.py offline without an active Alembic EnvironmentContext."""
    spec = importlib.util.spec_from_file_location("test_alembic_env", ALEMBIC_ENV_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_alembic_ini_has_expected_config_and_no_hardcoded_url() -> None:
    assert ALEMBIC_INI_PATH.is_file(), "Missing alembic.ini"
    raw_text = ALEMBIC_INI_PATH.read_text(encoding="utf-8")

    for prefix in FORBIDDEN_URL_PREFIXES:
        assert prefix not in raw_text

    parser = configparser.ConfigParser()
    parser.read(ALEMBIC_INI_PATH, encoding="utf-8")

    assert parser.get("alembic", "script_location") == "alembic"
    assert parser.get("alembic", "prepend_sys_path") == "."
    assert parser.get("alembic", "sqlalchemy.url", fallback="").strip() == ""


def test_alembic_env_contains_no_hardcoded_urls() -> None:
    env_text = ALEMBIC_ENV_PATH.read_text(encoding="utf-8")

    for prefix in FORBIDDEN_URL_PREFIXES:
        assert prefix not in env_text


def test_alembic_script_template_imports_pgvector() -> None:
    assert ALEMBIC_MAKO_PATH.is_file(), "Missing alembic/script.py.mako"
    mako_text = ALEMBIC_MAKO_PATH.read_text(encoding="utf-8")

    assert "pgvector.sqlalchemy" in mako_text


def test_script_directory_resolves_single_initial_head() -> None:
    cfg = Config(str(ALEMBIC_INI_PATH))
    script_dir = ScriptDirectory.from_config(cfg)

    heads = script_dir.get_heads()
    assert heads == ["0001_initial_schema"]

    head_revision = script_dir.get_revision("0001_initial_schema")
    assert head_revision is not None
    assert head_revision.down_revision is None


def test_alembic_env_exposes_target_metadata_offline() -> None:
    env_module = _load_alembic_env()

    assert env_module.target_metadata is Base.metadata


@pytest.mark.parametrize("database_url", [None, "", "   ", "\t\n"])
def test_alembic_env_get_database_url_raises_when_missing_or_blank(
    monkeypatch: pytest.MonkeyPatch,
    database_url: str | None,
) -> None:
    env_module = _load_alembic_env()
    monkeypatch.setattr(settings, "database_url", database_url)

    with pytest.raises(DatabaseConfigurationError, match="DATABASE_URL is not configured"):
        env_module.get_database_url()


def test_alembic_env_get_database_url_strips_whitespace_and_preserves_percent_chars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_module = _load_alembic_env()
    monkeypatch.setattr(
        settings,
        "database_url",
        "  postgresql+psycopg://shop_user:p%40ss%25word@localhost:5434/shop_resolver  ",
    )

    assert (
        env_module.get_database_url()
        == "postgresql+psycopg://shop_user:p%40ss%25word@localhost:5434/shop_resolver"
    )


def test_alembic_env_run_migrations_online_uses_nullpool_and_disposes_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_module = _load_alembic_env()
    db_url = "postgresql+psycopg://user:p%40ss@localhost:5434/shop_resolver"
    monkeypatch.setattr(settings, "database_url", db_url)

    fake_connection = MagicMock()
    fake_engine = MagicMock()
    fake_engine.connect.return_value.__enter__.return_value = fake_connection
    create_engine_mock = MagicMock(return_value=fake_engine)
    fake_context = MagicMock()

    monkeypatch.setattr(env_module, "create_engine", create_engine_mock)
    monkeypatch.setattr(env_module, "context", fake_context)

    env_module.run_migrations_online()

    create_engine_mock.assert_called_once_with(db_url, poolclass=pool.NullPool)
    fake_context.configure.assert_called_once_with(
        connection=fake_connection,
        target_metadata=Base.metadata,
    )
    fake_context.run_migrations.assert_called_once_with()
    fake_engine.dispose.assert_called_once_with()


def test_alembic_env_run_migrations_online_disposes_engine_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_module = _load_alembic_env()
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://user:pass@localhost:5434/shop_resolver",
    )

    fake_connection = MagicMock()
    fake_engine = MagicMock()
    fake_engine.connect.return_value.__enter__.return_value = fake_connection
    fake_context = MagicMock()
    fake_context.run_migrations.side_effect = RuntimeError("migration failed")

    monkeypatch.setattr(env_module, "create_engine", MagicMock(return_value=fake_engine))
    monkeypatch.setattr(env_module, "context", fake_context)

    with pytest.raises(RuntimeError, match="migration failed"):
        env_module.run_migrations_online()

    fake_engine.dispose.assert_called_once_with()


def test_offline_upgrade_sql_generates_extension_tables_enum_and_hnsw_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://user:p%40ss%25word@localhost:5434/shop_resolver",
    )
    output = io.StringIO()
    cfg = Config(str(ALEMBIC_INI_PATH), output_buffer=output)

    command.upgrade(cfg, "head", sql=True)
    sql = output.getvalue()

    ext_pos = sql.find("CREATE EXTENSION IF NOT EXISTS vector")
    chunks_pos = sql.find("CREATE TABLE document_chunks")
    assert ext_pos != -1, f"Missing pgvector extension DDL in:\n{sql}"
    assert chunks_pos != -1, f"Missing document_chunks table DDL in:\n{sql}"
    assert ext_pos < chunks_pos, "vector extension must be created before document_chunks"

    assert f"VECTOR({settings.embedding_dim})" in sql
    assert "metadata JSONB NOT NULL" in sql

    hnsw_pattern = (
        r"CREATE INDEX ix_document_chunks_embedding_hnsw ON document_chunks "
        r"USING hnsw \(embedding vector_cosine_ops\)"
    )
    assert re.search(hnsw_pattern, sql), f"Missing HNSW index DDL in:\n{sql}"
    assert "m = 16" in sql
    assert "ef_construction = 64" in sql

    assert "CREATE TABLE products" in sql
    assert "CREATE INDEX ix_products_category ON products" in sql

    enum_ddl = (
        "CREATE TYPE order_status AS ENUM "
        "('processing', 'shipped', 'delivered', 'cancelled', 'returned')"
    )
    assert sql.count(enum_ddl) == 1, f"Expected order_status enum created once in:\n{sql}"
    enum_pos = sql.find(enum_ddl)
    orders_pos = sql.find("CREATE TABLE orders")
    assert orders_pos != -1
    assert enum_pos < orders_pos, "order_status enum must be created before orders table"
    assert "CREATE INDEX ix_orders_customer_id ON orders" in sql

    assert "CREATE TABLE support_tickets" in sql
    assert "CREATE INDEX ix_support_tickets_thread_id ON support_tickets" in sql
    assert "CREATE INDEX ix_support_tickets_customer_id ON support_tickets" in sql
    assert "CREATE INDEX ix_support_tickets_order_number ON support_tickets" in sql


def test_offline_downgrade_sql_drops_indexes_tables_and_enum_without_dropping_extension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://user:pass@localhost:5434/shop_resolver",
    )
    output = io.StringIO()
    cfg = Config(str(ALEMBIC_INI_PATH), output_buffer=output)

    command.downgrade(cfg, "0001_initial_schema:base", sql=True)
    sql = output.getvalue()

    for index_name in (
        "ix_support_tickets_order_number",
        "ix_support_tickets_customer_id",
        "ix_support_tickets_thread_id",
        "ix_orders_customer_id",
        "ix_products_category",
        "ix_document_chunks_embedding_hnsw",
    ):
        assert f"DROP INDEX {index_name}" in sql, f"Missing DROP INDEX {index_name} in:\n{sql}"

    for table_name in ("support_tickets", "orders", "products", "document_chunks"):
        assert f"DROP TABLE {table_name}" in sql, f"Missing DROP TABLE {table_name} in:\n{sql}"

    drop_orders_pos = sql.find("DROP TABLE orders")
    drop_enum_pos = sql.find("DROP TYPE order_status")
    assert drop_enum_pos != -1, f"Missing DROP TYPE order_status in:\n{sql}"
    assert drop_orders_pos < drop_enum_pos, "orders table must be dropped before order_status enum"

    assert "DROP EXTENSION" not in sql


def test_offline_upgrade_raises_when_database_url_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "database_url", None)
    output = io.StringIO()
    cfg = Config(str(ALEMBIC_INI_PATH), output_buffer=output)

    with pytest.raises(DatabaseConfigurationError, match="DATABASE_URL is not configured"):
        command.upgrade(cfg, "head", sql=True)
