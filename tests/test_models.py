import os
import subprocess
import sys
from enum import StrEnum
from pathlib import Path

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import DateTime, Integer, Numeric, String, Text
from sqlalchemy import Enum as SAEnum
from sqlalchemy.dialects.postgresql import JSONB

import app.db as db_pkg
from app.core.config import settings
from app.db import (
    Base,
    DocumentChunk,
    Order,
    OrderStatus,
    Product,
    SupportTicket,
)
from app.db import models as models_module

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_models_importable_offline_without_database_url() -> None:
    """Importing app.db and app.db.models works without DATABASE_URL or .env."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"DATABASE_URL", "OPENAI_API_KEY", "GEMINI_API_KEY"}
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import app.db, app.db.models; "
                "assert set(app.db.Base.metadata.tables) == "
                "{'document_chunks', 'products', 'orders', 'support_tickets'}"
            ),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"Offline import failed:\n{result.stderr}"


def test_db_package_and_models_exports_and_registered_tables() -> None:
    expected_exports = {
        "Base",
        "DocumentChunk",
        "Order",
        "OrderStatus",
        "Product",
        "SupportTicket",
    }
    assert set(models_module.__all__) == expected_exports
    assert set(db_pkg.__all__) == expected_exports
    assert set(Base.metadata.tables) == {
        "document_chunks",
        "products",
        "orders",
        "support_tickets",
    }


def test_document_chunk_schema_and_hnsw_index() -> None:
    table = DocumentChunk.__table__

    assert table.name == "document_chunks"
    assert DocumentChunk.metadata is Base.metadata

    id_col = table.c["id"]
    assert isinstance(id_col.type, Integer)
    assert id_col.primary_key is True

    content_hash_col = table.c["content_hash"]
    assert isinstance(content_hash_col.type, String)
    assert content_hash_col.type.length == 64
    assert content_hash_col.unique is True
    assert content_hash_col.nullable is False

    content_col = table.c["content"]
    assert isinstance(content_col.type, Text)
    assert content_col.nullable is False

    metadata_col = table.c["metadata"]
    assert isinstance(metadata_col.type, JSONB)
    assert metadata_col.nullable is False
    assert DocumentChunk.__mapper__.columns["chunk_metadata"].name == "metadata"

    embedding_col = table.c["embedding"]
    assert isinstance(embedding_col.type, VECTOR)
    assert embedding_col.type.dim == settings.embedding_dim
    assert embedding_col.nullable is False

    hnsw_indexes = [idx for idx in table.indexes if idx.name == "ix_document_chunks_embedding_hnsw"]
    assert len(hnsw_indexes) == 1
    hnsw_index = hnsw_indexes[0]
    assert [col.name for col in hnsw_index.columns] == ["embedding"]
    pg_opts = hnsw_index.dialect_options["postgresql"]
    assert pg_opts["using"] == "hnsw"
    assert pg_opts["ops"] == {"embedding": "vector_cosine_ops"}
    assert pg_opts["with"] == {"m": 16, "ef_construction": 64}


def test_product_schema() -> None:
    table = Product.__table__

    assert table.name == "products"

    id_col = table.c["id"]
    assert isinstance(id_col.type, Integer)
    assert id_col.primary_key is True

    sku_col = table.c["sku"]
    assert isinstance(sku_col.type, String)
    assert sku_col.type.length == 64
    assert sku_col.unique is True
    assert sku_col.nullable is False

    name_col = table.c["name"]
    assert isinstance(name_col.type, String)
    assert name_col.type.length == 255
    assert name_col.nullable is False

    category_col = table.c["category"]
    assert isinstance(category_col.type, String)
    assert category_col.type.length == 100
    assert category_col.nullable is False
    assert category_col.index is True

    price_col = table.c["price"]
    assert isinstance(price_col.type, Numeric)
    assert price_col.type.precision == 10
    assert price_col.type.scale == 2
    assert price_col.nullable is False

    stock_qty_col = table.c["stock_qty"]
    assert isinstance(stock_qty_col.type, Integer)
    assert stock_qty_col.nullable is False
    assert stock_qty_col.default is not None
    assert stock_qty_col.default.arg == 0
    assert stock_qty_col.server_default is not None

    warranty_col = table.c["warranty_months"]
    assert isinstance(warranty_col.type, Integer)
    assert warranty_col.nullable is False
    assert warranty_col.default is not None
    assert warranty_col.default.arg == 12
    assert warranty_col.server_default is not None

    specs_col = table.c["specs"]
    assert isinstance(specs_col.type, JSONB)
    assert specs_col.nullable is False
    assert specs_col.default is not None
    assert callable(specs_col.default.arg)
    first_default = specs_col.default.arg(None)
    second_default = specs_col.default.arg(None)
    assert first_default == {}
    assert second_default == {}
    assert first_default is not second_default
    assert specs_col.server_default is not None


def test_order_status_enum_and_order_schema() -> None:
    assert issubclass(OrderStatus, StrEnum)
    expected_values = {"processing", "shipped", "delivered", "cancelled", "returned"}
    assert {member.value for member in OrderStatus} == expected_values

    table = Order.__table__
    assert table.name == "orders"

    id_col = table.c["id"]
    assert isinstance(id_col.type, Integer)
    assert id_col.primary_key is True

    order_number_col = table.c["order_number"]
    assert isinstance(order_number_col.type, String)
    assert order_number_col.type.length == 64
    assert order_number_col.unique is True
    assert order_number_col.nullable is False

    customer_id_col = table.c["customer_id"]
    assert isinstance(customer_id_col.type, String)
    assert customer_id_col.type.length == 128
    assert customer_id_col.nullable is False
    assert customer_id_col.index is True

    status_col = table.c["status"]
    assert isinstance(status_col.type, SAEnum)
    assert status_col.type.name == "order_status"
    assert set(status_col.type.enums) == expected_values
    assert all(value == value.lower() for value in status_col.type.enums)
    assert status_col.nullable is False

    tracking_col = table.c["tracking_number"]
    assert isinstance(tracking_col.type, String)
    assert tracking_col.type.length == 128
    assert tracking_col.nullable is True

    total_amount_col = table.c["total_amount"]
    assert isinstance(total_amount_col.type, Numeric)
    assert total_amount_col.type.precision == 10
    assert total_amount_col.type.scale == 2
    assert total_amount_col.nullable is False

    items_col = table.c["items"]
    assert isinstance(items_col.type, JSONB)
    assert items_col.nullable is False

    created_at_col = table.c["created_at"]
    assert isinstance(created_at_col.type, DateTime)
    assert created_at_col.type.timezone is True
    assert created_at_col.nullable is False
    assert created_at_col.server_default is not None

    delivered_at_col = table.c["delivered_at"]
    assert isinstance(delivered_at_col.type, DateTime)
    assert delivered_at_col.type.timezone is True
    assert delivered_at_col.nullable is True


def test_support_ticket_schema() -> None:
    table = SupportTicket.__table__

    assert table.name == "support_tickets"

    id_col = table.c["id"]
    assert isinstance(id_col.type, Integer)
    assert id_col.primary_key is True

    ticket_code_col = table.c["ticket_code"]
    assert isinstance(ticket_code_col.type, String)
    assert ticket_code_col.type.length == 64
    assert ticket_code_col.unique is True
    assert ticket_code_col.nullable is False

    thread_id_col = table.c["thread_id"]
    assert isinstance(thread_id_col.type, String)
    assert thread_id_col.type.length == 128
    assert thread_id_col.nullable is False
    assert thread_id_col.index is True

    customer_id_col = table.c["customer_id"]
    assert isinstance(customer_id_col.type, String)
    assert customer_id_col.type.length == 128
    assert customer_id_col.nullable is False
    assert customer_id_col.index is True

    order_number_col = table.c["order_number"]
    assert isinstance(order_number_col.type, String)
    assert order_number_col.type.length == 64
    assert order_number_col.nullable is True
    assert order_number_col.index is True
    assert len(order_number_col.foreign_keys) == 0

    category_col = table.c["category"]
    assert isinstance(category_col.type, String)
    assert category_col.type.length == 64
    assert category_col.nullable is False

    summary_col = table.c["summary"]
    assert isinstance(summary_col.type, Text)
    assert summary_col.nullable is False

    status_col = table.c["status"]
    assert isinstance(status_col.type, String)
    assert status_col.type.length == 32
    assert status_col.nullable is False
    assert status_col.default is not None
    assert status_col.default.arg == "open"
    assert status_col.server_default is not None

    created_at_col = table.c["created_at"]
    assert isinstance(created_at_col.type, DateTime)
    assert created_at_col.type.timezone is True
    assert created_at_col.nullable is False
    assert created_at_col.server_default is not None


def test_models_module_contains_no_hardcoded_db_urls() -> None:
    models_text = (REPO_ROOT / "app" / "db" / "models.py").read_text(encoding="utf-8")

    assert "postgresql://" not in models_text
    assert "postgresql+psycopg://" not in models_text
    assert "sqlite://" not in models_text
