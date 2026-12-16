from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from sqlalchemy import Text, case, cast, func, or_, select
from sqlalchemy.orm import Session

from app.db.models import Product
from app.db.session import SessionLocal

__all__ = [
    "DEFAULT_PRODUCT_SEARCH_LIMIT",
    "MAX_PRODUCT_SEARCH_LIMIT",
    "ProductRecord",
    "ProductRepository",
]

DEFAULT_PRODUCT_SEARCH_LIMIT = 10
MAX_PRODUCT_SEARCH_LIMIT = 50


@dataclass(frozen=True)
class ProductRecord:
    """Immutable database snapshot of a storefront catalog product."""

    id: int
    sku: str
    name: str
    category: str
    price: Decimal
    stock_qty: int
    warranty_months: int
    specs: dict[str, Any]


def _escape_like_pattern(term: str) -> str:
    """Escape SQL LIKE/ILIKE metacharacters using backslash as the escape character."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _validate_limit(limit: int) -> int:
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
        or limit > MAX_PRODUCT_SEARCH_LIMIT
    ):
        raise ValueError(f"limit must be an integer between 1 and {MAX_PRODUCT_SEARCH_LIMIT}.")
    return limit


def _validate_max_price(max_price: Decimal | None) -> Decimal | None:
    if max_price is None:
        return None
    if (
        not isinstance(max_price, Decimal)
        or not max_price.is_finite()
        or max_price < Decimal("0.00")
    ):
        raise ValueError("max_price must be a finite non-negative Decimal.")
    return max_price


def _validate_in_stock_only(in_stock_only: bool) -> bool:
    if not isinstance(in_stock_only, bool):
        raise ValueError("in_stock_only must be a boolean.")
    return in_stock_only


def _validate_non_blank(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-blank string.")
    return value.strip()


class ProductRepository:
    """Data access layer for querying the storefront ``products`` catalog."""

    def __init__(self, session_factory: Callable[[], Session] = SessionLocal) -> None:
        self._session_factory = session_factory

    @staticmethod
    def _to_record(product: Product) -> ProductRecord:
        specs_copy = dict(product.specs) if isinstance(product.specs, Mapping) else {}
        return ProductRecord(
            id=product.id,
            sku=product.sku,
            name=product.name,
            category=product.category,
            price=product.price,
            stock_qty=product.stock_qty,
            warranty_months=product.warranty_months,
            specs=specs_copy,
        )

    def search(
        self,
        *,
        query: str | None = None,
        category: str | None = None,
        max_price: Decimal | None = None,
        in_stock_only: bool = False,
        limit: int = DEFAULT_PRODUCT_SEARCH_LIMIT,
    ) -> list[ProductRecord]:
        """Search products with parameterized filters and deterministic ordering."""
        if query is not None and not isinstance(query, str):
            raise ValueError("query must be a string or None.")
        if category is not None and not isinstance(category, str):
            raise ValueError("category must be a string or None.")

        validated_limit = _validate_limit(limit)
        validated_max_price = _validate_max_price(max_price)
        validated_in_stock_only = _validate_in_stock_only(in_stock_only)

        stmt = select(Product)

        if query is not None and query.strip():
            for token in query.strip().split():
                pattern = f"%{_escape_like_pattern(token)}%"
                stmt = stmt.where(
                    or_(
                        Product.name.ilike(pattern, escape="\\"),
                        Product.sku.ilike(pattern, escape="\\"),
                        Product.category.ilike(pattern, escape="\\"),
                        cast(Product.specs, Text).ilike(pattern, escape="\\"),
                    )
                )

        if category is not None and category.strip():
            stmt = stmt.where(func.lower(Product.category) == category.strip().lower())

        if validated_max_price is not None:
            stmt = stmt.where(Product.price <= validated_max_price)

        if validated_in_stock_only:
            stmt = stmt.where(Product.stock_qty > 0)

        stmt = stmt.order_by(
            case((Product.stock_qty > 0, 0), else_=1),
            Product.price.asc(),
            Product.sku.asc(),
        ).limit(validated_limit)

        with self._session_factory() as session:
            rows = session.scalars(stmt).all()
        return [self._to_record(row) for row in rows]

    def get_by_sku(self, sku: str) -> ProductRecord | None:
        """Fetch a single product by case-insensitive SKU."""
        normalized_sku = _validate_non_blank(sku, field_name="sku")
        stmt = select(Product).where(func.lower(Product.sku) == normalized_sku.lower())
        with self._session_factory() as session:
            row = session.scalars(stmt).first()
        return self._to_record(row) if row is not None else None
