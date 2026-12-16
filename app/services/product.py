import math
from decimal import Decimal
from typing import Protocol

from app.repositories.product import (
    DEFAULT_PRODUCT_SEARCH_LIMIT,
    MAX_PRODUCT_SEARCH_LIMIT,
    ProductRecord,
)
from app.schemas.product import ProductResponse

__all__ = [
    "DEFAULT_PRODUCT_SEARCH_LIMIT",
    "MAX_PRODUCT_SEARCH_LIMIT",
    "ProductRepositoryProtocol",
    "ProductService",
]


class ProductRepositoryProtocol(Protocol):
    """Repository contract required by ``ProductService``."""

    def search(
        self,
        *,
        query: str | None = None,
        category: str | None = None,
        max_price: Decimal | None = None,
        in_stock_only: bool = False,
        limit: int = DEFAULT_PRODUCT_SEARCH_LIMIT,
    ) -> list[ProductRecord]: ...

    def get_by_sku(self, sku: str) -> ProductRecord | None: ...


def _normalize_optional_text(value: str | None, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string or None.")
    stripped = value.strip()
    return stripped or None


def _normalize_max_price(max_price: Decimal | float | int | None) -> Decimal | None:
    if max_price is None:
        return None
    if isinstance(max_price, bool):
        raise ValueError("max_price must be a finite non-negative number.")
    if isinstance(max_price, Decimal):
        converted = max_price
    elif isinstance(max_price, int):
        converted = Decimal(max_price)
    elif isinstance(max_price, float):
        if not math.isfinite(max_price):
            raise ValueError("max_price must be a finite non-negative number.")
        converted = Decimal(str(max_price))
    else:
        raise ValueError("max_price must be a finite non-negative number.")

    if not converted.is_finite() or converted < Decimal("0.00"):
        raise ValueError("max_price must be a finite non-negative number.")
    return converted


def _validate_limit(limit: int) -> int:
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
        or limit > MAX_PRODUCT_SEARCH_LIMIT
    ):
        raise ValueError(f"limit must be an integer between 1 and {MAX_PRODUCT_SEARCH_LIMIT}.")
    return limit


def _validate_in_stock_only(in_stock_only: bool) -> bool:
    if not isinstance(in_stock_only, bool):
        raise ValueError("in_stock_only must be a boolean.")
    return in_stock_only


def _validate_non_blank(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-blank string.")
    return value.strip()


class ProductService:
    """HTTP-agnostic service for searching and retrieving storefront products."""

    def __init__(self, repository: ProductRepositoryProtocol) -> None:
        self._repository = repository

    @staticmethod
    def _to_response(record: ProductRecord) -> ProductResponse:
        return ProductResponse(
            id=record.id,
            sku=record.sku,
            name=record.name,
            category=record.category,
            price=record.price,
            stock_qty=record.stock_qty,
            in_stock=record.stock_qty > 0,
            warranty_months=record.warranty_months,
            specs=dict(record.specs),
        )

    def search_products(
        self,
        query: str | None = None,
        *,
        category: str | None = None,
        max_price: Decimal | float | int | None = None,
        in_stock_only: bool = False,
        limit: int = DEFAULT_PRODUCT_SEARCH_LIMIT,
    ) -> list[ProductResponse]:
        """Search the product catalog with normalized filters."""
        normalized_query = _normalize_optional_text(query, field_name="query")
        normalized_category = _normalize_optional_text(category, field_name="category")
        normalized_max_price = _normalize_max_price(max_price)
        validated_in_stock_only = _validate_in_stock_only(in_stock_only)
        validated_limit = _validate_limit(limit)

        records = self._repository.search(
            query=normalized_query,
            category=normalized_category,
            max_price=normalized_max_price,
            in_stock_only=validated_in_stock_only,
            limit=validated_limit,
        )
        return [self._to_response(record) for record in records]

    def get_product_by_sku(self, sku: str) -> ProductResponse | None:
        """Look up a single product by SKU."""
        normalized_sku = _validate_non_blank(sku, field_name="sku")
        record = self._repository.get_by_sku(normalized_sku)
        return self._to_response(record) if record is not None else None
