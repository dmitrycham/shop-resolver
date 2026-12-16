from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict

__all__ = ["ProductResponse"]


class ProductResponse(BaseModel):
    """Domain response representation of a storefront catalog product."""

    model_config = ConfigDict(frozen=True)

    id: int
    sku: str
    name: str
    category: str
    price: Decimal
    stock_qty: int
    in_stock: bool
    warranty_months: int
    specs: dict[str, Any]
