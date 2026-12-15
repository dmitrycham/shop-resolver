from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.db.models import Order, OrderStatus, Product
from app.db.session import SessionLocal

__all__ = [
    "OrderSeed",
    "ProductSeed",
    "SeedSummary",
    "build_seed_orders",
    "build_seed_products",
    "seed_database",
]


@dataclass(frozen=True)
class ProductSeed:
    """Immutable seed specification for a catalog product."""

    sku: str
    name: str
    category: str
    price: Decimal
    stock_qty: int
    warranty_months: int
    specs: dict[str, Any]


@dataclass(frozen=True)
class OrderSeed:
    """Immutable seed specification for a customer order."""

    order_number: str
    customer_id: str
    status: OrderStatus
    tracking_number: str | None
    total_amount: Decimal
    items: list[dict[str, Any]]
    created_at: datetime
    delivered_at: datetime | None


@dataclass(frozen=True)
class SeedSummary:
    """Row counts reported after executing an idempotent seed transaction."""

    products_total: int
    products_inserted: int
    products_skipped: int
    orders_total: int
    orders_inserted: int
    orders_skipped: int


def _ensure_aware_datetime(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be a timezone-aware datetime.")
    return value


def _resolve_reference_time(reference_time: datetime | None) -> datetime:
    if reference_time is None:
        return datetime.now(UTC)
    aware = _ensure_aware_datetime(reference_time, field_name="reference_time")
    return aware.astimezone(UTC)


def _validate_products(products: Sequence[ProductSeed]) -> None:
    seen_skus: set[str] = set()
    for product in products:
        if not product.sku.strip():
            raise ValueError("Product sku must be a non-blank string.")
        if not product.name.strip():
            raise ValueError(f"Product name for {product.sku!r} must be a non-blank string.")
        if not product.category.strip():
            raise ValueError(f"Product category for {product.sku!r} must be a non-blank string.")
        if product.sku in seen_skus:
            raise ValueError(f"Duplicate product sku in seed batch: {product.sku!r}.")
        seen_skus.add(product.sku)

        if not product.price.is_finite() or product.price <= Decimal("0.00"):
            raise ValueError(f"Product price for {product.sku!r} must be positive.")
        if isinstance(product.stock_qty, bool) or product.stock_qty < 0:
            raise ValueError(f"Product stock_qty for {product.sku!r} must be non-negative.")
        if isinstance(product.warranty_months, bool) or product.warranty_months <= 0:
            raise ValueError(f"Product warranty_months for {product.sku!r} must be positive.")


def _validate_orders(orders: Sequence[OrderSeed]) -> None:
    seen_order_numbers: set[str] = set()
    for order in orders:
        if not order.order_number.strip():
            raise ValueError("Order order_number must be a non-blank string.")
        if not order.customer_id.strip():
            raise ValueError(
                f"Order customer_id for {order.order_number!r} must be a non-blank string."
            )
        if order.order_number in seen_order_numbers:
            raise ValueError(f"Duplicate order_number in seed batch: {order.order_number!r}.")
        seen_order_numbers.add(order.order_number)

        if not order.items:
            raise ValueError(f"Order {order.order_number!r} must contain at least one item.")
        if not order.total_amount.is_finite() or order.total_amount <= Decimal("0.00"):
            raise ValueError(f"Order total_amount for {order.order_number!r} must be positive.")

        created_at = _ensure_aware_datetime(
            order.created_at,
            field_name=f"orders[{order.order_number!r}].created_at",
        )
        delivered_at: datetime | None = None
        if order.delivered_at is not None:
            delivered_at = _ensure_aware_datetime(
                order.delivered_at,
                field_name=f"orders[{order.order_number!r}].delivered_at",
            )
            if delivered_at < created_at:
                raise ValueError(
                    f"Order {order.order_number!r} delivered_at cannot be earlier than created_at."
                )

        if order.status is OrderStatus.DELIVERED and delivered_at is None:
            raise ValueError(f"Delivered order {order.order_number!r} must specify delivered_at.")
        if (
            order.status
            in (
                OrderStatus.PROCESSING,
                OrderStatus.SHIPPED,
                OrderStatus.CANCELLED,
            )
            and delivered_at is not None
        ):
            raise ValueError(
                f"Order {order.order_number!r} with status {order.status.value!r} "
                "must not specify delivered_at."
            )


def build_seed_products() -> tuple[ProductSeed, ...]:
    """Return a fresh tuple of 18 realistic storefront catalog products."""
    return (
        # Audio (4 items, 12-month warranty)
        ProductSeed(
            sku="SR-AUD-101",
            name="AeroSound Pulse ANC Pro Wireless Headphones",
            category="audio",
            price=Decimal("249.99"),
            stock_qty=24,
            warranty_months=12,
            specs={
                "drivers": "40 mm custom titanium-coated dynamic",
                "anc_db": 45,
                "bluetooth": "5.4",
                "multipoint": True,
                "codecs": ["SBC", "AAC", "LDAC"],
                "battery_anc_hours": 42,
                "battery_normal_hours": 60,
                "water_resistance": "IPX4",
                "weight_g": 255,
            },
        ),
        ProductSeed(
            sku="SR-AUD-102",
            name="AeroSound AirDots Mini True Wireless Earbuds",
            category="audio",
            price=Decimal("79.99"),
            stock_qty=42,
            warranty_months=12,
            specs={
                "drivers": "10 mm dynamic",
                "anc": True,
                "bluetooth": "5.3",
                "battery_hours": 28,
                "water_resistance": "IPX5",
                "charging": "USB-C + Qi wireless",
            },
        ),
        ProductSeed(
            sku="SR-AUD-103",
            name="SonicWave Studio Pro Bluetooth Speaker",
            category="audio",
            price=Decimal("149.99"),
            stock_qty=15,
            warranty_months=12,
            specs={
                "output_watts": 40,
                "bluetooth": "5.3",
                "battery_hours": 18,
                "water_resistance": "IP67",
                "aux_in": True,
                "weight_g": 980,
            },
        ),
        ProductSeed(
            sku="SR-AUD-104",
            name="ClearVoice USB-C Condenser Desk Microphone",
            category="audio",
            price=Decimal("119.00"),
            stock_qty=0,
            warranty_months=12,
            specs={
                "capsule": "14 mm electret condenser",
                "polar_pattern": "cardioid",
                "sample_rate_khz": 96,
                "bit_depth": 24,
                "interface": "USB-C",
                "headphone_monitoring": True,
            },
        ),
        # Laptops (3 items, 24-month warranty)
        ProductSeed(
            sku="SR-LAP-201",
            name="NovaBook Pro 14 Laptop",
            category="laptops",
            price=Decimal("1499.00"),
            stock_qty=11,
            warranty_months=24,
            specs={
                "display": "14.0-inch 2.8K 120Hz OLED",
                "cpu": "12-core mobile processor",
                "ram_gb": 16,
                "storage_gb": 512,
                "ports": [
                    "2x Thunderbolt 4",
                    "HDMI 2.1",
                    "USB-A 3.2 Gen 2",
                    "SD UHS-II",
                ],
                "wireless": "Wi-Fi 7, Bluetooth 5.4",
                "battery_wh": 75,
                "weight_kg": 1.38,
            },
        ),
        ProductSeed(
            sku="SR-LAP-202",
            name="NovaBook Air 13 Ultrabook",
            category="laptops",
            price=Decimal("999.00"),
            stock_qty=18,
            warranty_months=24,
            specs={
                "display": "13.3-inch 2.5K 60Hz IPS",
                "cpu": "10-core mobile processor",
                "ram_gb": 16,
                "storage_gb": 512,
                "ports": ["2x Thunderbolt 4", "3.5 mm audio"],
                "wireless": "Wi-Fi 6E, Bluetooth 5.3",
                "battery_wh": 58,
                "weight_kg": 1.12,
            },
        ),
        ProductSeed(
            sku="SR-LAP-203",
            name="NovaBook Studio 16 Creator Laptop",
            category="laptops",
            price=Decimal("2199.00"),
            stock_qty=3,
            warranty_months=24,
            specs={
                "display": "16.0-inch 3.2K 120Hz Mini-LED",
                "cpu": "16-core creator processor",
                "ram_gb": 32,
                "storage_gb": 1024,
                "ports": [
                    "2x Thunderbolt 4",
                    "HDMI 2.1",
                    "2x USB-A 3.2 Gen 2",
                    "SD UHS-II",
                ],
                "wireless": "Wi-Fi 7, Bluetooth 5.4",
                "battery_wh": 96,
                "weight_kg": 1.89,
            },
        ),
        # Monitors (3 items, 24-month warranty)
        ProductSeed(
            sku="SR-MON-401",
            name="LuminaView 27 4K USB-C Monitor",
            category="monitors",
            price=Decimal("449.99"),
            stock_qty=9,
            warranty_months=24,
            specs={
                "size_inches": 27,
                "resolution": "3840x2160",
                "panel": "IPS",
                "refresh_hz": 60,
                "usb_c_pd_w": 90,
                "ports": ["USB-C 90W PD", "2x HDMI 2.0", "DisplayPort 1.4"],
                "vesa_mm": "100x100",
            },
        ),
        ProductSeed(
            sku="SR-MON-402",
            name="LuminaView 34 Ultrawide QHD Curved Monitor",
            category="monitors",
            price=Decimal("649.00"),
            stock_qty=5,
            warranty_months=24,
            specs={
                "size_inches": 34,
                "resolution": "3440x1440",
                "panel": "VA Curved 1500R",
                "refresh_hz": 144,
                "usb_c_pd_w": 65,
                "ports": ["USB-C 65W PD", "2x HDMI 2.0", "DisplayPort 1.4"],
                "vesa_mm": "100x100",
            },
        ),
        ProductSeed(
            sku="SR-MON-403",
            name="LuminaView 24 Full HD IPS Office Monitor",
            category="monitors",
            price=Decimal("179.99"),
            stock_qty=0,
            warranty_months=24,
            specs={
                "size_inches": 24,
                "resolution": "1920x1080",
                "panel": "IPS",
                "refresh_hz": 75,
                "ports": ["HDMI 1.4", "DisplayPort 1.2"],
                "vesa_mm": "100x100",
            },
        ),
        # Peripherals (4 items, 12-month warranty)
        ProductSeed(
            sku="SR-PER-501",
            name="TactilePro 75 Wireless Mechanical Keyboard",
            category="peripherals",
            price=Decimal("139.99"),
            stock_qty=27,
            warranty_months=12,
            specs={
                "layout": "75%",
                "switches": "Hot-swappable tactile",
                "connectivity": ["2.4 GHz", "Bluetooth 5.3", "USB-C"],
                "keycaps": "Double-shot PBT",
                "backlight": "White LED",
                "battery_mah": 4000,
            },
        ),
        ProductSeed(
            sku="SR-PER-502",
            name="GlideMaster Ergo Pro Wireless Mouse",
            category="peripherals",
            price=Decimal("69.99"),
            stock_qty=35,
            warranty_months=12,
            specs={
                "sensor_dpi": 8000,
                "buttons": 7,
                "connectivity": ["2.4 GHz", "Bluetooth 5.3", "USB-C"],
                "battery_days": 70,
                "weight_g": 102,
            },
        ),
        ProductSeed(
            sku="SR-PER-503",
            name="CrystalCam 4K HDR USB-C Webcam",
            category="peripherals",
            price=Decimal("129.99"),
            stock_qty=19,
            warranty_months=12,
            specs={
                "resolution": "4K @ 30fps / 1080p @ 60fps",
                "hdr": True,
                "fov_degrees": 90,
                "microphones": "Dual stereo beamforming",
                "privacy_shutter": True,
                "interface": "USB-C",
            },
        ),
        ProductSeed(
            sku="SR-PER-504",
            name="HyperDock 11-in-1 Thunderbolt 4 Docking Station",
            category="peripherals",
            price=Decimal("229.00"),
            stock_qty=8,
            warranty_months=12,
            specs={
                "host_interface": "Thunderbolt 4 (40 Gbps)",
                "host_charging_w": 96,
                "video_support": "Dual 4K @ 60Hz or Single 8K @ 30Hz",
                "ports": [
                    "3x Thunderbolt 4",
                    "3x USB-A 3.2 Gen 2",
                    "2.5Gb Ethernet",
                    "SD UHS-II",
                    "3.5 mm audio",
                ],
            },
        ),
        # Accessories (4 items, 18-month VoltCore power / 12-month general)
        ProductSeed(
            sku="SR-ACC-301",
            name="VoltCore 20K PD100 Power Bank",
            category="accessories",
            price=Decimal("89.99"),
            stock_qty=38,
            warranty_months=18,
            specs={
                "capacity_mah": 20000,
                "capacity_wh": 74,
                "max_output_w": 100,
                "ports": ["USB-C1 100W PD", "USB-C2 45W PD", "USB-A 18W QC3.0"],
                "display": "0.96-inch OLED",
                "tsa_compliant": True,
                "weight_g": 420,
            },
        ),
        ProductSeed(
            sku="SR-ACC-302",
            name="VoltCore 100W 3-Port GaN Wall Charger",
            category="accessories",
            price=Decimal("54.99"),
            stock_qty=50,
            warranty_months=18,
            specs={
                "max_output_w": 100,
                "technology": "GaN",
                "ports": ["2x USB-C PD 3.0", "1x USB-A QC 3.0"],
                "foldable_prongs": True,
                "weight_g": 195,
            },
        ),
        ProductSeed(
            sku="SR-ACC-303",
            name="ShieldCase 14 Hardshell Laptop Sleeve",
            category="accessories",
            price=Decimal("34.99"),
            stock_qty=64,
            warranty_months=12,
            specs={
                "fits_up_to_inches": 14,
                "material": "Water-resistant EVA hardshell",
                "lining": "Microfiber fleece",
                "accessory_pocket": True,
                "weight_g": 310,
            },
        ),
        ProductSeed(
            sku="SR-ACC-304",
            name="FlexLink 240W Braided USB-C Cable (2m)",
            category="accessories",
            price=Decimal("19.99"),
            stock_qty=85,
            warranty_months=12,
            specs={
                "length_m": 2.0,
                "max_power_w": 240,
                "usb_standard": "USB-C PD 3.1 EPR",
                "e_marker": True,
                "jacket": "Double-braided nylon",
            },
        ),
    )


def _build_order_items(
    catalog_by_sku: Mapping[str, ProductSeed],
    lines: Sequence[tuple[str, int]],
) -> tuple[list[dict[str, Any]], Decimal]:
    items: list[dict[str, Any]] = []
    total = Decimal("0.00")
    for sku, qty in lines:
        if isinstance(qty, bool) or qty <= 0:
            raise ValueError(f"Order line quantity for {sku!r} must be positive.")
        product = catalog_by_sku[sku]
        items.append(
            {
                "sku": product.sku,
                "name": product.name,
                "qty": qty,
                "unit_price": f"{product.price:.2f}",
            }
        )
        total += product.price * qty
    return items, total


def build_seed_orders(*, reference_time: datetime | None = None) -> tuple[OrderSeed, ...]:
    """Return a fresh tuple of 10 realistic customer orders across all OrderStatus values."""
    now = _resolve_reference_time(reference_time)
    catalog_by_sku = {product.sku: product for product in build_seed_products()}

    order_specs: tuple[
        tuple[
            str,
            str,
            OrderStatus,
            str | None,
            datetime,
            datetime | None,
            tuple[tuple[str, int], ...],
        ],
        ...,
    ] = (
        (
            "SR-2026-1001",
            "user-42",
            OrderStatus.DELIVERED,
            "1Z999AA10123456784",
            now - timedelta(days=6),
            now - timedelta(days=3),
            (("SR-AUD-101", 1), ("SR-ACC-304", 1)),
        ),
        (
            "SR-2026-1002",
            "cust-101",
            OrderStatus.DELIVERED,
            "1Z999AA10123456785",
            now - timedelta(days=14),
            now - timedelta(days=10),
            (("SR-LAP-201", 1),),
        ),
        (
            "SR-2026-1003",
            "cust-102",
            OrderStatus.DELIVERED,
            "9400111899223100001003",
            now - timedelta(days=26),
            now - timedelta(days=22),
            (("SR-ACC-301", 1), ("SR-ACC-302", 1)),
        ),
        (
            "SR-2026-1004",
            "user-42",
            OrderStatus.DELIVERED,
            "789012345678",
            now - timedelta(days=50),
            now - timedelta(days=45),
            (("SR-MON-401", 1),),
        ),
        (
            "SR-2026-1005",
            "cust-101",
            OrderStatus.SHIPPED,
            "1Z999AA10123456789",
            now - timedelta(days=2),
            None,
            (("SR-PER-501", 1), ("SR-PER-502", 1)),
        ),
        (
            "SR-2026-1006",
            "cust-103",
            OrderStatus.SHIPPED,
            "789012345699",
            now - timedelta(days=1),
            None,
            (("SR-LAP-202", 1), ("SR-ACC-303", 1)),
        ),
        (
            "SR-2026-1007",
            "user-42",
            OrderStatus.PROCESSING,
            None,
            now - timedelta(hours=6),
            None,
            (("SR-PER-504", 1),),
        ),
        (
            "SR-2026-1008",
            "cust-104",
            OrderStatus.PROCESSING,
            None,
            now - timedelta(hours=12),
            None,
            (("SR-AUD-102", 2),),
        ),
        (
            "SR-2026-1009",
            "cust-103",
            OrderStatus.CANCELLED,
            None,
            now - timedelta(days=18),
            None,
            (("SR-MON-402", 1),),
        ),
        (
            "SR-2026-1010",
            "cust-102",
            OrderStatus.RETURNED,
            "9400111899223100001010",
            now - timedelta(days=35),
            now - timedelta(days=31),
            (("SR-AUD-103", 1), ("SR-PER-503", 1)),
        ),
    )

    orders: list[OrderSeed] = []
    for (
        order_number,
        customer_id,
        status,
        tracking_number,
        created_at,
        delivered_at,
        lines,
    ) in order_specs:
        items, total_amount = _build_order_items(catalog_by_sku, lines)
        orders.append(
            OrderSeed(
                order_number=order_number,
                customer_id=customer_id,
                status=status,
                tracking_number=tracking_number,
                total_amount=total_amount,
                items=items,
                created_at=created_at,
                delivered_at=delivered_at,
            )
        )
    return tuple(orders)


def _insert_products(session: Session, products: Sequence[ProductSeed]) -> int:
    if not products:
        return 0
    values = [
        {
            "sku": product.sku,
            "name": product.name,
            "category": product.category,
            "price": product.price,
            "stock_qty": product.stock_qty,
            "warranty_months": product.warranty_months,
            "specs": dict(product.specs),
        }
        for product in products
    ]
    stmt = (
        pg_insert(Product)
        .values(values)
        .on_conflict_do_nothing(index_elements=["sku"])
        .returning(Product.sku)
    )
    return len(session.execute(stmt).all())


def _insert_orders(session: Session, orders: Sequence[OrderSeed]) -> int:
    if not orders:
        return 0
    values = [
        {
            "order_number": order.order_number,
            "customer_id": order.customer_id,
            "status": order.status,
            "tracking_number": order.tracking_number,
            "total_amount": order.total_amount,
            "items": [dict(item) for item in order.items],
            "created_at": order.created_at,
            "delivered_at": order.delivered_at,
        }
        for order in orders
    ]
    stmt = (
        pg_insert(Order)
        .values(values)
        .on_conflict_do_nothing(index_elements=["order_number"])
        .returning(Order.order_number)
    )
    return len(session.execute(stmt).all())


def seed_database(
    session_factory: Callable[[], Session] = SessionLocal,
    *,
    reference_time: datetime | None = None,
    products: Sequence[ProductSeed] | None = None,
    orders: Sequence[OrderSeed] | None = None,
) -> SeedSummary:
    """Idempotently seed catalog products and orders within a single database transaction."""
    resolved_reference_time = (
        _resolve_reference_time(reference_time) if reference_time is not None else None
    )
    product_seeds = tuple(products) if products is not None else build_seed_products()
    order_seeds = (
        tuple(orders)
        if orders is not None
        else build_seed_orders(reference_time=resolved_reference_time)
    )

    _validate_products(product_seeds)
    _validate_orders(order_seeds)

    with session_factory() as session, session.begin():
        products_inserted = _insert_products(session, product_seeds)
        orders_inserted = _insert_orders(session, order_seeds)

    products_total = len(product_seeds)
    orders_total = len(order_seeds)
    return SeedSummary(
        products_total=products_total,
        products_inserted=products_inserted,
        products_skipped=products_total - products_inserted,
        orders_total=orders_total,
        orders_inserted=orders_inserted,
        orders_skipped=orders_total - orders_inserted,
    )
