"""
Доменні інструменти (tools) із формальними Pydantic v2 схемами, field_validator,
стандартизованим JSON-виходом {status, data/error} та fallback-стратегією.
"""

from __future__ import annotations

import copy
import json
import re
from datetime import datetime, timezone
from typing import Any, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, field_validator

from src.knowledge_base import get_knowledge_base

# =============================================================================
# Демонстраційна база даних інтернет-магазину (in-memory сховище з можливістю скидання)
# =============================================================================

_INITIAL_ORDERS_DB: dict[str, dict[str, Any]] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "customer_name": "Олена Коваленко",
        "customer_tier": "vip",
        "sku": "SKU-LAP2025",
        "product_name": "Ноутбук Ultrabook Pro 14",
        "category": "electronics",
        "amount_uah": 32000.0,
        "status": "delivered",
        "days_since_delivery": 5,
        "warehouse": "kyiv",
        "payment_method": "original_card",
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "customer_name": "Максим Шевченко",
        "customer_tier": "standard",
        "sku": "SKU-HDP500",
        "product_name": "Бездротові навушники SoundMax",
        "category": "electronics",
        "amount_uah": 4500.0,
        "status": "delivered",
        "days_since_delivery": 10,
        "warehouse": "lviv",
        "payment_method": "original_card",
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "customer_name": "Ірина Мельник",
        "customer_tier": "standard",
        "sku": "SKU-HYG101",
        "product_name": "Електрична зубна щітка CleanPro",
        "category": "hygiene",
        "amount_uah": 1800.0,
        "status": "delivered",
        "days_since_delivery": 3,
        "warehouse": "odesa",
        "payment_method": "original_card",
    },
    "ORD-1004": {
        "order_id": "ORD-1004",
        "customer_name": "Андрій Бондаренко",
        "customer_tier": "vip",
        "sku": "SKU-MON32K",
        "product_name": "Монітор 4K Studio 32\"",
        "category": "electronics",
        "amount_uah": 18500.0,
        "status": "delivered",
        "days_since_delivery": 22,
        "warehouse": "dnipro",
        "payment_method": "bank_transfer",
    },
    "ORD-1005": {
        "order_id": "ORD-1005",
        "customer_name": "Наталія Ткаченко",
        "customer_tier": "standard",
        "sku": "SKU-KEY900",
        "product_name": "Механічна клавіатура Tactile RGB",
        "category": "electronics",
        "amount_uah": 3200.0,
        "status": "refunded",
        "days_since_delivery": 7,
        "warehouse": "kyiv",
        "payment_method": "original_card",
    },
}

# Залишки товарів на складах.
# Склад 'odesa' імітує тимчасову недоступність основного API (для демонстрації fallback-стратегії!).
_INITIAL_INVENTORY_PRIMARY_DB: dict[str, dict[str, int | None]] = {
    "SKU-LAP2025": {"kyiv": 0, "lviv": 3, "odesa": None, "dnipro": 1},
    "SKU-HDP500": {"kyiv": 12, "lviv": 5, "odesa": None, "dnipro": 4},
    "SKU-HYG101": {"kyiv": 20, "lviv": 8, "odesa": None, "dnipro": 6},
    "SKU-MON32K": {"kyiv": 2, "lviv": 0, "odesa": None, "dnipro": 0},
    "SKU-KEY900": {"kyiv": 0, "lviv": 0, "odesa": None, "dnipro": 0},
}

# Резервне джерело складського обліку (використовується у fallback-стратегії)
_INITIAL_INVENTORY_BACKUP_DB: dict[str, dict[str, int]] = {
    "SKU-LAP2025": {"kyiv": 0, "lviv": 3, "odesa": 2, "dnipro": 1},
    "SKU-HDP500": {"kyiv": 12, "lviv": 5, "odesa": 7, "dnipro": 4},
    "SKU-HYG101": {"kyiv": 20, "lviv": 8, "odesa": 9, "dnipro": 6},
    "SKU-MON32K": {"kyiv": 2, "lviv": 0, "odesa": 1, "dnipro": 0},
    "SKU-KEY900": {"kyiv": 0, "lviv": 0, "odesa": 0, "dnipro": 0},
}

ORDERS_DB: dict[str, dict[str, Any]] = copy.deepcopy(_INITIAL_ORDERS_DB)
INVENTORY_PRIMARY_DB: dict[str, dict[str, int | None]] = copy.deepcopy(_INITIAL_INVENTORY_PRIMARY_DB)
INVENTORY_BACKUP_DB: dict[str, dict[str, int]] = copy.deepcopy(_INITIAL_INVENTORY_BACKUP_DB)
REFUND_LEDGER: list[dict[str, Any]] = []


def reset_mock_databases() -> None:
    """Скидає демонстраційні бази даних до початкового стану (корисно для тестів і демо)."""
    ORDERS_DB.clear()
    ORDERS_DB.update(copy.deepcopy(_INITIAL_ORDERS_DB))
    INVENTORY_PRIMARY_DB.clear()
    INVENTORY_PRIMARY_DB.update(copy.deepcopy(_INITIAL_INVENTORY_PRIMARY_DB))
    INVENTORY_BACKUP_DB.clear()
    INVENTORY_BACKUP_DB.update(copy.deepcopy(_INITIAL_INVENTORY_BACKUP_DB))
    REFUND_LEDGER.clear()


def _json_ok(data: dict[str, Any]) -> str:
    """Формує стандартизовану JSON-відповідь успішного виконання інструменту."""
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def _json_error(message: str, code: str = "TOOL_ERROR", details: dict[str, Any] | None = None) -> str:
    """Формує стандартизовану JSON-відповідь помилки інструменту."""
    payload: dict[str, Any] = {
        "status": "error",
        "error": {"code": code, "message": message},
    }
    if details:
        payload["error"]["details"] = details
    return json.dumps(payload, ensure_ascii=False)


# =============================================================================
# Pydantic v2 схеми вхідних аргументів інструментів із field_validator
# =============================================================================

ALLOWED_WAREHOUSES = {"kyiv", "lviv", "odesa", "dnipro", "all"}
ALLOWED_KB_CATEGORIES = {
    "returns",
    "vip",
    "restrictions",
    "warranty",
    "shipping",
    "finance",
    "security",
    "support",
}


class OrderDetailsInput(BaseModel):
    """Схема валідації для інструменту отримання інформації про замовлення."""

    order_id: str = Field(
        ...,
        description="Унікальний ідентифікатор замовлення у форматі ORD-XXXX (наприклад, ORD-1001).",
    )

    @field_validator("order_id")
    @classmethod
    def validate_order_id(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not re.fullmatch(r"ORD-\d{4,6}", normalized):
            raise ValueError(
                f"Некоректний формат order_id '{value}'. Очікується формат ORD-XXXX (4–6 цифр)."
            )
        return normalized


class CheckInventoryInput(BaseModel):
    """Схема валідації для інструменту перевірки залишків товару на складах."""

    sku: str = Field(
        ...,
        description="Артикул товару у форматі SKU-XXXXXX (наприклад, SKU-LAP2025).",
    )
    warehouse: str = Field(
        default="all",
        description="Код складу: kyiv, lviv, odesa, dnipro або all (усі склади).",
    )

    @field_validator("sku")
    @classmethod
    def validate_sku(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not re.fullmatch(r"SKU-[A-Z0-9]{3,10}", normalized):
            raise ValueError(
                f"Некоректний формат SKU '{value}'. Очікується формат SKU-XXX (3–10 латинських літер/цифр)."
            )
        return normalized

    @field_validator("warehouse")
    @classmethod
    def validate_warehouse(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in ALLOWED_WAREHOUSES:
            raise ValueError(
                f"Невідомий склад '{value}'. Дозволені значення: {', '.join(sorted(ALLOWED_WAREHOUSES))}."
            )
        return normalized


class CalculateRefundInput(BaseModel):
    """Схема валідації для розрахунку допустимості та суми повернення коштів."""

    order_id: str = Field(
        ...,
        description="Ідентифікатор замовлення у форматі ORD-XXXX.",
    )
    reason: Literal[
        "damaged",
        "wrong_item",
        "not_as_described",
        "changed_mind",
        "late_delivery",
    ] = Field(
        ...,
        description=(
            "Причина звернення: damaged (пошкоджений), wrong_item (не той товар), "
            "not_as_described (не відповідає опису), changed_mind (передумав), late_delivery (затримка доставки)."
        ),
    )
    preferred_method: Literal["original_card", "store_credit", "bank_transfer"] = Field(
        default="original_card",
        description="Бажаний спосіб повернення коштів: original_card, store_credit або bank_transfer.",
    )

    @field_validator("order_id")
    @classmethod
    def validate_order_id(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not re.fullmatch(r"ORD-\d{4,6}", normalized):
            raise ValueError(
                f"Некоректний формат order_id '{value}'. Очікується формат ORD-XXXX."
            )
        return normalized


class SearchKnowledgeBaseInput(BaseModel):
    """Схема валідації для Agentic RAG пошуку у базі знань ChromaDB."""

    query: str = Field(
        ...,
        min_length=3,
        max_length=300,
        description="Пошуковий запит українською або англійською мовою щодо правил магазину.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Кількість найбільш релевантних документів для повернення (від 1 до 8).",
    )
    category: str | None = Field(
        default=None,
        description=(
            "Опціональна категорія для фільтрації: returns, vip, restrictions, warranty, "
            "shipping, finance, security, support."
        ),
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Пошуковий запит повинен містити щонайменше 3 непробільні символи.")
        return cleaned

    @field_validator("category")
    @classmethod
    def validate_category(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        normalized = value.strip().lower()
        if normalized not in ALLOWED_KB_CATEGORIES:
            raise ValueError(
                f"Невідома категорія '{value}'. Дозволені: {', '.join(sorted(ALLOWED_KB_CATEGORIES))}."
            )
        return normalized


class ProcessRefundInput(BaseModel):
    """
    Схема валідації для РИЗИКОВОГО інструменту фінансового повернення коштів.
    Підлягає контролю Human-in-the-Loop (interrupt_before).
    """

    order_id: str = Field(
        ...,
        description="Ідентифікатор замовлення у форматі ORD-XXXX.",
    )
    amount_uah: float = Field(
        ...,
        gt=0,
        le=100000.0,
        description="Сума повернення у гривнях (строго > 0 та <= 100 000 грн).",
    )
    reason: str = Field(
        ...,
        min_length=5,
        max_length=300,
        description="Чітке обґрунтування повернення коштів (мін. 5 символів).",
    )
    refund_method: Literal["original_card", "store_credit", "bank_transfer"] = Field(
        default="original_card",
        description="Спосіб повернення: original_card, store_credit або bank_transfer.",
    )

    @field_validator("order_id")
    @classmethod
    def validate_order_id(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not re.fullmatch(r"ORD-\d{4,6}", normalized):
            raise ValueError(
                f"Некоректний формат order_id '{value}'. Очікується формат ORD-XXXX."
            )
        return normalized

    @field_validator("amount_uah")
    @classmethod
    def validate_amount_precision(cls, value: float) -> float:
        rounded = round(float(value), 2)
        if rounded <= 0:
            raise ValueError("Сума повернення має бути більшою за 0 грн.")
        if rounded > 100000.0:
            raise ValueError("Сума повернення перевищує антифрод-ліміт 100 000 грн.")
        return rounded

    @field_validator("reason")
    @classmethod
    def validate_reason_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 5:
            raise ValueError("Причина повернення занадто коротка (потрібно щонайменше 5 символів).")
        return cleaned


# =============================================================================
# Реалізація функцій інструментів із обробкою помилок і fallback-стратегією
# =============================================================================

def _get_order_details_fn(order_id: str) -> str:
    """Повертає повні деталі замовлення клієнта за його order_id."""
    try:
        validated = OrderDetailsInput(order_id=order_id)
        order = ORDERS_DB.get(validated.order_id)
        if not order:
            return _json_error(
                f"Замовлення {validated.order_id} не знайдено у системі.",
                code="ORDER_NOT_FOUND",
            )
        return _json_ok(order)
    except Exception as exc:
        return _json_error(str(exc), code="VALIDATION_ERROR")


def _query_primary_warehouse(sku: str, warehouse: str) -> dict[str, int]:
    """Запит до основного API складського обліку (може кинути RuntimeError при збої вузла)."""
    if sku not in INVENTORY_PRIMARY_DB:
        raise KeyError(f"Артикул {sku} відсутній у каталозі складів.")
    stock_map = INVENTORY_PRIMARY_DB[sku]
    if warehouse == "all":
        available: dict[str, int] = {}
        unavailable_nodes: list[str] = []
        for wh, qty in stock_map.items():
            if qty is None:
                unavailable_nodes.append(wh)
            else:
                available[wh] = qty
        if unavailable_nodes:
            raise RuntimeError(
                f"Основний сервіс складу тимчасово недоступний для вузлів: {', '.join(unavailable_nodes)}."
            )
        return available
    qty = stock_map.get(warehouse)
    if qty is None:
        raise RuntimeError(f"Основний API складу '{warehouse}' тимчасово не відповідає (503 Service Unavailable).")
    return {warehouse: qty}


def _query_backup_warehouse(sku: str, warehouse: str) -> dict[str, int]:
    """Резервне (fallback) джерело складських залишків із репліки бази даних."""
    if sku not in INVENTORY_BACKUP_DB:
        raise KeyError(f"Артикул {sku} відсутній у резервній базі складів.")
    stock_map = INVENTORY_BACKUP_DB[sku]
    if warehouse == "all":
        return dict(stock_map)
    return {warehouse: stock_map[warehouse]}


def _check_inventory_fn(sku: str, warehouse: str = "all") -> str:
    """
    Перевіряє наявність товару на складах.
    Реалізує автоматичну fallback-стратегію: якщо основний сервіс складу повертає помилку,
    автоматично перемикається на резервну репліку складів.
    """
    try:
        validated = CheckInventoryInput(sku=sku, warehouse=warehouse)
    except Exception as exc:
        return _json_error(str(exc), code="VALIDATION_ERROR")

    fallback_used = False
    fallback_reason: str | None = None
    source = "primary_warehouse_api"

    try:
        stock = _query_primary_warehouse(validated.sku, validated.warehouse)
    except KeyError as exc:
        return _json_error(str(exc), code="SKU_NOT_FOUND")
    except RuntimeError as primary_err:
        # Автоматичний fallback на резервне джерело даних
        fallback_used = True
        fallback_reason = str(primary_err)
        source = "backup_warehouse_replica"
        try:
            stock = _query_backup_warehouse(validated.sku, validated.warehouse)
        except Exception as backup_err:
            return _json_error(
                f"Обидва джерела складів недоступні. Primary: {primary_err}; Backup: {backup_err}",
                code="INVENTORY_UNAVAILABLE",
            )

    total_available = sum(stock.values())
    warehouses_in_stock = [wh for wh, qty in stock.items() if qty > 0]

    return _json_ok(
        {
            "sku": validated.sku,
            "requested_warehouse": validated.warehouse,
            "stock_by_warehouse": stock,
            "total_available": total_available,
            "in_stock": total_available > 0,
            "recommended_warehouses": warehouses_in_stock,
            "data_source": source,
            "fallback_triggered": fallback_used,
            "fallback_reason": fallback_reason,
        }
    )


def _calculate_refund_eligibility_fn(
    order_id: str,
    reason: str,
    preferred_method: str = "original_card",
) -> str:
    """
    Розраховує право на повернення та підсумкову суму компенсації з урахуванням:
    статусу клієнта (VIP/Standard), категорії товару, кількості днів після доставки та причини.
    """
    try:
        validated = CalculateRefundInput(
            order_id=order_id,
            reason=reason,  # type: ignore[arg-type]
            preferred_method=preferred_method,  # type: ignore[arg-type]
        )
    except Exception as exc:
        return _json_error(str(exc), code="VALIDATION_ERROR")

    order = ORDERS_DB.get(validated.order_id)
    if not order:
        return _json_error(f"Замовлення {validated.order_id} не знайдено.", code="ORDER_NOT_FOUND")

    if order["status"] in {"cancelled", "refunded"}:
        return _json_ok(
            {
                "order_id": validated.order_id,
                "eligible": False,
                "recommended_refund_uah": 0.0,
                "reason_explanation": f"Замовлення вже має статус '{order['status']}' — повторне повернення заборонено.",
                "requires_human_approval": False,
            }
        )

    is_vip = order["customer_tier"] == "vip"
    max_days = 30 if is_vip else 14
    days = int(order["days_since_delivery"])
    category = order["category"]
    amount = float(order["amount_uah"])

    # Незворотні категорії при причині changed_mind
    if category in {"hygiene", "digital_license", "perishable"} and validated.reason == "changed_mind":
        return _json_ok(
            {
                "order_id": validated.order_id,
                "eligible": False,
                "recommended_refund_uah": 0.0,
                "reason_explanation": (
                    f"Категорія '{category}' не підлягає поверненню належної якості (причина 'changed_mind')."
                ),
                "requires_human_approval": False,
            }
        )

    # Перевірка терміну повернення
    if days > max_days and validated.reason not in {"damaged", "wrong_item"}:
        return _json_ok(
            {
                "order_id": validated.order_id,
                "eligible": False,
                "recommended_refund_uah": 0.0,
                "reason_explanation": (
                    f"Минуло {days} днів після доставки, що перевищує ліміт {max_days} днів "
                    f"для клієнта рівня '{order['customer_tier']}'."
                ),
                "requires_human_approval": False,
            }
        )

    # Розрахунок суми та бонусів
    deduction = 0.0
    bonus = 0.0
    notes: list[str] = []

    if validated.reason == "late_delivery":
        refund_amount = round(amount * 0.15, 2)
        notes.append("Часткова компенсація 15% за затримку доставки.")
        if is_vip:
            bonus = round(amount * 0.10, 2)
            notes.append("VIP-бонус +10% за затримку доставки (у store_credit).")
    else:
        refund_amount = amount
        if validated.reason == "changed_mind" and not is_vip:
            deduction = 120.0
            refund_amount = max(0.0, round(amount - deduction, 2))
            notes.append("Утримано 120 грн за зворотну доставку (стандартний клієнт).")
        elif validated.reason == "changed_mind" and is_vip:
            notes.append("Безкоштовна зворотна доставка для VIP-клієнта.")

        if validated.reason == "damaged" and amount > 5000.0:
            bonus = round(amount * 0.05, 2)
            notes.append("Додатковий компенсаційний бонус 5% за пошкоджений товар дорожче 5000 грн.")

    if validated.preferred_method == "store_credit" and refund_amount > 0:
        loyalty_bonus = round(refund_amount * 0.05, 2)
        bonus = round(bonus + loyalty_bonus, 2)
        notes.append("Додатковий бонус +5% за вибір повернення на бонусний рахунок (store_credit).")

    return _json_ok(
        {
            "order_id": validated.order_id,
            "customer_tier": order["customer_tier"],
            "eligible": True,
            "original_amount_uah": amount,
            "deduction_uah": deduction,
            "recommended_refund_uah": refund_amount,
            "extra_bonus_store_credit_uah": bonus,
            "preferred_method": validated.preferred_method,
            "requires_human_approval": True,
            "policy_notes": notes,
        }
    )


def _search_knowledge_base_fn(
    query: str,
    top_k: int = 3,
    category: str | None = None,
) -> str:
    """Виконує семантичний пошук у векторній базі знань ChromaDB за правилами магазину."""
    try:
        validated = SearchKnowledgeBaseInput(query=query, top_k=top_k, category=category)
        kb = get_knowledge_base()
        hits = kb.search(query=validated.query, top_k=validated.top_k, category=validated.category)
        return _json_ok(
            {
                "query": validated.query,
                "category_filter": validated.category,
                "total_indexed_docs": kb.count(),
                "matches": hits,
            }
        )
    except Exception as exc:
        return _json_error(str(exc), code="KB_SEARCH_ERROR")


def _process_refund_fn(
    order_id: str,
    amount_uah: float,
    reason: str,
    refund_method: str = "original_card",
) -> str:
    """
    РИЗИКОВИЙ ІНСТРУМЕНТ: виконує фінансову транзакцію повернення коштів клієнту.
    Повинен запускатися лише після підтвердження оператором (Human-in-the-Loop).
    """
    try:
        validated = ProcessRefundInput(
            order_id=order_id,
            amount_uah=amount_uah,
            reason=reason,
            refund_method=refund_method,  # type: ignore[arg-type]
        )
    except Exception as exc:
        return _json_error(str(exc), code="VALIDATION_ERROR")

    order = ORDERS_DB.get(validated.order_id)
    if not order:
        return _json_error(f"Замовлення {validated.order_id} не знайдено.", code="ORDER_NOT_FOUND")

    if order["status"] in {"cancelled", "refunded"}:
        return _json_error(
            f"Неможливо виконати повернення: замовлення {validated.order_id} вже має статус '{order['status']}'.",
            code="ALREADY_REFUNDED",
        )

    if validated.amount_uah > float(order["amount_uah"]) * 1.15:
        return _json_error(
            (
                f"Запитана сума {validated.amount_uah} грн перевищує допустиму межу для замовлення "
                f"вартістю {order['amount_uah']} грн."
            ),
            code="AMOUNT_EXCEEDS_ORDER",
        )

    tx_id = f"REF-{len(REFUND_LEDGER) + 1:04d}"
    record = {
        "transaction_id": tx_id,
        "order_id": validated.order_id,
        "customer_name": order["customer_name"],
        "amount_uah": validated.amount_uah,
        "refund_method": validated.refund_method,
        "reason": validated.reason,
        "executed_at": datetime.now(timezone.utc).isoformat(),
    }
    REFUND_LEDGER.append(record)
    order["status"] = "refunded"

    return _json_ok(record)


# =============================================================================
# Створення LangChain StructuredTool об'єктів
# =============================================================================

get_order_details = StructuredTool.from_function(
    func=_get_order_details_fn,
    name="get_order_details",
    description=(
        "Отримати повну інформацію про замовлення клієнта за його order_id (формат ORD-XXXX): "
        "ім'я клієнта, VIP-статус, SKU товару, категорію, суму в грн, статус, кількість днів з доставки та склад."
    ),
    args_schema=OrderDetailsInput,
)

check_inventory = StructuredTool.from_function(
    func=_check_inventory_fn,
    name="check_inventory",
    description=(
        "Перевірити наявність товару за SKU (формат SKU-XXXXXX) на регіональних складах "
        "(kyiv, lviv, odesa, dnipro або all). Має автоматичний fallback на резервну базу, "
        "якщо основний складський сервіс тимчасово недоступний."
    ),
    args_schema=CheckInventoryInput,
)

calculate_refund_eligibility = StructuredTool.from_function(
    func=_calculate_refund_eligibility_fn,
    name="calculate_refund_eligibility",
    description=(
        "Розрахувати право клієнта на повернення коштів та точну суму компенсації з урахуванням "
        "політик магазину, статусу VIP, категорії товару, терміну доставки та способу повернення."
    ),
    args_schema=CalculateRefundInput,
)

search_knowledge_base = StructuredTool.from_function(
    func=_search_knowledge_base_fn,
    name="search_knowledge_base",
    description=(
        "Пошук у векторній базі знань ChromaDB за офіційними правилами та політиками інтернет-магазину: "
        "повернення товарів, VIP-привілеї, гарантія електроніки, незворотні категорії, SLA доставки, "
        "способи виплат, антифрод-ліміти, обмін та ескалація. Використовуй, коли потрібно уточнити політику чи правила."
    ),
    args_schema=SearchKnowledgeBaseInput,
)

process_refund = StructuredTool.from_function(
    func=_process_refund_fn,
    name="process_refund",
    description=(
        "РИЗИКОВИЙ ІНСТРУМЕНТ (потребує схвалення людини): виконати фінансове повернення коштів клієнту "
        "за замовленням order_id на вказану суму amount_uah. Викликай лише після перевірки замовлення "
        "та розрахунку допустимої суми повернення."
    ),
    args_schema=ProcessRefundInput,
)

# Набори інструментів для різних режимів агентів
SAFE_TOOLS = [
    get_order_details,
    check_inventory,
    calculate_refund_eligibility,
    search_knowledge_base,
]
RISKY_TOOLS = [process_refund]
ALL_TOOLS = SAFE_TOOLS + RISKY_TOOLS
RISKY_TOOL_NAMES = {t.name for t in RISKY_TOOLS}
