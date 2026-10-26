"""Closed domain values used by the FAQ Workbench."""

from enum import StrEnum


class FAQCategory(StrEnum):
    PRODUCT_SELECTION = "подбор и покупка"
    COMPATIBILITY = "характеристики и совместимость"
    INSTALLATION = "монтаж и настройка"
    OPERATION = "эксплуатация и неисправности"
    WARRANTY = "гарантия и обслуживание"
    DELIVERY = "доставка и оплата"
    OTHER = "прочее"


class FAQPriority(StrEnum):
    HIGH = "высокий"
    MEDIUM = "средний"
    LOW = "низкий"
    REVIEW = "проверить"
